"""Sonde MediaPipe Hands sur un échantillon. N'extrait pas tout le corpus et ne modifie aucune image brute."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mediapipe as mp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageOps
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_lib

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "datasets" / "prepared"
RAW_HAGRID = ROOT / "datasets" / "raw" / "hagrid_v2_512px"
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
LANDMARKS_DIR = ROOT / "datasets" / "landmarks"
HAGRID_LANDMARKS = LANDMARKS_DIR / "hagrid_mediapipe.parquet"
ASL_LANDMARKS = LANDMARKS_DIR / "asl_mediapipe.parquet"
OVERLAY_DIR = ROOT / "reports" / "figures" / "_mediapipe_probe_tmp"
SEED = 22
MIN_DET_CONF = 0.5
ASL_DET_CONF = 0.3
ASL_PAD_FRAC = 0.35
NUM_HANDS = 2

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def load_references() -> list[dict]:
    with (PREPARED / "references.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_class_hands() -> dict[str, str]:
    data = json.loads((PREPARED / "classes.json").read_text(encoding="utf-8"))
    return {item["id"]: item["hands"] for item in data["classes"]}


def uuid_from_sample(sample_id: str) -> str:
    return sample_id.split(":", 1)[1]


def is_complete_hand(hand) -> bool:
    if not isinstance(hand, list) or len(hand) != 21:
        return False
    for point in hand:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        if point[0] is None or point[1] is None:
            return False
    return True


def hand_near_border(hand) -> bool:
    if not is_complete_hand(hand):
        return False
    for x, y in ((p[0], p[1]) for p in hand):
        if x < 0.02 or y < 0.02 or x > 0.98 or y > 0.98 or x < 0 or y < 0 or x > 1 or y > 1:
            return True
    return False


def hand_tilt_deg(hand) -> float | None:
    if not is_complete_hand(hand):
        return None
    dx = hand[9][0] - hand[0][0]
    dy = hand[9][1] - hand[0][1]
    if dx == 0 and dy == 0:
        return None
    # 0° = poignet vers le haut de l'image (y décroît).
    angle = math.degrees(math.atan2(dx, -dy))
    return abs(angle)


def scan_hagrid_annotations(needed: dict[str, set[str]]) -> dict[str, dict]:
    """needed: split -> set of UUIDs. Retourne des stats compactes, sans garder tout le JSON."""
    stats = {}
    for split, uuids in needed.items():
        folder = RAW_HAGRID / "annotations" / split
        for path in sorted(folder.glob("*.json")):
            if path.stem == "no_gesture":
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for uuid, rec in data.items():
                if uuid not in uuids:
                    continue
                bboxes = rec.get("bboxes") or []
                landmarks = rec.get("hand_landmarks") or []
                areas = []
                aspects = []
                for box in bboxes:
                    if isinstance(box, (list, tuple)) and len(box) >= 4:
                        w, h = float(box[2]), float(box[3])
                        areas.append(w * h)
                        if h > 0:
                            aspects.append(w / h)
                complete = [hand for hand in landmarks if is_complete_hand(hand)]
                partial = [
                    hand
                    for hand in landmarks
                    if isinstance(hand, list) and hand and not is_complete_hand(hand)
                ]
                tilts = [hand_tilt_deg(hand) for hand in complete]
                tilts = [t for t in tilts if t is not None]
                stats[uuid] = {
                    "n_bboxes": len(bboxes),
                    "max_bbox_area": max(areas) if areas else 0.0,
                    "min_bbox_area": min(areas) if areas else 0.0,
                    "n_complete_hands": len(complete),
                    "n_partial_hands": len(partial),
                    "n_landmark_hands": len(landmarks),
                    "near_border": any(hand_near_border(hand) for hand in complete)
                    or any(
                        isinstance(box, (list, tuple))
                        and len(box) >= 4
                        and (
                            box[0] < 0.01
                            or box[1] < 0.01
                            or box[0] + box[2] > 0.99
                            or box[1] + box[3] > 0.99
                        )
                        for box in bboxes
                    ),
                    "max_tilt_deg": max(tilts) if tilts else None,
                    "bboxes": bboxes,
                    "hand_landmarks": landmarks,
                }
            del data
    return stats


def load_images(rows: list[dict]) -> dict[str, bytes]:
    by_file: dict[str, dict[int, str]] = defaultdict(dict)
    for row in rows:
        by_file[row["parquet_path"]][int(row["row_index"])] = row["sample_id"]
    images = {}
    for rel, needed in by_file.items():
        pf = pq.ParquetFile(ROOT / rel)
        row_index = 0
        remaining = set(needed)
        for batch in pf.iter_batches(batch_size=128, columns=["image"]):
            blobs = batch.column("image").to_pylist()
            for blob in blobs:
                if row_index in needed:
                    images[needed[row_index]] = blob["bytes"]
                    remaining.discard(row_index)
                row_index += 1
            if not remaining:
                break
        if remaining:
            raise RuntimeError(f"Lignes introuvables dans {rel}: {sorted(remaining)[:8]}")
    return images


def scan_asl_sizes(rows: list[dict]) -> dict[str, tuple[int, int]]:
    sizes = {}
    by_file: dict[str, dict[int, str]] = defaultdict(dict)
    for row in rows:
        by_file[row["parquet_path"]][int(row["row_index"])] = row["sample_id"]
    for rel, needed in by_file.items():
        pf = pq.ParquetFile(ROOT / rel)
        row_index = 0
        remaining = set(needed)
        for batch in pf.iter_batches(batch_size=128, columns=["image"]):
            blobs = batch.column("image").to_pylist()
            for blob in blobs:
                sample_id = needed.get(row_index)
                if sample_id is not None:
                    with Image.open(io.BytesIO(blob["bytes"])) as im:
                        sizes[sample_id] = im.size
                    remaining.discard(row_index)
                row_index += 1
            if not remaining:
                break
    return sizes


def pick_stratified(rows: list[dict], n_per_split: dict[str, int], rng: random.Random) -> list[dict]:
    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    chosen = []
    for split, n in n_per_split.items():
        pool = by_split.get(split, [])
        if not pool or n <= 0:
            continue
        chosen.extend(rng.sample(pool, min(n, len(pool))))
    return chosen


def add_unique(sample: list[dict], rows: list[dict], reasons: dict[str, list[str]], reason: str) -> None:
    seen = {row["sample_id"] for row in sample}
    for row in rows:
        reasons[row["sample_id"]].append(reason)
        if row["sample_id"] not in seen:
            sample.append(row)
            seen.add(row["sample_id"])


def build_sample(
    refs: list[dict],
    class_hands: dict[str, str],
    hagrid_stats: dict[str, dict],
    asl_sizes: dict[str, tuple[int, int]],
) -> tuple[list[dict], dict[str, list[str]]]:
    rng = random.Random(SEED)
    reasons: dict[str, list[str]] = defaultdict(list)
    sample: list[dict] = []
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in refs:
        by_class[row["class_id"]].append(row)

    for class_id, rows in sorted(by_class.items()):
        picked = pick_stratified(rows, {"train": 2, "val": 2, "test": 2}, rng)
        add_unique(sample, picked, reasons, "representative")

    for class_id, hands in class_hands.items():
        if hands != "two":
            continue
        extra_n = {"train": 2, "val": 2, "test": 2}
        if class_id == "asl_hg:0":
            extra_n = {"train": 4, "val": 4, "test": 4}
        picked = pick_stratified(by_class[class_id], extra_n, rng)
        add_unique(sample, picked, reasons, "bimanual")

    hagrid_rows = [row for row in refs if row["dataset"] == "hagrid_v2_512px"]
    scored = []
    for row in hagrid_rows:
        st = hagrid_stats.get(uuid_from_sample(row["sample_id"]))
        if st:
            scored.append((row, st))

    small = sorted(scored, key=lambda item: item[1]["min_bbox_area"] or 9)[:15]
    add_unique(sample, [row for row, _ in small], reasons, "small_hand")

    incomplete = [row for row, st in scored if st["n_complete_hands"] == 0 or st["n_partial_hands"] > 0]
    rng.shuffle(incomplete)
    add_unique(sample, incomplete[:15], reasons, "incomplete_landmarks")

    partial = [row for row, st in scored if st["near_border"]]
    rng.shuffle(partial)
    add_unique(sample, partial[:12], reasons, "partial_or_border")

    two_box_one = [
        row
        for row, st in scored
        if class_hands[row["class_id"]] == "one" and st["n_bboxes"] >= 2
    ]
    rng.shuffle(two_box_one)
    add_unique(sample, two_box_one[:10], reasons, "unimanual_second_hand")

    tilted = [row for row, st in scored if (st["max_tilt_deg"] or 0) >= 50]
    rng.shuffle(tilted)
    add_unique(sample, tilted[:12], reasons, "tilted")

    asl_rows = [row for row in refs if row["dataset"] == "asl_hg"]
    asl_small = sorted(asl_rows, key=lambda row: min(asl_sizes[row["sample_id"]]))[:15]
    add_unique(sample, asl_small, reasons, "small_image")

    return sample, reasons


def detect_hands(landmarker, rgb: np.ndarray):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    return landmarker.detect(mp_image)


def make_landmarker(confidence: float):
    options = vision.HandLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def pad_rgb(rgb: np.ndarray, frac: float) -> tuple[np.ndarray, int]:
    height, width = rgb.shape[:2]
    border = int(round(max(width, height) * frac))
    padded = np.asarray(
        ImageOps.expand(Image.fromarray(rgb), border=border, fill=(230, 230, 230))
    )
    return padded, border


def unpad_hands(hands: list[np.ndarray], width: int, height: int, border: int) -> list[np.ndarray]:
    new_w = width + 2 * border
    new_h = height + 2 * border
    mapped = []
    for hand in hands:
        xy = hand.copy()
        xy[:, 0] = (hand[:, 0] * new_w - border) / width
        xy[:, 1] = (hand[:, 1] * new_h - border) / height
        mapped.append(xy)
    return mapped


def upscale_rgb(rgb: np.ndarray, min_side: int | None = None, scale: float | None = None) -> np.ndarray:
    height, width = rgb.shape[:2]
    if scale is None:
        current = min(width, height)
        if min_side is None or current >= min_side:
            return rgb
        scale = min_side / current
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BICUBIC))


def rates_by_class(records: list[dict], key: str) -> dict:
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["class_id"]].append(rec)
    out = {}
    for class_id, items in sorted(grouped.items()):
        out[class_id] = {
            "n": len(items),
            "detect_ge1": round(sum(r[key] >= 1 for r in items) / len(items), 4),
            "detect_two": round(sum(r[key] >= 2 for r in items) / len(items), 4),
            "n_fail": sum(r[key] == 0 for r in items),
        }
    return out


def dataset_rates(records: list[dict], key: str) -> dict:
    n = len(records)
    return {
        "n": n,
        "detect_ge1": round(sum(r[key] >= 1 for r in records) / n, 4) if n else None,
        "n_fail": sum(r[key] == 0 for r in records),
        "detect_two": sum(r[key] >= 2 for r in records),
        "hands_histogram": dict(Counter(r[key] for r in records)),
    }


def mp_hands_xy(result) -> list[np.ndarray]:
    hands = []
    for hand in result.hand_landmarks:
        hands.append(np.array([[lm.x, lm.y] for lm in hand], dtype=np.float64))
    return hands


def annotated_complete_hands(landmarks) -> list[np.ndarray]:
    hands = []
    for hand in landmarks or []:
        if is_complete_hand(hand):
            hands.append(np.array([[float(p[0]), float(p[1])] for p in hand], dtype=np.float64))
    return hands


def match_hands(pred: list[np.ndarray], gold: list[np.ndarray]) -> list[tuple[int, int, float]]:
    pairs = []
    used_p, used_g = set(), set()
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            dist = float(np.linalg.norm(p[0] - g[0]))
            cands.append((dist, i, j))
    for dist, i, j in sorted(cands):
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j, dist))
    return pairs


def _landmark_subset(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    mean_px = np.array([r["mean_px"] for r in rows])
    mean_l2 = np.array([r["mean_l2"] for r in rows])
    return {
        "n": len(rows),
        "mean_px": float(mean_px.mean()),
        "median_px": float(np.median(mean_px)),
        "p95_px": float(np.percentile(mean_px, 95)),
        "mean_l2": float(mean_l2.mean()),
        "median_l2": float(np.median(mean_l2)),
    }


def landmark_errors(pred: np.ndarray, gold: np.ndarray, width: int, height: int) -> dict:
    delta = pred - gold
    l2 = np.linalg.norm(delta, axis=1)
    pix = np.linalg.norm(delta * np.array([width, height]), axis=1)
    reversed_l2 = np.linalg.norm(pred - gold[::-1], axis=1)
    swapped = gold[:, ::-1]
    swapped_l2 = np.linalg.norm(pred - swapped, axis=1)
    return {
        "mean_l2": float(l2.mean()),
        "median_l2": float(np.median(l2)),
        "max_l2": float(l2.max()),
        "mean_px": float(pix.mean()),
        "median_px": float(np.median(pix)),
        "p95_px": float(np.percentile(pix, 95)),
        "wrist_l2": float(l2[0]),
        "reversed_mean_l2": float(reversed_l2.mean()),
        "xy_swap_mean_l2": float(swapped_l2.mean()),
    }


def draw_overlay(rgb: np.ndarray, pred_hands: list[np.ndarray], gold_hands: list[np.ndarray] | None, title: str) -> Image.Image:
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    w, h = im.size
    if gold_hands:
        for hand in gold_hands:
            pts = [(float(x) * w, float(y) * h) for x, y in hand]
            for a, b in HAND_CONNECTIONS:
                draw.line([pts[a], pts[b]], fill=(220, 40, 40), width=2)
            for x, y in pts:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(220, 40, 40))
    for hand in pred_hands:
        pts = [(float(x) * w, float(y) * h) for x, y in hand]
        for a, b in HAND_CONNECTIONS:
            draw.line([pts[a], pts[b]], fill=(40, 200, 70), width=2)
        for x, y in pts:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(40, 200, 70))
    draw.rectangle((0, 0, w, 18), fill=(0, 0, 0))
    draw.text((4, 3), title, fill=(255, 255, 255))
    return im


def _subset_rates(records: list[dict], class_hands: dict[str, str]) -> dict:
    n = len(records)
    expected_two = [rec for rec in records if class_hands[rec["class_id"]] == "two"]
    return {
        "n": n,
        "detect_ge1": round(sum(rec["n_detected"] >= 1 for rec in records) / n, 4) if n else None,
        "n_fail": sum(rec["n_detected"] == 0 for rec in records),
        "hands_histogram": dict(Counter(rec["n_detected"] for rec in records)),
        "expected_two": {
            "n": len(expected_two),
            "detect_two": sum(rec["n_detected"] >= 2 for rec in expected_two),
            "rate": (
                round(sum(rec["n_detected"] >= 2 for rec in expected_two) / len(expected_two), 4)
                if expected_two
                else None
            ),
        },
    }


def summarize_group(records: list[dict], class_hands: dict[str, str]) -> dict:
    n = len(records)
    n_hands = Counter(rec["n_detected"] for rec in records)
    at_least_one = sum(rec["n_detected"] >= 1 for rec in records)
    expected_two = [rec for rec in records if class_hands[rec["class_id"]] == "two"]
    two_ok = sum(rec["n_detected"] >= 2 for rec in expected_two)
    failures = [rec for rec in records if rec["n_detected"] == 0]
    by_class = {}
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["class_id"]].append(rec)
    for class_id, items in sorted(grouped.items()):
        exp_two = class_hands[class_id] == "two"
        by_class[class_id] = {
            "n": len(items),
            "detect_ge1": round(sum(r["n_detected"] >= 1 for r in items) / len(items), 4),
            "detect_two_if_expected": (
                round(sum(r["n_detected"] >= 2 for r in items) / len(items), 4) if exp_two else None
            ),
            "mean_hands": round(sum(r["n_detected"] for r in items) / len(items), 3),
            "n_fail": sum(r["n_detected"] == 0 for r in items),
        }
    by_reason = {}
    reason_groups = defaultdict(list)
    for rec in records:
        for reason in rec["reasons"]:
            reason_groups[reason].append(rec)
    for reason, items in sorted(reason_groups.items()):
        expected_two_r = [r for r in items if class_hands[r["class_id"]] == "two"]
        by_reason[reason] = {
            "n": len(items),
            "detect_ge1": round(sum(r["n_detected"] >= 1 for r in items) / len(items), 4),
            "n_fail": sum(r["n_detected"] == 0 for r in items),
            "two_hand_rate": (
                round(sum(r["n_detected"] >= 2 for r in expected_two_r) / len(expected_two_r), 4)
                if expected_two_r
                else None
            ),
        }
    return {
        "n": n,
        "detect_ge1": round(at_least_one / n, 4) if n else None,
        "n_fail": len(failures),
        "fail_rate": round(len(failures) / n, 4) if n else None,
        "hands_histogram": {str(k): n_hands.get(k, 0) for k in range(0, 3)},
        "mean_hands": round(sum(rec["n_detected"] for rec in records) / n, 3) if n else None,
        "expected_two": {
            "n": len(expected_two),
            "detect_two": two_ok,
            "rate": round(two_ok / len(expected_two), 4) if expected_two else None,
            "detect_ge1_rate": (
                round(sum(r["n_detected"] >= 1 for r in expected_two) / len(expected_two), 4)
                if expected_two
                else None
            ),
        },
        "by_class": by_class,
        "by_reason": by_reason,
        "representative": _subset_rates(
            [rec for rec in records if "representative" in rec["reasons"]],
            class_hands,
        ),
        "failures": [
            {
                "sample_id": rec["sample_id"],
                "class_id": rec["class_id"],
                "split": rec["split"],
                "reasons": rec["reasons"],
                "size": rec["size"],
            }
            for rec in failures
        ],
    }


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    refs = load_references()
    class_hands = load_class_hands()
    print(f"Références: {len(refs)}", flush=True)

    hagrid_needed: dict[str, set[str]] = defaultdict(set)
    for row in refs:
        if row["dataset"] == "hagrid_v2_512px":
            hagrid_needed[row["split"]].add(uuid_from_sample(row["sample_id"]))
    print("Scan annotations HaGRID...", flush=True)
    hagrid_stats = scan_hagrid_annotations(hagrid_needed)
    print(f"Annotations HaGRID appariées: {len(hagrid_stats)}", flush=True)

    asl_rows = [row for row in refs if row["dataset"] == "asl_hg"]
    print("Lecture des tailles ASL-HG...", flush=True)
    asl_sizes = scan_asl_sizes(asl_rows)
    print(f"Tailles ASL: {len(asl_sizes)}", flush=True)

    sample, reasons = build_sample(refs, class_hands, hagrid_stats, asl_sizes)
    print(
        f"Échantillon: {len(sample)} "
        f"(HaGRID {sum(r['dataset']=='hagrid_v2_512px' for r in sample)}, "
        f"ASL {sum(r['dataset']=='asl_hg' for r in sample)})",
        flush=True,
    )

    print("Chargement des images de l'échantillon...", flush=True)
    images = load_images(sample)

    options = vision.HandLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=MIN_DET_CONF,
        min_hand_presence_confidence=MIN_DET_CONF,
    )

    records = []
    compare_rows = []
    norm_probe = {
        "hagrid_xy_min": 1e9,
        "hagrid_xy_max": -1e9,
        "mp_xy_min": 1e9,
        "mp_xy_max": -1e9,
        "n_complete_gold_hands": 0,
        "n_mp_hands_on_compared": 0,
        "point_counts_gold": Counter(),
        "point_counts_mp": Counter(),
    }

    print("Détection MediaPipe...", flush=True)
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for i, row in enumerate(sample, start=1):
            blob = images[row["sample_id"]]
            with Image.open(io.BytesIO(blob)) as im:
                rgb_im = im.convert("RGB")
                width, height = rgb_im.size
                rgb = np.asarray(rgb_im)
            result = detect_hands(landmarker, rgb)
            pred = mp_hands_xy(result)
            rec = {
                "sample_id": row["sample_id"],
                "dataset": row["dataset"],
                "split": row["split"],
                "class_id": row["class_id"],
                "n_detected": len(pred),
                "size": [width, height],
                "reasons": reasons[row["sample_id"]],
                "pred": pred,
                "rgb": rgb,
            }
            if row["dataset"] == "hagrid_v2_512px":
                st = hagrid_stats[uuid_from_sample(row["sample_id"])]
                gold = annotated_complete_hands(st["hand_landmarks"])
                rec["n_gold_complete"] = len(gold)
                rec["n_bboxes"] = st["n_bboxes"]
                rec["gold"] = gold
                for hand in gold:
                    norm_probe["n_complete_gold_hands"] += 1
                    norm_probe["point_counts_gold"][len(hand)] += 1
                    norm_probe["hagrid_xy_min"] = min(norm_probe["hagrid_xy_min"], float(hand.min()))
                    norm_probe["hagrid_xy_max"] = max(norm_probe["hagrid_xy_max"], float(hand.max()))
                for hand in pred:
                    norm_probe["n_mp_hands_on_compared"] += 1
                    norm_probe["point_counts_mp"][len(hand)] += 1
                    norm_probe["mp_xy_min"] = min(norm_probe["mp_xy_min"], float(hand.min()))
                    norm_probe["mp_xy_max"] = max(norm_probe["mp_xy_max"], float(hand.max()))
                if gold and pred:
                    for pi, gi, wrist_dist in match_hands(pred, gold):
                        err = landmark_errors(pred[pi], gold[gi], width, height)
                        compare_rows.append(
                            {
                                "sample_id": row["sample_id"],
                                "class_id": row["class_id"],
                                "wrist_match_l2": wrist_dist,
                                **err,
                            }
                        )
            if row["dataset"] == "asl_hg":
                padded = np.asarray(
                    ImageOps.expand(Image.fromarray(rgb), border=int(round(max(width, height) * 0.35)), fill=(230, 230, 230))
                )
                rec["n_detected_padded"] = len(detect_hands(landmarker, padded).hand_landmarks)
            records.append(rec)
            if i % 50 == 0 or i == len(sample):
                print(f"  {i}/{len(sample)}", flush=True)

    hagrid_recs = [r for r in records if r["dataset"] == "hagrid_v2_512px"]
    asl_recs = [r for r in records if r["dataset"] == "asl_hg"]

    compare_summary = None
    if compare_rows:
        mean_l2 = np.array([r["mean_l2"] for r in compare_rows])
        mean_px = np.array([r["mean_px"] for r in compare_rows])
        rev = np.array([r["reversed_mean_l2"] for r in compare_rows])
        swap = np.array([r["xy_swap_mean_l2"] for r in compare_rows])
        compare_summary = {
            "n_matched_hands": len(compare_rows),
            "mean_l2": float(mean_l2.mean()),
            "median_l2": float(np.median(mean_l2)),
            "p95_l2": float(np.percentile(mean_l2, 95)),
            "mean_px": float(mean_px.mean()),
            "median_px": float(np.median(mean_px)),
            "p95_px": float(np.percentile(mean_px, 95)),
            "order_check": {
                "identity_better_than_reverse": int((mean_l2 < rev).sum()),
                "identity_better_than_xy_swap": int((mean_l2 < swap).sum()),
                "n": len(compare_rows),
                "mean_reversed_l2": float(rev.mean()),
                "mean_xy_swap_l2": float(swap.mean()),
            },
            "wrist_match_le_0_05": _landmark_subset(
                [r for r in compare_rows if r["wrist_match_l2"] <= 0.05]
            ),
            "wrist_match_gt_0_05": _landmark_subset(
                [r for r in compare_rows if r["wrist_match_l2"] > 0.05]
            ),
            "worst": sorted(compare_rows, key=lambda r: r["mean_px"], reverse=True)[:8],
        }

    # Overlays pour inspection visuelle.
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    chosen_overlays = []

    def save_overlay(rec, tag: str) -> None:
        gold = rec.get("gold")
        title = f"{tag} {rec['class_id']} det={rec['n_detected']}"
        im = draw_overlay(rec["rgb"], rec["pred"], gold, title)
        path = OVERLAY_DIR / f"{tag}_{rec['sample_id'].replace(':', '_')}.jpg"
        im.save(path, quality=90)
        chosen_overlays.append(str(path.relative_to(ROOT).as_posix()))

    def first(records_, pred):
        for rec in records_:
            if pred(rec):
                return rec
        return None

    picks = [
        (first(hagrid_recs, lambda r: r["n_detected"] == 1 and "representative" in r["reasons"] and class_hands[r["class_id"]] == "one"), "hagrid_ok_one"),
        (first(hagrid_recs, lambda r: r["n_detected"] >= 2 and class_hands[r["class_id"]] == "two"), "hagrid_ok_two"),
        (first(hagrid_recs, lambda r: r["n_detected"] == 0), "hagrid_fail"),
        (first(hagrid_recs, lambda r: class_hands[r["class_id"]] == "two" and r["n_detected"] < 2), "hagrid_miss_second"),
        (first(hagrid_recs, lambda r: "small_hand" in r["reasons"]), "hagrid_small"),
        (first(hagrid_recs, lambda r: "tilted" in r["reasons"]), "hagrid_tilted"),
        (first(hagrid_recs, lambda r: "partial_or_border" in r["reasons"]), "hagrid_border"),
        (first(asl_recs, lambda r: r["n_detected"] >= 1 and r["class_id"] != "asl_hg:0"), "asl_ok"),
        (first(asl_recs, lambda r: r["n_detected"] == 0), "asl_fail"),
        (first(asl_recs, lambda r: r["class_id"] == "asl_hg:0" and r["n_detected"] >= 2), "asl0_two"),
        (first(asl_recs, lambda r: r["class_id"] == "asl_hg:0" and r["n_detected"] < 2), "asl0_miss"),
        (first(asl_recs, lambda r: "small_image" in r["reasons"]), "asl_small"),
    ]
    # Ajouter le pire écart landmark si disponible.
    if compare_rows:
        worst_id = max(compare_rows, key=lambda r: r["mean_px"])["sample_id"]
        worst_rec = next(r for r in hagrid_recs if r["sample_id"] == worst_id)
        picks.append((worst_rec, "hagrid_worst_lm"))

    for rec, tag in picks:
        if rec is not None:
            save_overlay(rec, tag)

    # Libérer les images de la mémoire avant le résumé.
    for rec in records:
        rec.pop("rgb", None)
        rec.pop("pred", None)
        rec.pop("gold", None)

    summary = {
        "model": str(MODEL_PATH.relative_to(ROOT).as_posix()),
        "mediapipe": mp.__version__,
        "num_hands": NUM_HANDS,
        "min_hand_detection_confidence": MIN_DET_CONF,
        "sample_size": len(sample),
        "sample_by_dataset": {
            "hagrid_v2_512px": len(hagrid_recs),
            "asl_hg": len(asl_recs),
        },
        "hagrid": summarize_group(hagrid_recs, class_hands),
        "asl_hg": summarize_group(asl_recs, class_hands),
        "asl_hg_padded": {
            "n": len(asl_recs),
            "detect_ge1": round(sum(r.get("n_detected_padded", 0) >= 1 for r in asl_recs) / len(asl_recs), 4),
            "n_fail": sum(r.get("n_detected_padded", 0) == 0 for r in asl_recs),
            "hands_histogram": dict(Counter(r.get("n_detected_padded", 0) for r in asl_recs)),
            "class_0_detect_two": sum(
                r.get("n_detected_padded", 0) >= 2 for r in asl_recs if r["class_id"] == "asl_hg:0"
            ),
            "class_0_n": sum(r["class_id"] == "asl_hg:0" for r in asl_recs),
            "note": "Marge de 35% ajoutee seulement pour le diagnostic, images brutes inchangees.",
        },
        "landmark_correspondence": {
            "hagrid_xy_min": None if norm_probe["hagrid_xy_min"] == 1e9 else norm_probe["hagrid_xy_min"],
            "hagrid_xy_max": None if norm_probe["hagrid_xy_max"] == -1e9 else norm_probe["hagrid_xy_max"],
            "mp_xy_min": None if norm_probe["mp_xy_min"] == 1e9 else norm_probe["mp_xy_min"],
            "mp_xy_max": None if norm_probe["mp_xy_max"] == -1e9 else norm_probe["mp_xy_max"],
            "gold_point_counts": dict(norm_probe["point_counts_gold"]),
            "mp_point_counts": dict(norm_probe["point_counts_mp"]),
            "n_complete_gold_hands": norm_probe["n_complete_gold_hands"],
        },
        "landmark_comparison": compare_summary,
        "overlays": chosen_overlays,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()


def prepare_sample():
    refs = load_references()
    class_hands = load_class_hands()
    hagrid_needed: dict[str, set[str]] = defaultdict(set)
    for row in refs:
        if row["dataset"] == "hagrid_v2_512px":
            hagrid_needed[row["split"]].add(uuid_from_sample(row["sample_id"]))
    print("Scan annotations HaGRID...", flush=True)
    hagrid_stats = scan_hagrid_annotations(hagrid_needed)
    asl_rows = [row for row in refs if row["dataset"] == "asl_hg"]
    print("Lecture des tailles ASL-HG...", flush=True)
    asl_sizes = scan_asl_sizes(asl_rows)
    sample, reasons = build_sample(refs, class_hands, hagrid_stats, asl_sizes)
    print(
        f"Échantillon: {len(sample)} "
        f"(HaGRID {sum(r['dataset']=='hagrid_v2_512px' for r in sample)}, "
        f"ASL {sum(r['dataset']=='asl_hg' for r in sample)})",
        flush=True,
    )
    images = load_images(sample)
    return class_hands, hagrid_stats, sample, reasons, images


def run_diagnostic() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    class_hands, hagrid_stats, sample, reasons, images = prepare_sample()
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    detect_times = []
    coord_checks = {"pad35": [], "pad50": [], "upscale": []}
    compare_rows = []

    print("Diagnostic padding / agrandissement / seuils...", flush=True)
    landmarkers = {conf: make_landmarker(conf) for conf in (0.3, 0.5, 0.7)}
    try:
        landmarker = landmarkers[0.5]
        for i, row in enumerate(sample, start=1):
            blob = images[row["sample_id"]]
            with Image.open(io.BytesIO(blob)) as im:
                rgb_im = im.convert("RGB")
                width, height = rgb_im.size
                rgb = np.asarray(rgb_im)

            t0 = time.perf_counter()
            result = detect_hands(landmarker, rgb)
            detect_times.append(
                {
                    "dataset": row["dataset"],
                    "seconds": time.perf_counter() - t0,
                }
            )
            pred = mp_hands_xy(result)

            pad35, border35 = pad_rgb(rgb, 0.35)
            pred35 = mp_hands_xy(detect_hands(landmarker, pad35))
            mapped35 = unpad_hands(pred35, width, height, border35)

            pad50, border50 = pad_rgb(rgb, 0.50)
            pred50 = mp_hands_xy(detect_hands(landmarker, pad50))
            mapped50 = unpad_hands(pred50, width, height, border50)

            small_image = min(width, height) < 256
            small_hand = False
            gold = []
            if row["dataset"] == "hagrid_v2_512px":
                st = hagrid_stats[uuid_from_sample(row["sample_id"])]
                gold = annotated_complete_hands(st["hand_landmarks"])
                small_hand = (st["min_bbox_area"] or 0) < 0.02 or "small_hand" in reasons[row["sample_id"]]

            up_rgb = rgb
            up_kind = None
            if small_image:
                up_rgb = upscale_rgb(rgb, min_side=256)
                up_kind = "min_side_256"
            elif small_hand:
                up_rgb = upscale_rgb(rgb, scale=2.0)
                up_kind = "scale_2x"
            pred_up = pred
            if up_kind is not None:
                pred_up = mp_hands_xy(detect_hands(landmarker, up_rgb))

            n03 = len(detect_hands(landmarkers[0.3], rgb).hand_landmarks)
            n07 = len(detect_hands(landmarkers[0.7], rgb).hand_landmarks)
            n03_pad35 = len(detect_hands(landmarkers[0.3], pad35).hand_landmarks)

            rec = {
                "sample_id": row["sample_id"],
                "dataset": row["dataset"],
                "class_id": row["class_id"],
                "split": row["split"],
                "size": [width, height],
                "reasons": reasons[row["sample_id"]],
                "n_orig": len(pred),
                "n_pad35": len(pred35),
                "n_pad50": len(pred50),
                "n_up": len(pred_up),
                "up_kind": up_kind,
                "n_conf03": n03,
                "n_conf07": n07,
                "n_conf03_pad35": n03_pad35,
                "pred": pred,
                "gold": gold,
                "rgb": rgb,
            }
            records.append(rec)

            if pred and mapped35:
                for pi, gi, _dist in match_hands(mapped35, pred):
                    delta = mapped35[pi] - pred[gi]
                    pix = np.linalg.norm(delta * np.array([width, height]), axis=1)
                    coord_checks["pad35"].append(float(pix.mean()))
            if pred and mapped50:
                for pi, gi, _dist in match_hands(mapped50, pred):
                    delta = mapped50[pi] - pred[gi]
                    pix = np.linalg.norm(delta * np.array([width, height]), axis=1)
                    coord_checks["pad50"].append(float(pix.mean()))
            if up_kind is not None and pred and pred_up:
                for pi, gi, _dist in match_hands(pred_up, pred):
                    delta = pred_up[pi] - pred[gi]
                    pix = np.linalg.norm(delta * np.array([width, height]), axis=1)
                    coord_checks["upscale"].append(float(pix.mean()))

            if gold and pred:
                for pi, gi, wrist_dist in match_hands(pred, gold):
                    err = landmark_errors(pred[pi], gold[gi], width, height)
                    compare_rows.append(
                        {
                            "sample_id": row["sample_id"],
                            "class_id": row["class_id"],
                            "n_pred": len(pred),
                            "n_gold": len(gold),
                            "wrist_match_l2": wrist_dist,
                            **err,
                        }
                    )

            if i % 50 == 0 or i == len(sample):
                print(f"  {i}/{len(sample)}", flush=True)
    finally:
        for lm in landmarkers.values():
            lm.close()

    hagrid = [r for r in records if r["dataset"] == "hagrid_v2_512px"]
    asl = [r for r in records if r["dataset"] == "asl_hg"]
    asl0 = [r for r in asl if r["class_id"] == "asl_hg:0"]
    up_recs = [r for r in records if r["up_kind"] is not None]
    far = [r for r in compare_rows if r["wrist_match_l2"] > 0.05]
    close = [r for r in compare_rows if r["wrist_match_l2"] <= 0.05]

    def pack_coord(values: list[float]) -> dict:
        if not values:
            return {"n": 0}
        arr = np.array(values)
        return {
            "n": len(values),
            "mean_px": float(arr.mean()),
            "median_px": float(np.median(arr)),
            "p95_px": float(np.percentile(arr, 95)),
            "max_px": float(arr.max()),
        }

    times = np.array([t["seconds"] for t in detect_times])
    times_h = np.array([t["seconds"] for t in detect_times if t["dataset"] == "hagrid_v2_512px"])
    times_a = np.array([t["seconds"] for t in detect_times if t["dataset"] == "asl_hg"])

    # Overlays temporaires : ASL 0 et appariements éloignés.
    asl0_paths = []
    for rec in asl0:
        title = f"asl0 {rec['sample_id']} det={rec['n_orig']} pad35={rec['n_pad35']}"
        im = draw_overlay(rec["rgb"], rec["pred"], None, title)
        path = OVERLAY_DIR / f"asl0_{rec['sample_id'].replace(':', '_')}.jpg"
        im.save(path, quality=90)
        asl0_paths.append(str(path.relative_to(ROOT).as_posix()))

    far_paths = []
    rec_by_id = {r["sample_id"]: r for r in hagrid}
    for item in far:
        rec = rec_by_id[item["sample_id"]]
        title = f"far {rec['class_id']} wrist={item['wrist_match_l2']:.3f} px={item['mean_px']:.1f}"
        im = draw_overlay(rec["rgb"], rec["pred"], rec["gold"], title)
        path = OVERLAY_DIR / f"far_{rec['sample_id'].replace(':', '_')}.jpg"
        im.save(path, quality=90)
        far_paths.append(
            {
                "path": str(path.relative_to(ROOT).as_posix()),
                **item,
            }
        )

    for rec in records:
        rec.pop("rgb", None)
        rec.pop("pred", None)
        rec.pop("gold", None)

    summary = {
        "sample_size": len(records),
        "padding": {
            "hagrid": {
                "orig": dataset_rates(hagrid, "n_orig"),
                "pad35": dataset_rates(hagrid, "n_pad35"),
                "pad50": dataset_rates(hagrid, "n_pad50"),
            },
            "asl_hg": {
                "orig": dataset_rates(asl, "n_orig"),
                "pad35": dataset_rates(asl, "n_pad35"),
                "pad50": dataset_rates(asl, "n_pad50"),
            },
            "hagrid_by_class": {
                "orig": rates_by_class(hagrid, "n_orig"),
                "pad35": rates_by_class(hagrid, "n_pad35"),
                "pad50": rates_by_class(hagrid, "n_pad50"),
            },
            "asl_by_class": {
                "orig": rates_by_class(asl, "n_orig"),
                "pad35": rates_by_class(asl, "n_pad35"),
                "pad50": rates_by_class(asl, "n_pad50"),
            },
        },
        "upscale": {
            "n": len(up_recs),
            "by_kind": dict(Counter(r["up_kind"] for r in up_recs)),
            "orig": dataset_rates(up_recs, "n_orig") if up_recs else {"n": 0},
            "up": dataset_rates(up_recs, "n_up") if up_recs else {"n": 0},
            "hagrid_small_hand": {
                "orig": dataset_rates([r for r in up_recs if r["dataset"] == "hagrid_v2_512px"], "n_orig"),
                "up": dataset_rates([r for r in up_recs if r["dataset"] == "hagrid_v2_512px"], "n_up"),
            },
            "asl_small_image": {
                "orig": dataset_rates([r for r in up_recs if r["dataset"] == "asl_hg"], "n_orig"),
                "up": dataset_rates([r for r in up_recs if r["dataset"] == "asl_hg"], "n_up"),
            },
        },
        "confidence": {
            "orig_0_3": {
                "hagrid": dataset_rates(hagrid, "n_conf03"),
                "asl_hg": dataset_rates(asl, "n_conf03"),
            },
            "orig_0_5": {
                "hagrid": dataset_rates(hagrid, "n_orig"),
                "asl_hg": dataset_rates(asl, "n_orig"),
            },
            "orig_0_7": {
                "hagrid": dataset_rates(hagrid, "n_conf07"),
                "asl_hg": dataset_rates(asl, "n_conf07"),
            },
            "asl_pad35_0_3": dataset_rates(asl, "n_conf03_pad35"),
            "asl_pad35_0_5": dataset_rates(asl, "n_pad35"),
        },
        "timing_detect_only_conf_0_5": {
            "n": int(times.size),
            "mean_ms": float(times.mean() * 1000),
            "median_ms": float(np.median(times) * 1000),
            "p95_ms": float(np.percentile(times, 95) * 1000),
            "hagrid_mean_ms": float(times_h.mean() * 1000),
            "asl_mean_ms": float(times_a.mean() * 1000),
        },
        "coordinate_remap_check": {
            "pad35_vs_orig": pack_coord(coord_checks["pad35"]),
            "pad50_vs_orig": pack_coord(coord_checks["pad50"]),
            "upscale_vs_orig": pack_coord(coord_checks["upscale"]),
        },
        "asl0": {
            "n": len(asl0),
            "orig": dataset_rates(asl0, "n_orig"),
            "pad35": dataset_rates(asl0, "n_pad35"),
            "pad50": dataset_rates(asl0, "n_pad50"),
            "overlays": asl0_paths,
        },
        "landmarks_good_matches": _landmark_subset(close),
        "landmarks_far_matches": far_paths,
        "landmarks_far_summary": _landmark_subset(far),
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()


LANDMARK_TYPE = pa.struct(
    [
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("z", pa.float32()),
    ]
)
HAND_TYPE = pa.struct(
    [
        ("slot", pa.int8()),
        ("handedness", pa.string()),
        ("handedness_score", pa.float32()),
        ("mp_index", pa.int8()),
        ("landmarks", pa.list_(LANDMARK_TYPE)),
    ]
)
HAGRID_LANDMARK_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("dataset", pa.string()),
        ("split", pa.string()),
        ("class_id", pa.string()),
        ("class_index", pa.int16()),
        ("source_label", pa.string()),
        ("parquet_path", pa.string()),
        ("row_index", pa.int32()),
        ("image_id", pa.string()),
        ("sha256", pa.string()),
        ("subject_id", pa.string()),
        ("width", pa.int16()),
        ("height", pa.int16()),
        ("n_hands", pa.int8()),
        ("status", pa.string()),
        ("fail_reason", pa.string()),
        ("detect_ms", pa.float32()),
        ("hands", pa.list_(HAND_TYPE)),
    ]
)


def order_detected_hands(result) -> list[dict]:
    """Ordre stable: Left, puis Right, puis poignet le plus a gauche."""
    hands = []
    n = len(result.hand_landmarks)
    for i in range(n):
        lms = result.hand_landmarks[i]
        handed = result.handedness[i][0] if i < len(result.handedness) and result.handedness[i] else None
        points = []
        for lm in lms:
            points.append(
                {
                    "x": float(lm.x),
                    "y": float(lm.y),
                    "z": None if lm.z is None else float(lm.z),
                }
            )
        hands.append(
            {
                "handedness": None if handed is None else handed.category_name,
                "handedness_score": None if handed is None else float(handed.score),
                "mp_index": i,
                "landmarks": points,
                "wrist_x": float(lms[0].x),
            }
        )
    rank = {"Left": 0, "Right": 1}
    hands.sort(key=lambda h: (rank.get(h["handedness"], 2), h["wrist_x"]))
    ordered = []
    for slot, hand in enumerate(hands):
        ordered.append(
            {
                "slot": slot,
                "handedness": hand["handedness"],
                "handedness_score": hand["handedness_score"],
                "mp_index": hand["mp_index"],
                "landmarks": hand["landmarks"],
            }
        )
    return ordered


def verify_hagrid_landmarks(path: Path, refs: list[dict]) -> dict:
    table = pq.read_table(path)
    rows = table.to_pylist()
    hagrid_refs = [r for r in refs if r["dataset"] == "hagrid_v2_512px"]
    ref_by_id = {r["sample_id"]: r for r in hagrid_refs}
    out_ids = [r["sample_id"] for r in rows]
    problems = []
    if len(rows) != len(hagrid_refs):
        problems.append(f"effectif {len(rows)} != references HaGRID {len(hagrid_refs)}")
    if set(out_ids) != set(ref_by_id):
        problems.append("sample_id differents des references HaGRID")
    if len(out_ids) != len(set(out_ids)):
        problems.append("sample_id dupliques dans la sortie")
    if any(r["dataset"] != "hagrid_v2_512px" for r in rows):
        problems.append("des lignes non HaGRID sont presentes")
    if any(str(r["sample_id"]).startswith("asl_hg:") for r in rows):
        problems.append("des lignes ASL-HG sont presentes")

    n_fail = 0
    n_one = 0
    n_two = 0
    n_zero_vectors = 0
    n_bad_len = 0
    n_missing_z = 0
    n_order_issues = 0
    split_counts = Counter()
    for rec in rows:
        ref = ref_by_id.get(rec["sample_id"])
        split_counts[rec["split"]] += 1
        if ref is None or rec["split"] != ref["split"] or rec["class_id"] != ref["class_id"]:
            problems.append(f"reference incoherente pour {rec['sample_id']}")
            break
        if rec["parquet_path"] != ref["parquet_path"] or int(rec["row_index"]) != int(ref["row_index"]):
            problems.append(f"source incoherente pour {rec['sample_id']}")
            break
        hands = rec["hands"] or []
        if rec["n_hands"] != len(hands):
            problems.append(f"n_hands incoherent pour {rec['sample_id']}")
            break
        if rec["n_hands"] == 0:
            n_fail += 1
            if rec["status"] != "failed" or hands:
                problems.append(f"echec mal encode pour {rec['sample_id']}")
                break
            if rec["fail_reason"] in (None, ""):
                problems.append(f"fail_reason manquant pour {rec['sample_id']}")
                break
        elif rec["n_hands"] == 1:
            n_one += 1
        elif rec["n_hands"] == 2:
            n_two += 1
        else:
            problems.append(f"n_hands invalide pour {rec['sample_id']}")
            break
        if rec["n_hands"] > 0 and rec["status"] != "ok":
            problems.append(f"status ok manquant pour {rec['sample_id']}")
            break
        handed = [h["handedness"] for h in hands]
        if rec["n_hands"] == 2 and handed == ["Right", "Left"]:
            n_order_issues += 1
        for hand in hands:
            pts = hand["landmarks"] or []
            if len(pts) != 21:
                n_bad_len += 1
            coords = [(p["x"], p["y"], p["z"]) for p in pts]
            if coords and all(c[0] == 0 and c[1] == 0 and (c[2] == 0 or c[2] is None) for c in coords):
                n_zero_vectors += 1
            if any(p["z"] is None for p in pts):
                n_missing_z += 1
    if n_zero_vectors:
        problems.append(f"{n_zero_vectors} mains ont un vecteur de zeros")
    if n_bad_len:
        problems.append(f"{n_bad_len} mains n'ont pas 21 landmarks")
    if n_order_issues:
        problems.append(f"{n_order_issues} paires Right/Left non reordonnees")
    expected_splits = Counter(r["split"] for r in hagrid_refs)
    if split_counts != expected_splits:
        problems.append(f"splits {dict(split_counts)} != {dict(expected_splits)}")
    return {
        "n_rows": len(rows),
        "n_failed": n_fail,
        "n_one_hand": n_one,
        "n_two_hands": n_two,
        "n_success": n_one + n_two,
        "splits": dict(split_counts),
        "n_missing_z_hands": n_missing_z,
        "problems": problems,
        "ok": not problems,
    }


_WORKER_LANDMARKER = None


def default_extract_workers() -> int:
    n = os.cpu_count() or 1
    return max(1, min(4, n))


def limit_worker_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ[key] = "1"


def _extract_worker_init() -> None:
    global _WORKER_LANDMARKER
    limit_worker_threads()
    _WORKER_LANDMARKER = make_landmarker(MIN_DET_CONF)


def _extract_asl_worker_init() -> None:
    global _WORKER_LANDMARKER
    limit_worker_threads()
    _WORKER_LANDMARKER = make_landmarker(ASL_DET_CONF)


def remap_padded_hands(hands: list[dict], width: int, height: int, border: int) -> list[dict]:
    new_w = width + 2 * border
    new_h = height + 2 * border
    remapped = []
    for hand in hands:
        points = []
        for point in hand["landmarks"]:
            points.append(
                {
                    "x": (float(point["x"]) * new_w - border) / width,
                    "y": (float(point["y"]) * new_h - border) / height,
                    "z": point["z"],
                }
            )
        remapped.append(
            {
                "slot": hand["slot"],
                "handedness": hand["handedness"],
                "handedness_score": hand["handedness_score"],
                "mp_index": hand["mp_index"],
                "landmarks": points,
            }
        )
    return remapped


def record_from_blob_asl(landmarker, ref: dict, blob_bytes: bytes) -> dict:
    width = height = None
    hands = []
    status = "failed"
    fail_reason = None
    detect_ms = None
    try:
        with Image.open(io.BytesIO(blob_bytes)) as im:
            rgb_im = im.convert("RGB")
            width, height = rgb_im.size
            rgb = np.asarray(rgb_im)
        use_padding = ref["class_id"] != "asl_hg:0"
        detect_rgb = rgb
        border = 0
        if use_padding:
            detect_rgb, border = pad_rgb(rgb, ASL_PAD_FRAC)
        t0 = time.perf_counter()
        result = detect_hands(landmarker, detect_rgb)
        detect_ms = (time.perf_counter() - t0) * 1000
        hands = order_detected_hands(result)
        if use_padding and hands:
            hands = remap_padded_hands(hands, width, height, border)
        if hands:
            status = "ok"
            fail_reason = None
        else:
            fail_reason = "no_hand_detected"
    except Exception as exc:  # noqa: BLE001
        fail_reason = f"decode_or_detect_error:{type(exc).__name__}"
        hands = []
    return {
        "sample_id": ref["sample_id"],
        "dataset": ref["dataset"],
        "split": ref["split"],
        "class_id": ref["class_id"],
        "class_index": int(ref["class_index"]),
        "source_label": ref["source_label"],
        "parquet_path": ref["parquet_path"],
        "row_index": int(ref["row_index"]),
        "image_id": ref["image_id"],
        "sha256": ref["sha256"],
        "subject_id": ref["subject_id"],
        "width": width,
        "height": height,
        "n_hands": len(hands),
        "status": status,
        "fail_reason": fail_reason,
        "detect_ms": detect_ms,
        "hands": hands,
    }


def record_from_blob(landmarker, ref: dict, blob_bytes: bytes) -> dict:
    width = height = None
    hands = []
    status = "failed"
    fail_reason = None
    detect_ms = None
    try:
        with Image.open(io.BytesIO(blob_bytes)) as im:
            rgb_im = im.convert("RGB")
            width, height = rgb_im.size
            rgb = np.asarray(rgb_im)
        t0 = time.perf_counter()
        result = detect_hands(landmarker, rgb)
        detect_ms = (time.perf_counter() - t0) * 1000
        hands = order_detected_hands(result)
        if hands:
            status = "ok"
            fail_reason = None
        else:
            fail_reason = "no_hand_detected"
    except Exception as exc:  # noqa: BLE001
        fail_reason = f"decode_or_detect_error:{type(exc).__name__}"
        hands = []
    return {
        "sample_id": ref["sample_id"],
        "dataset": ref["dataset"],
        "split": ref["split"],
        "class_id": ref["class_id"],
        "class_index": int(ref["class_index"]),
        "source_label": ref["source_label"],
        "parquet_path": ref["parquet_path"],
        "row_index": int(ref["row_index"]),
        "image_id": ref["image_id"],
        "sha256": ref["sha256"],
        "subject_id": ref["subject_id"],
        "width": width,
        "height": height,
        "n_hands": len(hands),
        "status": status,
        "fail_reason": fail_reason,
        "detect_ms": detect_ms,
        "hands": hands,
    }


EXTRACT_CHUNK = 512


def shard_path_for(rel: str, chunk_id: int) -> Path:
    return LANDMARKS_DIR / "_hagrid_parts" / f"{Path(rel).stem}_{chunk_id:04d}.parquet"


def build_extract_jobs(by_file: dict[str, list[dict]]) -> list[tuple[str, list[dict], str]]:
    jobs = []
    for rel, rows in sorted(by_file.items()):
        ordered = sorted(rows, key=lambda row: int(row["row_index"]))
        for chunk_id, start in enumerate(range(0, len(ordered), EXTRACT_CHUNK)):
            chunk = ordered[start : start + EXTRACT_CHUNK]
            jobs.append((rel, chunk, str(shard_path_for(rel, chunk_id))))
    return jobs


def _extract_file_job(job: tuple[str, list[dict], str]) -> dict:
    rel, refs, shard_str = job
    shard = Path(shard_str)
    expected_ids = {row["sample_id"] for row in refs}
    if shard.exists():
        try:
            existing = pq.read_table(shard).to_pylist()
        except Exception:
            existing = []
        if {row["sample_id"] for row in existing} == expected_ids:
            return {
                "rel": rel,
                "n": len(existing),
                "resumed": True,
                "n_fail": sum(r["n_hands"] == 0 for r in existing),
                "n_one": sum(r["n_hands"] == 1 for r in existing),
                "n_two": sum(r["n_hands"] >= 2 for r in existing),
            }
        shard.unlink()

    needed = {int(row["row_index"]): row for row in refs}
    landmarker = _WORKER_LANDMARKER
    close_landmarker = False
    if landmarker is None:
        landmarker = make_landmarker(MIN_DET_CONF)
        close_landmarker = True
    shard_rows = []
    try:
        pf = pq.ParquetFile(ROOT / rel)
        row_index = 0
        remaining = set(needed)
        for rec_batch in pf.iter_batches(batch_size=64, columns=["image"]):
            blobs = rec_batch.column("image").to_pylist()
            for blob in blobs:
                ref = needed.get(row_index)
                row_index += 1
                if ref is None:
                    continue
                remaining.discard(int(ref["row_index"]))
                shard_rows.append(record_from_blob(landmarker, ref, blob["bytes"]))
            if not remaining:
                break
        if remaining:
            raise RuntimeError(f"Lignes introuvables dans {rel}: {sorted(remaining)[:8]}")
        shard.parent.mkdir(parents=True, exist_ok=True)
        tmp_shard = shard.with_suffix(".parquet.tmp")
        pq.write_table(
            pa.Table.from_pylist(shard_rows, schema=HAGRID_LANDMARK_SCHEMA),
            tmp_shard,
            compression="zstd",
        )
        tmp_shard.replace(shard)
    finally:
        if close_landmarker:
            landmarker.close()
    return {
        "rel": rel,
        "n": len(shard_rows),
        "resumed": False,
        "n_fail": sum(r["n_hands"] == 0 for r in shard_rows),
        "n_one": sum(r["n_hands"] == 1 for r in shard_rows),
        "n_two": sum(r["n_hands"] >= 2 for r in shard_rows),
    }


def extract_hagrid(limit: int | None = None, workers: int | None = None) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    refs = load_references()
    hagrid_refs = [r for r in refs if r["dataset"] == "hagrid_v2_512px"]
    if limit is not None:
        hagrid_refs = hagrid_refs[:limit]
    n_workers = default_extract_workers() if workers is None else max(1, workers)
    print(f"HaGRID a extraire: {len(hagrid_refs)} workers={n_workers}", flush=True)

    by_file: dict[str, list[dict]] = defaultdict(list)
    for row in hagrid_refs:
        by_file[row["parquet_path"]].append(row)

    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    parts_dir = LANDMARKS_DIR / "_hagrid_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = HAGRID_LANDMARKS.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    jobs = build_extract_jobs(by_file)
    n_done = 0
    n_fail = 0
    n_one = 0
    n_two = 0
    t_start = time.perf_counter()

    def consume_info(info: dict) -> None:
        nonlocal n_done, n_fail, n_one, n_two
        n_done += info["n"]
        n_fail += info["n_fail"]
        n_one += info["n_one"]
        n_two += info["n_two"]
        elapsed = time.perf_counter() - t_start
        tag = "reprise" if info["resumed"] else "ok"
        print(
            f"  {n_done}/{len(hagrid_refs)} {tag} {Path(info['rel']).name} "
            f"ok={n_one + n_two} fail={n_fail} {elapsed:.1f}s",
            flush=True,
        )

    if n_workers == 1:
        for job in jobs:
            print(f"Lecture {job[0]} ({len(job[1])} images)...", flush=True)
            consume_info(_extract_file_job(job))
    else:
        limit_worker_threads()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_extract_worker_init) as pool:
            futures = {pool.submit(_extract_file_job, job): job[0] for job in jobs}
            for fut in as_completed(futures):
                consume_info(fut.result())

    records_by_id: dict[str, dict] = {}
    detect_times = []
    for rel, _rows, shard_str in jobs:
        shard_rows = pq.read_table(shard_str).to_pylist()
        for rec in shard_rows:
            records_by_id[rec["sample_id"]] = rec
            if rec["detect_ms"] is not None:
                detect_times.append(rec["detect_ms"])

    missing = [row["sample_id"] for row in hagrid_refs if row["sample_id"] not in records_by_id]
    if missing:
        raise RuntimeError(f"Extractions manquantes: {missing[:8]}")
    ordered = [records_by_id[row["sample_id"]] for row in hagrid_refs]
    pq.write_table(pa.Table.from_pylist(ordered, schema=HAGRID_LANDMARK_SCHEMA), tmp_path, compression="zstd")
    tmp_path.replace(HAGRID_LANDMARKS)
    for shard in parts_dir.glob("*.parquet"):
        shard.unlink()
    if parts_dir.exists() and not any(parts_dir.iterdir()):
        parts_dir.rmdir()

    elapsed = time.perf_counter() - t_start
    times = np.array(detect_times) if detect_times else np.array([0.0])
    verification = verify_hagrid_landmarks(HAGRID_LANDMARKS, refs if limit is None else hagrid_refs)
    summary = {
        "output": str(HAGRID_LANDMARKS.relative_to(ROOT).as_posix()),
        "config": {
            "image": "originale",
            "padding": False,
            "num_hands": NUM_HANDS,
            "min_hand_detection_confidence": MIN_DET_CONF,
            "min_hand_presence_confidence": MIN_DET_CONF,
            "hand_order": "Left puis Right, puis poignet le plus a gauche",
            "workers": n_workers,
        },
        "n_processed": n_done,
        "n_success": n_one + n_two,
        "n_failed": n_fail,
        "n_one_hand": n_one,
        "n_two_hands": n_two,
        "elapsed_s": round(elapsed, 2),
        "mean_ms_per_image_total": round(elapsed * 1000 / n_done, 2) if n_done else None,
        "detect_ms": {
            "mean": float(times.mean()),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        },
        "verification": verification,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()
    if not verification["ok"]:
        raise RuntimeError("Verification extraction HaGRID echouee")


def verify_asl_landmarks(path: Path, refs: list[dict]) -> dict:
    table = pq.read_table(path)
    rows = table.to_pylist()
    asl_refs = [r for r in refs if r["dataset"] == "asl_hg"]
    ref_by_id = {r["sample_id"]: r for r in asl_refs}
    out_ids = [r["sample_id"] for r in rows]
    problems = []
    hagrid_schema = pq.read_schema(HAGRID_LANDMARKS) if HAGRID_LANDMARKS.exists() else HAGRID_LANDMARK_SCHEMA
    if table.schema != hagrid_schema and table.schema != HAGRID_LANDMARK_SCHEMA:
        problems.append("schema different de hagrid_mediapipe.parquet")
    if len(rows) != len(asl_refs):
        problems.append(f"effectif {len(rows)} != references ASL-HG {len(asl_refs)}")
    if set(out_ids) != set(ref_by_id):
        problems.append("sample_id differents des references ASL-HG")
    if len(out_ids) != len(set(out_ids)):
        problems.append("sample_id dupliques dans la sortie")
    if any(r["dataset"] != "asl_hg" for r in rows):
        problems.append("des lignes non ASL-HG sont presentes")
    if any(str(r["sample_id"]).startswith("hagrid:") for r in rows):
        problems.append("des lignes HaGRID sont presentes")

    n_fail = 0
    n_one = 0
    n_two = 0
    n_zero_vectors = 0
    n_bad_len = 0
    n_missing_z = 0
    n_order_issues = 0
    split_counts = Counter()
    class_counts = Counter()
    for rec in rows:
        ref = ref_by_id.get(rec["sample_id"])
        split_counts[rec["split"]] += 1
        class_counts[rec["class_id"]] += 1
        if ref is None or rec["split"] != ref["split"] or rec["class_id"] != ref["class_id"]:
            problems.append(f"reference incoherente pour {rec['sample_id']}")
            break
        if rec["parquet_path"] != ref["parquet_path"] or int(rec["row_index"]) != int(ref["row_index"]):
            problems.append(f"source incoherente pour {rec['sample_id']}")
            break
        if rec["image_id"] != ref["image_id"] or rec["sha256"] != ref["sha256"] or rec["subject_id"] != ref["subject_id"]:
            problems.append(f"identifiants incoherents pour {rec['sample_id']}")
            break
        if int(rec["class_index"]) != int(ref["class_index"]) or rec["source_label"] != ref["source_label"]:
            problems.append(f"classe incoherente pour {rec['sample_id']}")
            break
        hands = rec["hands"] or []
        if rec["n_hands"] != len(hands):
            problems.append(f"n_hands incoherent pour {rec['sample_id']}")
            break
        if rec["n_hands"] == 0:
            n_fail += 1
            if rec["status"] != "failed" or hands:
                problems.append(f"echec mal encode pour {rec['sample_id']}")
                break
            if rec["fail_reason"] != "no_hand_detected":
                problems.append(f"fail_reason invalide pour {rec['sample_id']}")
                break
        elif rec["n_hands"] == 1:
            n_one += 1
        elif rec["n_hands"] == 2:
            n_two += 1
        else:
            problems.append(f"n_hands invalide pour {rec['sample_id']}")
            break
        if rec["n_hands"] > 0 and (rec["status"] != "ok" or rec["fail_reason"] not in (None, "")):
            problems.append(f"status ok manquant pour {rec['sample_id']}")
            break
        handed = [h["handedness"] for h in hands]
        if rec["n_hands"] == 2 and handed == ["Right", "Left"]:
            n_order_issues += 1
        for hand in hands:
            pts = hand["landmarks"] or []
            if len(pts) != 21:
                n_bad_len += 1
            coords = [(p["x"], p["y"], p["z"]) for p in pts]
            if coords and all(c[0] == 0 and c[1] == 0 and (c[2] == 0 or c[2] is None) for c in coords):
                n_zero_vectors += 1
            if any(p["z"] is None for p in pts):
                n_missing_z += 1
    if n_zero_vectors:
        problems.append(f"{n_zero_vectors} mains ont un vecteur de zeros")
    if n_bad_len:
        problems.append(f"{n_bad_len} mains n'ont pas 21 landmarks")
    if n_order_issues:
        problems.append(f"{n_order_issues} paires Right/Left non reordonnees")
    expected_splits = Counter(r["split"] for r in asl_refs)
    if split_counts != expected_splits:
        problems.append(f"splits {dict(split_counts)} != {dict(expected_splits)}")
    expected_classes = Counter(r["class_id"] for r in asl_refs)
    if class_counts != expected_classes:
        problems.append("effectifs par classe differents des references ASL-HG")
    return {
        "n_rows": len(rows),
        "n_failed": n_fail,
        "n_one_hand": n_one,
        "n_two_hands": n_two,
        "n_success": n_one + n_two,
        "splits": dict(split_counts),
        "n_classes": len(class_counts),
        "n_missing_z_hands": n_missing_z,
        "schema_compatible_hagrid": table.schema == hagrid_schema or table.schema == HAGRID_LANDMARK_SCHEMA,
        "problems": problems,
        "ok": not problems,
    }


def build_asl_jobs(by_file: dict[str, list[dict]]) -> list[tuple[str, list[dict]]]:
    jobs = []
    for rel, rows in sorted(by_file.items()):
        ordered = sorted(rows, key=lambda row: int(row["row_index"]))
        for start in range(0, len(ordered), EXTRACT_CHUNK):
            jobs.append((rel, ordered[start : start + EXTRACT_CHUNK]))
    return jobs


def _extract_asl_chunk(job: tuple[str, list[dict]]) -> list[dict]:
    rel, refs = job
    needed = {int(row["row_index"]): row for row in refs}
    landmarker = _WORKER_LANDMARKER
    close_landmarker = False
    if landmarker is None:
        landmarker = make_landmarker(ASL_DET_CONF)
        close_landmarker = True
    rows = []
    try:
        pf = pq.ParquetFile(ROOT / rel)
        row_index = 0
        remaining = set(needed)
        for rec_batch in pf.iter_batches(batch_size=64, columns=["image"]):
            blobs = rec_batch.column("image").to_pylist()
            for blob in blobs:
                ref = needed.get(row_index)
                row_index += 1
                if ref is None:
                    continue
                remaining.discard(int(ref["row_index"]))
                rows.append(record_from_blob_asl(landmarker, ref, blob["bytes"]))
            if not remaining:
                break
        if remaining:
            raise RuntimeError(f"Lignes introuvables dans {rel}: {sorted(remaining)[:8]}")
    finally:
        if close_landmarker:
            landmarker.close()
    return rows


def extract_asl(limit: int | None = None, workers: int | None = None) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    refs = load_references()
    asl_refs = [r for r in refs if r["dataset"] == "asl_hg"]
    if limit is not None:
        asl_refs = asl_refs[:limit]
    n_workers = default_extract_workers() if workers is None else max(1, workers)
    print(f"ASL-HG a extraire: {len(asl_refs)} workers={n_workers}", flush=True)

    by_file: dict[str, list[dict]] = defaultdict(list)
    for row in asl_refs:
        by_file[row["parquet_path"]].append(row)

    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = ASL_LANDMARKS.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    jobs = build_asl_jobs(by_file)
    records_by_id: dict[str, dict] = {}
    n_done = 0
    n_fail = 0
    n_one = 0
    n_two = 0
    detect_times = []
    t_start = time.perf_counter()

    def consume(batch_records: list[dict]) -> None:
        nonlocal n_done, n_fail, n_one, n_two
        for rec in batch_records:
            records_by_id[rec["sample_id"]] = rec
            if rec["n_hands"] == 0:
                n_fail += 1
            elif rec["n_hands"] == 1:
                n_one += 1
            else:
                n_two += 1
            if rec["detect_ms"] is not None:
                detect_times.append(rec["detect_ms"])
            n_done += 1
        elapsed = time.perf_counter() - t_start
        print(
            f"  {n_done}/{len(asl_refs)} ok={n_one + n_two} fail={n_fail} {elapsed:.1f}s",
            flush=True,
        )

    if n_workers == 1:
        landmarker = make_landmarker(ASL_DET_CONF)
        try:
            global _WORKER_LANDMARKER
            _WORKER_LANDMARKER = landmarker
            for job in jobs:
                consume(_extract_asl_chunk(job))
        finally:
            _WORKER_LANDMARKER = None
            landmarker.close()
    else:
        limit_worker_threads()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_extract_asl_worker_init) as pool:
            futures = [pool.submit(_extract_asl_chunk, job) for job in jobs]
            for fut in as_completed(futures):
                consume(fut.result())

    missing = [row["sample_id"] for row in asl_refs if row["sample_id"] not in records_by_id]
    if missing:
        raise RuntimeError(f"Extractions manquantes: {missing[:8]}")
    ordered = [records_by_id[row["sample_id"]] for row in asl_refs]
    pq.write_table(pa.Table.from_pylist(ordered, schema=HAGRID_LANDMARK_SCHEMA), tmp_path, compression="zstd")
    tmp_path.replace(ASL_LANDMARKS)

    elapsed = time.perf_counter() - t_start
    times = np.array(detect_times) if detect_times else np.array([0.0])
    verification = verify_asl_landmarks(ASL_LANDMARKS, refs if limit is None else asl_refs)
    by_class = {}
    grouped = defaultdict(list)
    for rec in ordered:
        grouped[rec["class_id"]].append(rec)
    for class_id, items in sorted(grouped.items()):
        n = len(items)
        n_ge1 = sum(r["n_hands"] >= 1 for r in items)
        n_two_c = sum(r["n_hands"] >= 2 for r in items)
        by_class[class_id] = {
            "n": n,
            "n_ge1": n_ge1,
            "detect_ge1": round(n_ge1 / n, 4) if n else None,
            "n_two": n_two_c,
            "detect_two": round(n_two_c / n, 4) if n else None,
            "n_fail": sum(r["n_hands"] == 0 for r in items),
        }
    by_split = {}
    split_groups = defaultdict(list)
    for rec in ordered:
        split_groups[rec["split"]].append(rec)
    for split, items in sorted(split_groups.items()):
        n = len(items)
        n_ge1 = sum(r["n_hands"] >= 1 for r in items)
        n_two_s = sum(r["n_hands"] >= 2 for r in items)
        by_split[split] = {
            "n": n,
            "n_ge1": n_ge1,
            "detect_ge1": round(n_ge1 / n, 4) if n else None,
            "n_two": n_two_s,
            "n_fail": sum(r["n_hands"] == 0 for r in items),
        }
    n = len(ordered)
    summary = {
        "output": str(ASL_LANDMARKS.relative_to(ROOT).as_posix()),
        "config": {
            "letters": "padding_35_seuil_0.3_recalage_image_originale",
            "class_0": "image_originale_seuil_0.3",
            "num_hands": NUM_HANDS,
            "min_hand_detection_confidence": ASL_DET_CONF,
            "min_hand_presence_confidence": ASL_DET_CONF,
            "hand_order": "Left puis Right, puis poignet le plus a gauche",
            "workers": n_workers,
        },
        "n_processed": n,
        "n_ge1": n_one + n_two,
        "detect_ge1": round((n_one + n_two) / n, 4) if n else None,
        "n_two_hands": n_two,
        "detect_two": round(n_two / n, 4) if n else None,
        "n_failed": n_fail,
        "n_one_hand": n_one,
        "by_class": by_class,
        "by_split": by_split,
        "elapsed_s": round(elapsed, 2),
        "mean_ms_per_image_total": round(elapsed * 1000 / n, 2) if n else None,
        "detect_ms": {
            "mean": float(times.mean()),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        },
        "verification": verification,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()
    if not verification["ok"]:
        raise RuntimeError("Verification extraction ASL-HG echouee")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "diagnostic":
        run_diagnostic()
    elif len(sys.argv) > 1 and sys.argv[1] == "extract-hagrid":
        limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else None
        extract_hagrid(limit, workers)
    elif len(sys.argv) > 1 and sys.argv[1] == "extract-asl":
        limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else None
        extract_asl(limit, workers)
    else:
        main()
