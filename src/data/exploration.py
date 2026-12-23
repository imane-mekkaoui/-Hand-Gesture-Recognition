"""Analyse des datasets bruts. Ne modifie aucune image."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUT_JSON = REPORTS / "data_analysis.json"

ASL_LABELS = [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
HAGRID_LABELS = [
    "call",
    "dislike",
    "fist",
    "four",
    "grabbing",
    "grip",
    "hand_heart",
    "hand_heart2",
    "holy",
    "like",
    "little_finger",
    "middle_finger",
    "mute",
    "no_gesture",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "point",
    "rock",
    "stop",
    "stop_inverted",
    "take_picture",
    "three",
    "three2",
    "three3",
    "three_gun",
    "thumb_index",
    "thumb_index2",
    "timeout",
    "two_up",
    "two_up_inverted",
    "xsign",
]
HAGRID_BIMANUAL = {
    "hand_heart",
    "hand_heart2",
    "thumb_index2",
    "timeout",
    "holy",
    "take_picture",
    "xsign",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_and_hash(data: bytes) -> tuple[dict | None, str | None, str | None]:
    try:
        return inspect_image(data), sha256_bytes(data), None
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)


def inspect_image(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
        mode, fmt = im.mode, im.format
        # Décodage réduit : assez pour vérifier la lisibilité et estimer la netteté.
        im.draft("L", (160, 160))
        gray_im = im.convert("L")
        gray_im.thumbnail((160, 160))
        gray = np.asarray(gray_im, dtype=np.float32)
        if gray.size == 0:
            blur = 0.0
        else:
            blur = float(np.diff(gray, axis=0).var() + np.diff(gray, axis=1).var())
        return {
            "width": width,
            "height": height,
            "mode": mode,
            "format": fmt,
            "blur_var": blur,
        }


def duplicate_groups(hash_to_ids: dict[str, list[str]]) -> dict:
    groups = {h: ids for h, ids in hash_to_ids.items() if len(ids) > 1}
    extra = sum(len(ids) - 1 for ids in groups.values())
    return {
        "n_groups": len(groups),
        "n_extra_copies": extra,
        "examples": [
            {"sha256": h, "n": len(ids), "ids": ids[:8]}
            for h, ids in list(groups.items())[:20]
        ],
    }


def analyze_leap() -> dict:
    root = RAW / "leapGestRecog"
    files = sorted(p for p in root.rglob("*.png"))
    subjects: Counter[str] = Counter()
    gestures: Counter[str] = Counter()
    dims: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    hashes: dict[str, list[str]] = defaultdict(list)
    bad = []
    blur_vals = []
    folder_hashes: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)

    def _inspect_leap(path: Path):
        rel = path.relative_to(root).as_posix()
        parts = path.relative_to(root).parts
        try:
            data = path.read_bytes()
            info = inspect_image(data)
            digest = sha256_bytes(data)
            return rel, parts, path.name, info, digest, None
        except Exception as exc:  # noqa: BLE001
            return rel, parts, path.name, None, None, str(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for rel, parts, name, info, digest, error in pool.map(_inspect_leap, files, chunksize=32):
            if error is not None:
                bad.append({"file": rel, "error": error})
                continue
            hashes[digest].append(rel)
            subjects[parts[0]] += 1
            gestures[parts[1]] += 1
            dims[f"{info['width']}x{info['height']}"] += 1
            modes[info["mode"]] += 1
            blur_vals.append(info["blur_var"])
            folder_hashes[(parts[0], parts[1])].append((name, digest))

    # Frames identiques consécutives dans un même dossier.
    consecutive_identical = 0
    for items in folder_hashes.values():
        items_sorted = sorted(items)
        for i in range(1, len(items_sorted)):
            if items_sorted[i][1] == items_sorted[i - 1][1]:
                consecutive_identical += 1

    # Comparaison sujet 02 / 08_palm_moved vs sujet 05 / 08_palm_moved.
    a = {d for _, d in folder_hashes.get(("02", "08_palm_moved"), [])}
    b = {d for _, d in folder_hashes.get(("05", "08_palm_moved"), [])}
    cross_02_05 = {
        "n_unique_02": len(a),
        "n_unique_05": len(b),
        "n_shared_hashes": len(a & b),
        "share_of_02": round(len(a & b) / len(a), 4) if a else None,
    }

    blur_arr = np.array(blur_vals) if blur_vals else np.array([0.0])
    return {
        "n_files": len(files),
        "n_readable": len(files) - len(bad),
        "bad_images": bad,
        "subjects": dict(sorted(subjects.items())),
        "gestures": dict(sorted(gestures.items())),
        "dims": dict(dims),
        "modes": dict(modes),
        "duplicates": duplicate_groups(hashes),
        "consecutive_identical_frames": consecutive_identical,
        "subject02_vs_05_palm_moved": cross_02_05,
        "blur_var": {
            "min": float(blur_arr.min()),
            "p05": float(np.percentile(blur_arr, 5)),
            "median": float(np.median(blur_arr)),
            "p95": float(np.percentile(blur_arr, 95)),
            "max": float(blur_arr.max()),
        },
    }


def iter_parquet_rows(path: Path, columns: list[str]):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256, columns=columns):
        data = {col: batch.column(col).to_pylist() for col in columns}
        for i in range(batch.num_rows):
            yield {col: data[col][i] for col in columns}


def analyze_asl() -> dict:
    base = RAW / "asl_hg_hf" / "data"
    splits = {
        "train": base / "train-00000-of-00001.parquet",
        "test": base / "test-00000-of-00001.parquet",
    }
    result = {"splits": {}, "bad_images": [], "duplicates": {}, "cross_split_hash_overlap": 0}
    split_hashes: dict[str, set[str]] = {}
    all_hashes: dict[str, list[str]] = defaultdict(list)
    participants_by_split: dict[str, set[str]] = {}

    for split, path in splits.items():
        class_counts: Counter[str] = Counter()
        participant_counts: Counter[str] = Counter()
        dims: Counter[str] = Counter()
        modes: Counter[str] = Counter()
        formats: Counter[str] = Counter()
        hashes: set[str] = set()
        blur_vals = []
        n = 0
        rows = list(iter_parquet_rows(path, ["image", "label", "participant_id"]))
        blobs = [row["image"]["bytes"] for row in rows]
        with ThreadPoolExecutor(max_workers=8) as pool:
            inspected = list(pool.map(inspect_and_hash, blobs, chunksize=16))
        for row, (info, digest, error) in zip(rows, inspected):
            n += 1
            label = ASL_LABELS[int(row["label"])]
            pid = row["participant_id"]
            image = row["image"]
            name = image.get("path") or f"{split}_{n}"
            if error is not None:
                result["bad_images"].append({"split": split, "path": name, "error": error})
                continue
            hashes.add(digest)
            all_hashes[digest].append(f"{split}:{name}")
            class_counts[label] += 1
            participant_counts[pid] += 1
            dims[f"{info['width']}x{info['height']}"] += 1
            modes[info["mode"]] += 1
            formats[str(info["format"])] += 1
            blur_vals.append(info["blur_var"])
        split_hashes[split] = hashes
        participants_by_split[split] = set(participant_counts)
        blur_arr = np.array(blur_vals) if blur_vals else np.array([0.0])
        result["splits"][split] = {
            "rows": n,
            "readable": n - sum(1 for b in result["bad_images"] if b["split"] == split),
            "classes": dict(sorted(class_counts.items())),
            "participants": dict(sorted(participant_counts.items())),
            "n_unique_dims": len(dims),
            "top_dims": dict(dims.most_common(10)),
            "modes": dict(modes),
            "formats": dict(formats),
            "blur_var": {
                "min": float(blur_arr.min()),
                "median": float(np.median(blur_arr)),
                "max": float(blur_arr.max()),
            },
        }

    overlap_hashes = split_hashes["train"] & split_hashes["test"]
    overlap_participants = participants_by_split["train"] & participants_by_split["test"]
    result["duplicates"] = duplicate_groups(all_hashes)
    result["cross_split_hash_overlap"] = len(overlap_hashes)
    result["participant_overlap"] = sorted(overlap_participants)
    result["n_images"] = sum(result["splits"][s]["rows"] for s in result["splits"])
    return result


def load_hagrid_annotations(split: str) -> dict[str, dict]:
    folder = RAW / "hagrid_v2_512px" / "annotations" / split
    index = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for uuid, rec in data.items():
            labels = rec.get("labels") or []
            index[uuid] = {
                "user_id": rec.get("user_id"),
                "labels": labels,
                "n_bboxes": len(rec.get("bboxes") or []),
                "n_gesture_labels": len([lb for lb in labels if lb != "no_gesture"]),
                "has_landmarks": bool(rec.get("hand_landmarks")),
            }
        del data
    return index


def analyze_hagrid() -> dict:
    root = RAW / "hagrid_v2_512px"
    split_files = {
        "train": sorted((root / "train").glob("*.parquet")),
        "val": sorted((root / "val").glob("*.parquet")),
        "test": sorted((root / "test").glob("*.parquet")),
    }
    result = {
        "splits": {},
        "bad_images": [],
        "missing_annotations": [],
        "label_mismatches": 0,
        "duplicates": {},
        "user_overlap": {},
    }
    all_hashes: dict[str, list[str]] = defaultdict(list)
    users_by_split: dict[str, set[str]] = {}
    hashes_by_split: dict[str, set[str]] = {}

    for split, files in split_files.items():
        print(f"HaGRID annotations {split}...", flush=True)
        annotations = load_hagrid_annotations(split)
        print(f"  annotations={len(annotations)}", flush=True)
        class_counts: Counter[str] = Counter()
        dims: Counter[str] = Counter()
        modes: Counter[str] = Counter()
        users: Counter[str] = Counter()
        hashes: set[str] = set()
        blur_vals = []
        n = 0
        n_two_hands = 0
        n_bimanual_class = 0
        n_missing_user = 0
        n_with_landmarks = 0
        missing = 0
        for path in files:
            print(f"  {path.name}", flush=True)
            rows = list(iter_parquet_rows(path, ["image", "label", "file_name"]))
            blobs = [row["image"]["bytes"] for row in rows]
            with ThreadPoolExecutor(max_workers=8) as pool:
                inspected = list(pool.map(inspect_and_hash, blobs, chunksize=16))
            for row, (info, digest, error) in zip(rows, inspected):
                n += 1
                label_name = HAGRID_LABELS[int(row["label"])]
                file_name = row["file_name"]
                uuid = Path(file_name).stem
                if error is not None:
                    result["bad_images"].append({"split": split, "file_name": file_name, "error": error})
                    continue
                hashes.add(digest)
                all_hashes[digest].append(f"{split}:{file_name}")
                class_counts[label_name] += 1
                dims[f"{info['width']}x{info['height']}"] += 1
                modes[info["mode"]] += 1
                blur_vals.append(info["blur_var"])
                if label_name in HAGRID_BIMANUAL:
                    n_bimanual_class += 1
                ann = annotations.get(uuid)
                if ann is None:
                    missing += 1
                    if len(result["missing_annotations"]) < 20:
                        result["missing_annotations"].append({"split": split, "uuid": uuid})
                    continue
                if label_name not in ann["labels"] and not (
                    label_name == "no_gesture" and "no_gesture" in ann["labels"]
                ):
                    result["label_mismatches"] += 1
                if ann["n_bboxes"] >= 2:
                    n_two_hands += 1
                if not ann["user_id"]:
                    n_missing_user += 1
                else:
                    users[ann["user_id"]] += 1
                if ann["has_landmarks"]:
                    n_with_landmarks += 1
        hashes_by_split[split] = hashes
        users_by_split[split] = set(users)
        blur_arr = np.array(blur_vals) if blur_vals else np.array([0.0])
        min_sides = []
        for dim, count in dims.items():
            w, h = (int(x) for x in dim.split("x"))
            min_sides.extend([min(w, h)] * count)
        result["splits"][split] = {
            "parquet_files": len(files),
            "rows": n,
            "readable": n - sum(1 for b in result["bad_images"] if b["split"] == split),
            "classes": dict(sorted(class_counts.items())),
            "n_unique_dims": len(dims),
            "top_dims": dict(dims.most_common(8)),
            "min_side": {
                "min": int(min(min_sides)) if min_sides else None,
                "median": float(np.median(min_sides)) if min_sides else None,
                "max": int(max(min_sides)) if min_sides else None,
            },
            "modes": dict(modes),
            "n_users": len(users),
            "missing_user": n_missing_user,
            "missing_annotations": missing,
            "images_with_two_bboxes": n_two_hands,
            "images_bimanual_class": n_bimanual_class,
            "images_with_landmarks": n_with_landmarks,
            "blur_var": {
                "min": float(blur_arr.min()),
                "median": float(np.median(blur_arr)),
                "max": float(blur_arr.max()),
            },
        }

    result["duplicates"] = duplicate_groups(all_hashes)
    result["cross_split_hash_overlap"] = {
        "train_val": len(hashes_by_split["train"] & hashes_by_split["val"]),
        "train_test": len(hashes_by_split["train"] & hashes_by_split["test"]),
        "val_test": len(hashes_by_split["val"] & hashes_by_split["test"]),
    }
    result["user_overlap"] = {
        "train_val": len(users_by_split["train"] & users_by_split["val"]),
        "train_test": len(users_by_split["train"] & users_by_split["test"]),
        "val_test": len(users_by_split["val"] & users_by_split["test"]),
    }
    result["n_images"] = sum(result["splits"][s]["rows"] for s in result["splits"])
    return result


def save_bar(counts: dict[str, int], title: str, path: Path, rotate: bool = True) -> None:
    labels = list(counts)
    values = [counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(labels, values, color="#2f5d8c")
    ax.set_title(title)
    ax.set_ylabel("Images")
    if rotate:
        ax.tick_params(axis="x", labelrotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figures(report: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    asl_counts = Counter()
    for split in report["asl_hg"]["splits"].values():
        asl_counts.update(split["classes"])
    save_bar(dict(sorted(asl_counts.items())), "ASL-HG — images par classe", FIGURES / "asl_hg_classes.png")

    hg_counts = Counter()
    for split in report["hagrid_v2_512px"]["splits"].values():
        hg_counts.update(split["classes"])
    save_bar(dict(sorted(hg_counts.items())), "HaGRIDv2 512 px — images par classe", FIGURES / "hagrid_classes.png")

    save_bar(
        report["leapGestRecog"]["gestures"],
        "LeapGestRecog — images par geste",
        FIGURES / "leap_gestures.png",
    )


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    print("Analyse LeapGestRecog...", flush=True)
    leap = analyze_leap()
    (REPORTS / "data_analysis_partial.json").write_text(
        json.dumps({"leapGestRecog": leap}, indent=2), encoding="utf-8"
    )
    print("Analyse ASL-HG...", flush=True)
    asl = analyze_asl()
    (REPORTS / "data_analysis_partial.json").write_text(
        json.dumps({"leapGestRecog": leap, "asl_hg": asl}, indent=2), encoding="utf-8"
    )
    print("Analyse HaGRIDv2 512 px...", flush=True)
    hagrid = analyze_hagrid()
    report = {
        "note": "Analyse en lecture seule. Les images brutes n'ont pas été modifiées.",
        "leapGestRecog": leap,
        "asl_hg": asl,
        "hagrid_v2_512px": hagrid,
        "totals": {
            "images": leap["n_readable"] + asl["n_images"] + hagrid["n_images"],
            "raw_labels": len(leap["gestures"]) + 36 + 34,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figures(report)
    print(json.dumps({
        "leap_files": leap["n_files"],
        "leap_bad": len(leap["bad_images"]),
        "leap_dup_groups": leap["duplicates"]["n_groups"],
        "leap_02_05_shared": leap["subject02_vs_05_palm_moved"]["n_shared_hashes"],
        "asl_images": asl["n_images"],
        "asl_bad": len(asl["bad_images"]),
        "asl_cross_split_hashes": asl["cross_split_hash_overlap"],
        "asl_participant_overlap": asl["participant_overlap"],
        "hagrid_images": hagrid["n_images"],
        "hagrid_bad": len(hagrid["bad_images"]),
        "hagrid_user_overlap": hagrid["user_overlap"],
        "hagrid_cross_split_hashes": hagrid["cross_split_hash_overlap"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
