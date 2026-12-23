"""Préparation des références du modèle principal. Ne copie ni ne modifie les images brutes."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
META = ROOT / "datasets" / "metadata"
PREPARED = ROOT / "datasets" / "prepared"
RAW_CATALOG = META / "class_catalog.json"

ASL_LABELS = [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
ASL_KEEP = {"0", *[chr(c) for c in range(ord("A"), ord("Z") + 1)]}
ASL_SPLIT = {
    "P1": "train",
    "P2": "train",
    "P3": "train",
    "P4": "train",
    "P5": "train",
    "P6": "train",
    "P7": "val",
    "P8": "val",
    "P9": "test",
    "P10": "test",
}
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
HAGRID_KEEP = [name for name in HAGRID_LABELS if name != "no_gesture"]
SPLIT_ORDER = ("train", "val", "test")
REF_FIELDS = [
    "sample_id",
    "dataset",
    "split",
    "class_id",
    "class_index",
    "source_label",
    "parquet_path",
    "row_index",
    "image_id",
    "sha256",
    "subject_id",
    "source_split",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_fingerprint() -> dict[str, dict[str, int | str]]:
    files = sorted((RAW / "asl_hg_hf").rglob("*.parquet")) + sorted(
        (RAW / "hagrid_v2_512px").rglob("*.parquet")
    )
    return {
        path.relative_to(ROOT).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in files
    }


def load_raw_catalog() -> dict[str, dict]:
    data = json.loads(RAW_CATALOG.read_text(encoding="utf-8"))
    index = {}
    for dataset in data["datasets"].values():
        for item in dataset["labels"]:
            index[item["id"]] = item
    return index


def build_class_catalog() -> dict:
    raw = load_raw_catalog()
    classes = []
    for name in HAGRID_KEEP:
        class_id = f"hagrid:{name}"
        src = raw[class_id]
        classes.append(
            {
                "index": len(classes),
                "id": class_id,
                "source": "hagrid_v2_512px",
                "name": name,
                "hands": src["hands"],
                "type": src["type"],
            }
        )
    for name in ["0", *[chr(c) for c in range(ord("A"), ord("Z") + 1)]]:
        class_id = f"asl_hg:{name}"
        src = raw[class_id]
        classes.append(
            {
                "index": len(classes),
                "id": class_id,
                "source": "asl_hg",
                "name": name,
                "hands": src["hands"],
                "type": src["type"],
            }
        )
    if len(classes) != 60:
        raise RuntimeError(f"Catalogue attendu: 60 classes, obtenu: {len(classes)}")
    return {
        "n_classes": 60,
        "label_policy": "prefixed",
        "excluded": {
            "hagrid_v2_512px": ["no_gesture"],
            "asl_hg": [str(i) for i in range(1, 10)],
            "leapGestRecog": "hors modele principal",
        },
        "classes": classes,
    }


def load_hagrid_users(split: str) -> dict[str, str | None]:
    folder = RAW / "hagrid_v2_512px" / "annotations" / split
    users = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for uuid, rec in data.items():
            users[uuid] = rec.get("user_id")
        del data
    return users


def iter_parquet_rows(path: Path, columns: list[str]):
    pf = pq.ParquetFile(path)
    row_index = 0
    for batch in pf.iter_batches(batch_size=256, columns=columns):
        data = {col: batch.column(col).to_pylist() for col in columns}
        for i in range(batch.num_rows):
            yield row_index, {col: data[col][i] for col in columns}
            row_index += 1


def collect_asl(class_index: dict[str, int]) -> tuple[list[dict], dict]:
    base = RAW / "asl_hg_hf" / "data"
    files = {
        "train": base / "train-00000-of-00001.parquet",
        "test": base / "test-00000-of-00001.parquet",
    }
    rows = []
    stats = {
        "read": 0,
        "kept_before_dedup": 0,
        "excluded_digits_1_9": 0,
        "unknown_participant": 0,
        "bad_images": 0,
    }
    for source_split, path in files.items():
        rel = path.relative_to(ROOT).as_posix()
        print(f"ASL {path.name}...", flush=True)
        for row_index, row in iter_parquet_rows(path, ["image", "label", "participant_id"]):
            stats["read"] += 1
            label = ASL_LABELS[int(row["label"])]
            pid = row["participant_id"]
            image = row["image"] or {}
            blob = image.get("bytes")
            image_id = image.get("path") or f"{source_split}_{row_index}"
            if blob is None:
                stats["bad_images"] += 1
                continue
            if label not in ASL_KEEP:
                stats["excluded_digits_1_9"] += 1
                continue
            split = ASL_SPLIT.get(pid)
            if split is None:
                stats["unknown_participant"] += 1
                continue
            class_id = f"asl_hg:{label}"
            rows.append(
                {
                    "sample_id": f"asl_hg:{image_id}",
                    "dataset": "asl_hg",
                    "split": split,
                    "class_id": class_id,
                    "class_index": class_index[class_id],
                    "source_label": label,
                    "parquet_path": rel,
                    "row_index": row_index,
                    "image_id": image_id,
                    "sha256": sha256_bytes(blob),
                    "subject_id": pid,
                    "source_split": source_split,
                }
            )
            stats["kept_before_dedup"] += 1
    return rows, stats


def collect_hagrid(class_index: dict[str, int]) -> tuple[list[dict], dict]:
    root = RAW / "hagrid_v2_512px"
    split_files = {
        "train": sorted((root / "train").glob("*.parquet")),
        "val": sorted((root / "val").glob("*.parquet")),
        "test": sorted((root / "test").glob("*.parquet")),
    }
    rows = []
    stats = {
        "read": 0,
        "kept_before_dedup": 0,
        "excluded_no_gesture": 0,
        "missing_annotations": 0,
        "bad_images": 0,
        "missing_user": 0,
    }
    for split, files in split_files.items():
        print(f"HaGRID annotations {split}...", flush=True)
        users = load_hagrid_users(split)
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            print(f"  {path.name}", flush=True)
            for row_index, row in iter_parquet_rows(path, ["image", "label", "file_name"]):
                stats["read"] += 1
                label = HAGRID_LABELS[int(row["label"])]
                file_name = row["file_name"]
                uuid = Path(str(file_name).replace("\\", "/")).stem
                image = row["image"] or {}
                blob = image.get("bytes")
                if blob is None:
                    stats["bad_images"] += 1
                    continue
                if label == "no_gesture":
                    stats["excluded_no_gesture"] += 1
                    continue
                if uuid not in users:
                    stats["missing_annotations"] += 1
                    continue
                user_id = users[uuid] or ""
                if not user_id:
                    stats["missing_user"] += 1
                class_id = f"hagrid:{label}"
                rows.append(
                    {
                        "sample_id": f"hagrid:{uuid}",
                        "dataset": "hagrid_v2_512px",
                        "split": split,
                        "class_id": class_id,
                        "class_index": class_index[class_id],
                        "source_label": label,
                        "parquet_path": rel,
                        "row_index": row_index,
                        "image_id": file_name,
                        "sha256": sha256_bytes(blob),
                        "subject_id": user_id,
                        "source_split": split,
                    }
                )
                stats["kept_before_dedup"] += 1
    return rows, stats


def deduplicate(rows: list[dict]) -> tuple[list[dict], dict]:
    by_split_hash: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_split_hash[(row["split"], row["sha256"])].append(row)

    kept_after_intra = []
    dropped_intra = []
    for split in SPLIT_ORDER:
        hashes = sorted({digest for s, digest in by_split_hash if s == split})
        for digest in hashes:
            group = by_split_hash[(split, digest)]
            kept_after_intra.append(group[0])
            for extra in group[1:]:
                dropped_intra.append(
                    {
                        "reason": "duplicate_within_split",
                        "split": split,
                        "kept": group[0]["sample_id"],
                        "dropped": extra["sample_id"],
                        "sha256": digest,
                    }
                )

    hash_splits: dict[str, set[str]] = defaultdict(set)
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in kept_after_intra:
        hash_splits[row["sha256"]].add(row["split"])
        by_hash[row["sha256"]].append(row)

    kept = []
    dropped_cross = []
    for row in kept_after_intra:
        splits = hash_splits[row["sha256"]]
        if len(splits) == 1:
            kept.append(row)
            continue
        winner = next(split for split in SPLIT_ORDER if split in splits)
        if row["split"] == winner:
            kept.append(row)
        else:
            kept_id = next(item["sample_id"] for item in by_hash[row["sha256"]] if item["split"] == winner)
            dropped_cross.append(
                {
                    "reason": "duplicate_across_splits",
                    "kept_split": winner,
                    "dropped_split": row["split"],
                    "kept": kept_id,
                    "dropped": row["sample_id"],
                    "sha256": row["sha256"],
                }
            )

    kept.sort(key=lambda item: (SPLIT_ORDER.index(item["split"]), item["class_index"], item["sample_id"]))
    return kept, {
        "dropped_within_split": dropped_intra,
        "dropped_across_splits": dropped_cross,
        "n_dropped_within_split": len(dropped_intra),
        "n_dropped_across_splits": len(dropped_cross),
    }


def counts_by_split_class(rows: list[dict], class_ids: list[str]) -> dict:
    table = {split: {class_id: 0 for class_id in class_ids} for split in SPLIT_ORDER}
    for row in rows:
        table[row["split"]][row["class_id"]] += 1
    return table


def verify(rows: list[dict], class_ids: list[str]) -> dict:
    hashes = {split: set() for split in SPLIT_ORDER}
    subjects = {split: {"asl_hg": set(), "hagrid_v2_512px": set()} for split in SPLIT_ORDER}
    sample_ids = []
    class_set = set()
    datasets = set()
    for row in rows:
        hashes[row["split"]].add(row["sha256"])
        if row["subject_id"]:
            subjects[row["split"]][row["dataset"]].add(row["subject_id"])
        sample_ids.append(row["sample_id"])
        class_set.add(row["class_id"])
        datasets.add(row["dataset"])

    hash_overlap = {
        "train_val": sorted(hashes["train"] & hashes["val"]),
        "train_test": sorted(hashes["train"] & hashes["test"]),
        "val_test": sorted(hashes["val"] & hashes["test"]),
    }
    subject_overlap = {}
    for dataset in ("asl_hg", "hagrid_v2_512px"):
        subject_overlap[dataset] = {
            "train_val": sorted(subjects["train"][dataset] & subjects["val"][dataset]),
            "train_test": sorted(subjects["train"][dataset] & subjects["test"][dataset]),
            "val_test": sorted(subjects["val"][dataset] & subjects["test"][dataset]),
        }

    missing_classes = {
        split: [class_id for class_id in class_ids if not any(
            row["split"] == split and row["class_id"] == class_id for row in rows
        )]
        for split in SPLIT_ORDER
    }
    duplicate_sample_ids = [sid for sid, n in Counter(sample_ids).items() if n > 1]
    remaining_hash_dups = []
    by_split_hash = Counter((row["split"], row["sha256"]) for row in rows)
    remaining_hash_dups = [
        {"split": split, "sha256": digest, "n": n}
        for (split, digest), n in by_split_hash.items()
        if n > 1
    ]

    ok = (
        class_set == set(class_ids)
        and datasets == {"asl_hg", "hagrid_v2_512px"}
        and not any(hash_overlap.values())
        and not any(subject_overlap[ds][pair] for ds in subject_overlap for pair in subject_overlap[ds])
        and not any(missing_classes.values())
        and not duplicate_sample_ids
        and not remaining_hash_dups
        and all(row["class_id"].startswith(("hagrid:", "asl_hg:")) for row in rows)
        and all(row["split"] in SPLIT_ORDER for row in rows)
    )
    return {
        "ok": ok,
        "n_rows": len(rows),
        "n_classes_present": len(class_set),
        "datasets": sorted(datasets),
        "hash_overlap_counts": {key: len(val) for key, val in hash_overlap.items()},
        "hash_overlap_examples": {key: val[:5] for key, val in hash_overlap.items()},
        "subject_overlap": subject_overlap,
        "missing_classes": missing_classes,
        "duplicate_sample_ids": duplicate_sample_ids[:20],
        "remaining_hash_duplicates": remaining_hash_dups[:20],
        "split_totals": {split: sum(1 for row in rows if row["split"] == split) for split in SPLIT_ORDER},
        "dataset_split_totals": {
            dataset: {split: sum(1 for row in rows if row["dataset"] == dataset and row["split"] == split) for split in SPLIT_ORDER}
            for dataset in ("asl_hg", "hagrid_v2_512px")
        },
        "counts": counts_by_split_class(rows, class_ids),
    }


def write_references(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REF_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_references(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["class_index"] = int(row["class_index"])
        row["row_index"] = int(row["row_index"])
    return rows


def verify_reference_loading(rows: list[dict], n_check: int = 12) -> dict:
    if not rows:
        return {"ok": False, "checked": 0, "errors": ["aucune reference"]}
    step = max(1, len(rows) // n_check)
    sample = rows[::step][:n_check]
    errors = []
    cache: dict[str, pq.ParquetFile] = {}
    for row in sample:
        path = ROOT / row["parquet_path"]
        if row["parquet_path"] not in cache:
            cache[row["parquet_path"]] = pq.ParquetFile(path)
        found = None
        current = 0
        for batch in cache[row["parquet_path"]].iter_batches(batch_size=256, columns=["image"]):
            if current + batch.num_rows > row["row_index"]:
                found = batch.column("image").to_pylist()[row["row_index"] - current]
                break
            current += batch.num_rows
        if not found or not found.get("bytes"):
            errors.append({"sample_id": row["sample_id"], "error": "image introuvable"})
            continue
        digest = sha256_bytes(found["bytes"])
        if digest != row["sha256"]:
            errors.append({"sample_id": row["sample_id"], "error": "hash different"})
    return {"ok": not errors, "checked": len(sample), "errors": errors}


def main() -> None:
    print("Empreinte des parquet bruts...", flush=True)
    before = raw_fingerprint()
    catalog = build_class_catalog()
    class_index = {item["id"]: item["index"] for item in catalog["classes"]}
    class_ids = [item["id"] for item in catalog["classes"]]

    asl_rows, asl_stats = collect_asl(class_index)
    hagrid_rows, hagrid_stats = collect_hagrid(class_index)
    kept, dropped = deduplicate(asl_rows + hagrid_rows)

    PREPARED.mkdir(parents=True, exist_ok=True)
    classes_path = PREPARED / "classes.json"
    refs_path = PREPARED / "references.csv"
    manifest_path = PREPARED / "manifest.json"
    classes_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    write_references(kept, refs_path)

    print("Relecture des references preparees...", flush=True)
    reloaded = read_references(refs_path)
    verification = verify(reloaded, class_ids)
    loading = verify_reference_loading(reloaded)
    after = raw_fingerprint()
    raw_intact = before == after

    manifest = {
        "note": "References seulement. Les images restent dans les parquet bruts.",
        "n_classes": 60,
        "splits": {
            "hagrid_v2_512px": "officiels train/val/test",
            "asl_hg": {"train": ["P1", "P2", "P3", "P4", "P5", "P6"], "val": ["P7", "P8"], "test": ["P9", "P10"]},
        },
        "asl_collect": asl_stats,
        "hagrid_collect": hagrid_stats,
        "dedup": {
            "n_dropped_within_split": dropped["n_dropped_within_split"],
            "n_dropped_across_splits": dropped["n_dropped_across_splits"],
            "dropped_across_splits": dropped["dropped_across_splits"],
            "dropped_within_split_examples": dropped["dropped_within_split"][:20],
        },
        "verification": verification,
        "reference_loading": loading,
        "raw_parquet_intact": raw_intact,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "n_references": verification["n_rows"],
        "split_totals": verification["split_totals"],
        "dataset_split_totals": verification["dataset_split_totals"],
        "dropped_within_split": dropped["n_dropped_within_split"],
        "dropped_across_splits": dropped["n_dropped_across_splits"],
        "hash_overlap_counts": verification["hash_overlap_counts"],
        "subject_overlap_empty": all(
            not verification["subject_overlap"][ds][pair]
            for ds in verification["subject_overlap"]
            for pair in verification["subject_overlap"][ds]
        ),
        "missing_classes": verification["missing_classes"],
        "verification_ok": verification["ok"],
        "reference_loading_ok": loading["ok"],
        "raw_parquet_intact": raw_intact,
        "asl_collect": asl_stats,
        "hagrid_collect": hagrid_stats,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not (verification["ok"] and loading["ok"] and raw_intact):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
