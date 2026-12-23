"""Experiences A/B et systeme combine, train et validation uniquement.

N'ouvre pas le test, n'impute aucune valeur manquante, ne modifie pas
le SVM de reference ni les datasets. Sauvegarde seulement les modeles
experimentaux A et B.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))

from geometric_features import (  # noqa: E402
    CLASSICAL_FEATURE_NAMES,
    H0_MODEL_FEATURE_NAMES,
    H0_X_NAMES,
    PAIR_FEATURE_NAMES,
    hand_feature_names,
    is_missing,
    represent_hands_conditional,
)

FEATURES_PATH = ROOT / "datasets" / "features" / "geometric_features.parquet"
HAGRID_LANDMARKS = ROOT / "datasets" / "landmarks" / "hagrid_mediapipe.parquet"
ASL_LANDMARKS = ROOT / "datasets" / "landmarks" / "asl_mediapipe.parquet"
CLASSES_PATH = ROOT / "datasets" / "prepared" / "classes.json"
OUTPUT_DIR = ROOT / "models" / "experimental"
SEED = 22
NO_PRED = -1
ALLOWED_SPLITS = ("train", "val")
H1_MODEL_FEATURE_NAMES = [name for name in hand_feature_names(1) if name != "h1_lm9_x"]
BIMANUAL_FEATURE_NAMES = (
    H0_MODEL_FEATURE_NAMES
    + H1_MODEL_FEATURE_NAMES
    + ["h0_handedness_code", "h1_handedness_code"]
    + list(PAIR_FEATURE_NAMES)
    + ["n_hands"]
)
FOCUS = ("asl_hg:0", "hagrid:point", "hagrid:thumb_index2", "hagrid:holy", "hagrid:timeout", "hagrid:xsign")


def load_class_table() -> list[dict]:
    return json.loads(CLASSES_PATH.read_text(encoding="utf-8"))["classes"]


def assert_no_test(frame: pd.DataFrame) -> None:
    splits = set(frame["split"].unique())
    if splits - set(ALLOWED_SPLITS):
        raise RuntimeError(f"split interdit detecte: {sorted(splits)}")
    if "test" in splits:
        raise RuntimeError("le test ne doit pas etre charge")


def read_split_table(path: Path, columns: list[str]) -> pd.DataFrame:
    table = pq.read_table(path, columns=columns, filters=[("split", "in", list(ALLOWED_SPLITS))])
    frame = table.to_pandas()
    assert_no_test(frame)
    return frame


def fit_svm(x_train: np.ndarray, y_train: np.ndarray) -> tuple[StandardScaler, LinearSVC]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    model = LinearSVC(
        C=1.0,
        class_weight="balanced",
        dual=False,
        max_iter=12000,
        random_state=SEED,
    )
    model.fit(x_scaled, y_train)
    return scaler, model


def predict_svm(scaler: StandardScaler, model: LinearSVC, x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.array([], dtype=np.int32)
    if not np.isfinite(x).all():
        raise RuntimeError("valeurs non finies dans une matrice d'evaluation")
    return model.predict(scaler.transform(x)).astype(np.int32)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> dict:
    if len(y_true) == 0:
        return {"n": 0, "accuracy": None, "f1_macro": None}
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def per_class(y_true: np.ndarray, y_pred: np.ndarray, class_table: list[dict]) -> list[dict]:
    labels = [item["index"] for item in class_table]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    rows = []
    for item, p, r, f, s in zip(class_table, precision, recall, f1, support):
        rows.append(
            {
                "class_id": item["id"],
                "support": int(s),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
        )
    return rows


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, class_table: list[dict], k: int = 12) -> list[dict]:
    id_by_index = {item["index"]: item["id"] for item in class_table}
    counts = Counter()
    for truth, pred in zip(y_true, y_pred):
        if int(truth) != int(pred):
            counts[(int(truth), int(pred))] += 1
    rows = []
    for (truth, pred), n in counts.most_common(k):
        rows.append(
            {
                "true": id_by_index.get(truth, str(truth)),
                "pred": "no_prediction" if pred == NO_PRED else id_by_index.get(pred, str(pred)),
                "n": int(n),
            }
        )
    return rows


def source_metrics(frame: pd.DataFrame, y_pred: np.ndarray, class_table: list[dict], source: str) -> dict:
    mask = frame["source"].eq(source).to_numpy()
    labels = [item["index"] for item in class_table if item["source"] == source]
    return metrics(frame.loc[mask, "class_index"].to_numpy(), y_pred[mask], labels)


def load_reference_frame() -> pd.DataFrame:
    columns = [
        "sample_id",
        "source",
        "class_id",
        "class_name",
        "class_index",
        "split",
        "n_hands",
        "usable_for_landmarks",
        *H0_MODEL_FEATURE_NAMES,
        "h0_lm9_x",
    ]
    frame = read_split_table(FEATURES_PATH, columns)
    handedness = {}
    for path in (HAGRID_LANDMARKS, ASL_LANDMARKS):
        rows = pq.read_table(
            path, columns=["sample_id", "split", "hands"], filters=[("split", "in", list(ALLOWED_SPLITS))]
        ).to_pylist()
        for rec in rows:
            hands = rec["hands"] or []
            handedness[rec["sample_id"]] = None if not hands else hands[0].get("handedness")
    frame["h0_handedness"] = frame["sample_id"].map(handedness)
    left = frame["h0_handedness"].eq("Left") & frame["n_hands"].ge(1)
    for name in H0_X_NAMES:
        frame.loc[left, name] = -frame.loc[left, name]
    frame.loc[left, "h0_orient"] = -frame.loc[left, "h0_orient"]
    frame["h0_handedness_code"] = frame["h0_handedness"].map({"Right": 0, "Left": 1})
    return frame


def build_conditional_frame() -> pd.DataFrame:
    records = []
    class_index = {item["id"]: item["index"] for item in load_class_table()}
    for path, source in ((HAGRID_LANDMARKS, "hagrid_v2_512px"), (ASL_LANDMARKS, "asl_hg")):
        rows = pq.read_table(
            path,
            columns=["sample_id", "class_id", "split", "n_hands", "hands"],
            filters=[("split", "in", list(ALLOWED_SPLITS))],
        ).to_pylist()
        for rec in rows:
            if rec["split"] not in ALLOWED_SPLITS:
                raise RuntimeError("le test ne doit pas etre charge")
            rep = represent_hands_conditional(rec["hands"])
            feats = rep["features"]
            row = {
                "sample_id": rec["sample_id"],
                "source": source,
                "class_id": rec["class_id"],
                "class_index": class_index[rec["class_id"]],
                "split": rec["split"],
                "n_hands": int(rec["n_hands"]),
                "status": rep["representation_status"],
            }
            for name in H0_MODEL_FEATURE_NAMES + H1_MODEL_FEATURE_NAMES + list(PAIR_FEATURE_NAMES):
                row[name] = feats.get(name, np.nan)
            row["h0_handedness_code"] = feats.get("h0_handedness_code", np.nan)
            row["h1_handedness_code"] = feats.get("h1_handedness_code", np.nan)
            records.append(row)
    frame = pd.DataFrame.from_records(records)
    assert_no_test(frame)
    return frame


def matrix_a(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = frame[CLASSICAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = frame["class_index"].to_numpy(dtype=np.int32)
    if not np.isfinite(x).all():
        raise RuntimeError("valeurs non finies dans les 97 variables de A")
    return x, y


def matrix_b(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = frame[BIMANUAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = frame["class_index"].to_numpy(dtype=np.int32)
    if not np.isfinite(x).all():
        raise RuntimeError("valeurs non finies dans les 198 variables de B")
    return x, y


def complete_mask(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    values = frame[names]
    return values.notna().all(axis=1) & np.isfinite(values.to_numpy(dtype=np.float64)).all(axis=1)


def evaluate_block(frame: pd.DataFrame, y_pred: np.ndarray, class_table: list[dict]) -> dict:
    y_true = frame["class_index"].to_numpy()
    labels = [item["index"] for item in class_table]
    out = {
        "global": metrics(y_true, y_pred, labels),
        "hagrid": source_metrics(frame, y_pred, class_table, "hagrid_v2_512px"),
        "asl_hg": source_metrics(frame, y_pred, class_table, "asl_hg"),
        "per_class": per_class(y_true, y_pred, class_table),
        "top_confusions": top_confusions(y_true, y_pred, class_table),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return out


def main() -> None:
    if len(CLASSICAL_FEATURE_NAMES) != 97:
        raise RuntimeError("97 variables classiques attendues")
    if len(BIMANUAL_FEATURE_NAMES) != 198:
        raise RuntimeError(f"198 variables bimanuelles attendues, obtenu {len(BIMANUAL_FEATURE_NAMES)}")

    t0 = time.time()
    class_table = load_class_table()
    labels = [item["index"] for item in class_table]
    print(json.dumps({"step": "load_reference_train_val"}, ensure_ascii=False), flush=True)
    reference = load_reference_frame()
    print(json.dumps({"step": "build_conditional_train_val"}, ensure_ascii=False), flush=True)
    conditional = build_conditional_frame()
    if set(reference["sample_id"]) != set(conditional["sample_id"]):
        raise RuntimeError("sample_id train/val differents entre reference et representation conditionnelle")

    ref_train = reference[reference["split"].eq("train") & reference["usable_for_landmarks"] & reference["n_hands"].ge(1)].copy()
    ref_val = reference[reference["split"].eq("val")].copy()

    a_train = conditional[conditional["split"].eq("train") & conditional["status"].isin(["one_hand", "one_hand_selected"])].copy()
    b_train = conditional[conditional["split"].eq("train") & conditional["status"].eq("bimanual")].copy()
    if not complete_mask(a_train, CLASSICAL_FEATURE_NAMES).all():
        raise RuntimeError("A train contient des valeurs manquantes")
    if not complete_mask(b_train, BIMANUAL_FEATURE_NAMES).all():
        raise RuntimeError("B train contient des valeurs manquantes")

    b_counts = b_train["class_id"].value_counts().to_dict()
    rare_b = []
    for item in class_table:
        n = int(b_counts.get(item["id"], 0))
        if n < 20:
            rare_b.append({"class_id": item["id"], "n_train_bimanual": n})
    print(
        json.dumps(
            {
                "n_features_a": 97,
                "n_features_b": 198,
                "train_reference": int(len(ref_train)),
                "train_a": int(len(a_train)),
                "train_a_by_status": dict(Counter(a_train["status"])),
                "train_b": int(len(b_train)),
                "train_b_by_class": {item["id"]: int(b_counts.get(item["id"], 0)) for item in class_table},
                "train_b_lt_20": rare_b,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    print(json.dumps({"step": "fit_reference_svm"}, ensure_ascii=False), flush=True)
    x_ref, y_ref = matrix_a(ref_train)
    ref_scaler, ref_model = fit_svm(x_ref, y_ref)

    print(json.dumps({"step": "fit_svm_a"}, ensure_ascii=False), flush=True)
    x_a, y_a = matrix_a(a_train)
    a_scaler, a_model = fit_svm(x_a, y_a)

    print(json.dumps({"step": "fit_svm_b"}, ensure_ascii=False), flush=True)
    x_b, y_b = matrix_b(b_train)
    b_scaler, b_model = fit_svm(x_b, y_b)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": a_scaler, "model": a_model, "features": CLASSICAL_FEATURE_NAMES, "seed": SEED, "C": 1.0},
        OUTPUT_DIR / "svm_unimanual_a.joblib",
    )
    joblib.dump(
        {"scaler": b_scaler, "model": b_model, "features": BIMANUAL_FEATURE_NAMES, "seed": SEED, "C": 1.0},
        OUTPUT_DIR / "svm_bimanual_b.joblib",
    )

    results = {
        "protocol": {
            "seed": SEED,
            "C": 1.0,
            "splits": list(ALLOWED_SPLITS),
            "test_used": False,
            "reference_code_modified": False,
            "thresholds_modified": False,
        },
        "train_counts": {
            "reference": int(len(ref_train)),
            "a": int(len(a_train)),
            "a_by_status": dict(Counter(a_train["status"])),
            "b": int(len(b_train)),
            "b_by_class": {item["id"]: int(b_counts.get(item["id"], 0)) for item in class_table},
            "b_lt_20": rare_b,
        },
    }

    for split in ALLOWED_SPLITS:
        ref_split = reference[reference["split"].eq(split)].copy()
        cond_split = conditional[conditional["split"].eq(split)].copy()
        ref_split = ref_split.merge(cond_split[["sample_id", "status"]], on="sample_id", how="left")
        if ref_split["status"].isna().any():
            raise RuntimeError("statut manquant apres fusion")

        # Reference predictions on usable images only; no_hand stays failed.
        ref_pred = np.full(len(ref_split), NO_PRED, dtype=np.int32)
        usable = ref_split["usable_for_landmarks"] & ref_split["n_hands"].ge(1)
        if usable.any():
            ref_pred[usable.to_numpy()] = predict_svm(
                ref_scaler, ref_model, ref_split.loc[usable, CLASSICAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
            )

        # Combined system
        comb_pred = np.full(len(cond_split), NO_PRED, dtype=np.int32)
        route_a = cond_split["status"].isin(["one_hand", "one_hand_selected"])
        route_b = cond_split["status"].isin(["bimanual", "ambiguous"])
        if route_a.any():
            if not complete_mask(cond_split.loc[route_a], CLASSICAL_FEATURE_NAMES).all():
                raise RuntimeError(f"A {split} contient des valeurs manquantes")
            comb_pred[route_a.to_numpy()] = predict_svm(
                a_scaler, a_model, cond_split.loc[route_a, CLASSICAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
            )
        if route_b.any():
            if not complete_mask(cond_split.loc[route_b], BIMANUAL_FEATURE_NAMES).all():
                raise RuntimeError(f"B {split} contient des valeurs manquantes")
            comb_pred[route_b.to_numpy()] = predict_svm(
                b_scaler, b_model, cond_split.loc[route_b, BIMANUAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
            )

        # Align reference and conditional order
        cond_split = cond_split.merge(
            ref_split[["sample_id"]].assign(ref_pred=ref_pred),
            on="sample_id",
            how="left",
        )
        # After merge, restore original cond order
        cond_split = conditional[conditional["split"].eq(split)].merge(
            cond_split[["sample_id", "ref_pred"]], on="sample_id", how="left"
        )
        ref_pred_aligned = cond_split["ref_pred"].to_numpy(dtype=np.int32)

        split_result = {"n_all": int(len(cond_split)), "status_counts": dict(Counter(cond_split["status"]))}

        # A on its own routed rows
        a_mask = cond_split["status"].isin(["one_hand", "one_hand_selected"])
        a_frame = cond_split.loc[a_mask]
        a_pred = comb_pred[a_mask.to_numpy()]
        split_result["A"] = evaluate_block(a_frame, a_pred, class_table)
        split_result["A_by_status"] = {
            status: metrics(
                a_frame.loc[a_frame["status"].eq(status), "class_index"].to_numpy(),
                a_pred[a_frame["status"].eq(status).to_numpy()],
                labels,
            )
            for status in ("one_hand", "one_hand_selected")
        }

        # Reference vs A on one_hand_selected
        sel = cond_split["status"].eq("one_hand_selected")
        sel_frame = cond_split.loc[sel]
        split_result["one_hand_selected_reference"] = metrics(
            sel_frame["class_index"].to_numpy(),
            ref_pred_aligned[sel.to_numpy()],
            labels,
        )
        split_result["one_hand_selected_A"] = metrics(
            sel_frame["class_index"].to_numpy(),
            comb_pred[sel.to_numpy()],
            labels,
        )
        split_result["one_hand_selected_reference_per_class"] = per_class(
            sel_frame["class_index"].to_numpy(), ref_pred_aligned[sel.to_numpy()], class_table
        )
        split_result["one_hand_selected_A_per_class"] = per_class(
            sel_frame["class_index"].to_numpy(), comb_pred[sel.to_numpy()], class_table
        )

        # B on bimanual only, and on ambiguous separately
        for status in ("bimanual", "ambiguous"):
            mask = cond_split["status"].eq(status)
            frame = cond_split.loc[mask]
            pred = comb_pred[mask.to_numpy()]
            split_result[f"B_{status}"] = evaluate_block(frame, pred, class_table) if len(frame) else {"global": {"n": 0}}

        # Combined usable and end-to-end
        predicted = comb_pred != NO_PRED
        split_result["combined_predicted"] = evaluate_block(cond_split.loc[predicted], comb_pred[predicted], class_table)
        y_true_all = cond_split["class_index"].to_numpy()
        split_result["combined_end_to_end"] = {
            "n": int(len(cond_split)),
            "n_predicted": int(predicted.sum()),
            "n_failed": int((~predicted).sum()),
            "accuracy": float(((comb_pred == y_true_all) & predicted).sum() / len(cond_split)),
            "f1_macro": float(f1_score(y_true_all, comb_pred, labels=labels, average="macro", zero_division=0)),
            "hagrid_accuracy": float(
                ((comb_pred == y_true_all) & predicted & cond_split["source"].eq("hagrid_v2_512px").to_numpy()).sum()
                / max(int(cond_split["source"].eq("hagrid_v2_512px").sum()), 1)
            ),
            "asl_accuracy": float(
                ((comb_pred == y_true_all) & predicted & cond_split["source"].eq("asl_hg").to_numpy()).sum()
                / max(int(cond_split["source"].eq("asl_hg").sum()), 1)
            ),
        }
        split_result["combined_by_status"] = {}
        for status, n in Counter(cond_split["status"]).items():
            mask = cond_split["status"].eq(status).to_numpy()
            yt = y_true_all[mask]
            yp = comb_pred[mask]
            ok = yp != NO_PRED
            split_result["combined_by_status"][status] = {
                "n": int(n),
                "n_predicted": int(ok.sum()),
                "accuracy_all": float(((yp == yt) & ok).sum() / n) if n else None,
                "metrics_predicted": metrics(yt[ok], yp[ok], labels) if ok.any() else {"n": 0},
            }

        # Reference end-to-end and usable
        ref_usable = ref_pred_aligned != NO_PRED
        split_result["reference_usable"] = metrics(y_true_all[ref_usable], ref_pred_aligned[ref_usable], labels)
        split_result["reference_end_to_end"] = {
            "n": int(len(cond_split)),
            "n_predicted": int(ref_usable.sum()),
            "accuracy": float(((ref_pred_aligned == y_true_all) & ref_usable).sum() / len(cond_split)),
            "f1_macro": float(f1_score(y_true_all, ref_pred_aligned, labels=labels, average="macro", zero_division=0)),
        }
        split_result["reference_by_status"] = {}
        for status in sorted(cond_split["status"].unique()):
            mask = cond_split["status"].eq(status).to_numpy()
            yt = y_true_all[mask]
            yp = ref_pred_aligned[mask]
            ok = yp != NO_PRED
            split_result["reference_by_status"][status] = {
                "n": int(mask.sum()),
                "metrics_predicted": metrics(yt[ok], yp[ok], labels) if ok.any() else {"n": 0},
                "accuracy_all": float(((yp == yt) & ok).sum() / mask.sum()) if mask.any() else None,
            }

        split_result["focus"] = {}
        for class_id in FOCUS:
            mask = cond_split["class_id"].eq(class_id).to_numpy()
            yt = y_true_all[mask]
            split_result["focus"][class_id] = {
                "n": int(mask.sum()),
                "status": dict(Counter(cond_split.loc[mask, "status"])),
                "combined_end_to_end_accuracy": float(((comb_pred[mask] == yt) & (comb_pred[mask] != NO_PRED)).sum() / max(int(mask.sum()), 1)),
                "reference_end_to_end_accuracy": float(((ref_pred_aligned[mask] == yt) & (ref_pred_aligned[mask] != NO_PRED)).sum() / max(int(mask.sum()), 1)),
                "combined_predicted": metrics(yt[comb_pred[mask] != NO_PRED], comb_pred[mask][comb_pred[mask] != NO_PRED], labels)
                if (comb_pred[mask] != NO_PRED).any()
                else {"n": 0},
                "by_status": {},
            }
            for status in sorted(cond_split.loc[mask, "status"].unique()):
                sm = mask & cond_split["status"].eq(status).to_numpy()
                yp = comb_pred[sm]
                yt_s = y_true_all[sm]
                ok = yp != NO_PRED
                split_result["focus"][class_id]["by_status"][status] = {
                    "n": int(sm.sum()),
                    "accuracy_all": float(((yp == yt_s) & ok).sum() / sm.sum()) if sm.any() else None,
                    "metrics_predicted": metrics(yt_s[ok], yp[ok], labels) if ok.any() else {"n": 0},
                }

        split_result["combined_confusion_end_to_end"] = confusion_matrix(
            y_true_all, comb_pred, labels=labels + [NO_PRED]
        ).tolist()
        split_result["combined_top_confusions_end_to_end"] = top_confusions(y_true_all, comb_pred, class_table)
        results[split] = split_result
        print(json.dumps({"split": split, "A": split_result["A"]["global"], "B_bimanual": split_result["B_bimanual"]["global"], "combined_e2e": split_result["combined_end_to_end"], "selected_ref": split_result["one_hand_selected_reference"], "selected_A": split_result["one_hand_selected_A"]}, ensure_ascii=False), flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUTPUT_DIR / "conditional_svm_train_val_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out_path.relative_to(ROOT).as_posix()), "elapsed_sec": results["elapsed_sec"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
