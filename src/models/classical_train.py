"""Premier entrainement Random Forest et SVM lineaire.

Lit les caracteristiques geometriques, applique la correction de lateralite
uniquement a la lecture, selectionne sur la validation, puis evalue le test
une seule fois. N'ecrit aucun dataset.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))

from geometric_features import (  # noqa: E402
    CLASSICAL_FEATURE_NAMES,
    H0_MODEL_FEATURE_NAMES,
    H0_X_NAMES,
    load_h0_handedness,
)

FEATURES_PATH = ROOT / "datasets" / "features" / "geometric_features.parquet"
CLASSES_PATH = ROOT / "datasets" / "prepared" / "classes.json"
SEED = 22
NO_DETECTION = -1


def load_class_table() -> list[dict]:
    data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return data["classes"]


def load_frame() -> pd.DataFrame:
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
    frame = pq.read_table(FEATURES_PATH, columns=columns).to_pandas()
    handedness = load_h0_handedness()
    frame["h0_handedness"] = frame["sample_id"].map(handedness)
    left = frame["h0_handedness"].eq("Left") & frame["n_hands"].ge(1)
    for name in H0_X_NAMES:
        frame.loc[left, name] = -frame.loc[left, name]
    frame.loc[left, "h0_orient"] = -frame.loc[left, "h0_orient"]
    frame["h0_handedness_code"] = frame["h0_handedness"].map({"Right": 0, "Left": 1})
    return frame


def usable_mask(frame: pd.DataFrame) -> pd.Series:
    return frame["usable_for_landmarks"] & frame["n_hands"].ge(1)


def matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = frame[CLASSICAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = frame["class_index"].to_numpy(dtype=np.int32)
    if not np.isfinite(x).all():
        raise RuntimeError("valeurs non finies dans les 97 variables")
    return x, y


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_table: list[dict]) -> list[dict]:
    labels = [item["index"] for item in class_table]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    rows = []
    for item, p, r, f, s in zip(class_table, precision, recall, f1, support):
        rows.append(
            {
                "class_id": item["id"],
                "class_name": item["name"],
                "support": int(s),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
        )
    return rows


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, class_table: list[dict], k: int = 15) -> list[dict]:
    labels = [item["index"] for item in class_table]
    id_by_index = {item["index"]: item["id"] for item in class_table}
    matrix_ = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = []
    for i, true_idx in enumerate(labels):
        for j, pred_idx in enumerate(labels):
            if i == j:
                continue
            count = int(matrix_[i, j])
            if count:
                pairs.append(
                    {
                        "true": id_by_index[true_idx],
                        "pred": id_by_index[pred_idx],
                        "n": count,
                    }
                )
    pairs.sort(key=lambda row: row["n"], reverse=True)
    return pairs[:k]


def subset_metrics(frame: pd.DataFrame, y_pred: np.ndarray, mask: pd.Series) -> dict:
    selected = mask.to_numpy()
    if selected.sum() == 0:
        return {"n": 0}
    return classification_metrics(frame.loc[mask, "class_index"].to_numpy(), y_pred[selected])


def end_to_end_metrics(frame: pd.DataFrame, usable_pred: np.ndarray) -> dict:
    y_true = frame["class_index"].to_numpy()
    y_pred = np.full(len(frame), NO_DETECTION, dtype=np.int32)
    usable = usable_mask(frame).to_numpy()
    y_pred[usable] = usable_pred
    detected = int(usable.sum())
    correct = int(((y_pred == y_true) & usable).sum())
    return {
        "n": int(len(frame)),
        "n_detected": detected,
        "n_no_detection": int((~usable).sum()),
        "detection_rate": float(detected / len(frame)) if len(frame) else 0.0,
        "accuracy": float(correct / len(frame)) if len(frame) else 0.0,
        "n_correct": correct,
        "classifier_on_detected": classification_metrics(y_true[usable], usable_pred) if detected else {"n": 0},
    }


def evaluate_split(frame: pd.DataFrame, y_pred: np.ndarray, class_table: list[dict]) -> dict:
    y_true = frame["class_index"].to_numpy()
    asl0 = frame["class_id"].eq("asl_hg:0")
    return {
        "global": classification_metrics(y_true, y_pred),
        "hagrid": subset_metrics(frame, y_pred, frame["source"].eq("hagrid_v2_512px")),
        "asl_hg": subset_metrics(frame, y_pred, frame["source"].eq("asl_hg")),
        "one_hand": subset_metrics(frame, y_pred, frame["n_hands"].eq(1)),
        "two_hands": subset_metrics(frame, y_pred, frame["n_hands"].eq(2)),
        "asl_hg_0": subset_metrics(frame, y_pred, asl0),
        "per_class": per_class_metrics(y_true, y_pred, class_table),
        "top_confusions": top_confusions(y_true, y_pred, class_table),
    }


def asl0_prediction_counts(frame: pd.DataFrame, y_pred: np.ndarray, class_table: list[dict]) -> dict:
    id_by_index = {item["index"]: item["id"] for item in class_table}
    mask = frame["class_id"].eq("asl_hg:0").to_numpy()
    counts = Counter(id_by_index[int(idx)] for idx in y_pred[mask])
    return dict(counts.most_common())


def fit_rf(params: dict, x_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def fit_svm(c_value: float, x_train: np.ndarray, y_train: np.ndarray) -> tuple[StandardScaler, LinearSVC]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    model = LinearSVC(
        C=c_value,
        class_weight="balanced",
        dual=False,
        max_iter=12000,
        random_state=SEED,
    )
    model.fit(x_scaled, y_train)
    return scaler, model


def main() -> None:
    if len(CLASSICAL_FEATURE_NAMES) != 97:
        raise RuntimeError(f"97 variables attendues, obtenu {len(CLASSICAL_FEATURE_NAMES)}")
    class_table = load_class_table()
    frame = load_frame()
    usable = frame[usable_mask(frame)].copy()
    train = usable[usable["split"].eq("train")].copy()
    val = usable[usable["split"].eq("val")].copy()
    test = usable[usable["split"].eq("test")].copy()
    print(
        json.dumps(
            {
                "n_features": len(CLASSICAL_FEATURE_NAMES),
                "features": CLASSICAL_FEATURE_NAMES,
                "usable": {
                    "train": int(len(train)),
                    "val": int(len(val)),
                    "test": int(len(test)),
                },
                "all_images": dict(Counter(frame["split"])),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    x_train, y_train = matrix(train)
    x_val, y_val = matrix(val)

    rf_grid = [
        {"n_estimators": n_estimators, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
        for n_estimators in (200, 400)
        for max_depth in (None, 20)
        for min_samples_leaf in (1, 2)
    ]
    rf_results = []
    best_rf = None
    for params in rf_grid:
        t0 = time.perf_counter()
        model = fit_rf(params, x_train, y_train)
        fit_s = time.perf_counter() - t0
        pred = model.predict(x_val)
        metrics = classification_metrics(y_val, pred)
        row = {"params": params, "fit_s": fit_s, "val": metrics}
        rf_results.append(row)
        print(json.dumps({"rf_val": row}, ensure_ascii=False), flush=True)
        if best_rf is None or metrics["f1_macro"] > best_rf["val"]["f1_macro"]:
            best_rf = {"params": params, "model": model, "val": metrics, "fit_s": fit_s}

    svm_results = []
    best_svm = None
    for c_value in (1.0, 10.0):
        t0 = time.perf_counter()
        scaler, model = fit_svm(c_value, x_train, y_train)
        fit_s = time.perf_counter() - t0
        pred = model.predict(scaler.transform(x_val))
        metrics = classification_metrics(y_val, pred)
        row = {
            "params": {"C": c_value},
            "fit_s": fit_s,
            "n_iter": int(np.max(model.n_iter_)),
            "val": metrics,
        }
        svm_results.append(row)
        print(json.dumps({"svm_val": row}, ensure_ascii=False), flush=True)
        if best_svm is None or metrics["f1_macro"] > best_svm["val"]["f1_macro"]:
            best_svm = {
                "params": {"C": c_value},
                "scaler": scaler,
                "model": model,
                "val": metrics,
                "fit_s": fit_s,
                "n_iter": int(np.max(model.n_iter_)),
            }

    print(json.dumps({"selected_rf": best_rf["params"], "selected_svm": best_svm["params"]}, ensure_ascii=False), flush=True)

    x_test, y_test = matrix(test)
    rf_test_pred = best_rf["model"].predict(x_test)
    svm_test_pred = best_svm["model"].predict(best_svm["scaler"].transform(x_test))

    def pack(name: str, selected: dict, test_pred: np.ndarray) -> dict:
        test_eval = evaluate_split(test, test_pred, class_table)
        test_eval["asl_hg_0"]["predicted_as"] = asl0_prediction_counts(test, test_pred, class_table)
        full_test = frame[frame["split"].eq("test")]
        return {
            "name": name,
            "params": selected["params"],
            "fit_s": selected["fit_s"],
            "val": selected["val"],
            "test_usable": test_eval,
            "test_end_to_end": {
                "global": end_to_end_metrics(full_test, test_pred),
                "hagrid": end_to_end_metrics(full_test[full_test["source"].eq("hagrid_v2_512px")], test_pred[test["source"].eq("hagrid_v2_512px").to_numpy()]),
                "asl_hg": end_to_end_metrics(full_test[full_test["source"].eq("asl_hg")], test_pred[test["source"].eq("asl_hg").to_numpy()]),
                "asl_hg_0": end_to_end_metrics(
                    full_test[full_test["class_id"].eq("asl_hg:0")],
                    test_pred[test["class_id"].eq("asl_hg:0").to_numpy()],
                ),
            },
        }

    detection = {}
    for split in ("train", "val", "test"):
        split_frame = frame[frame["split"].eq(split)]
        detection[split] = {
            "global": end_to_end_metrics(split_frame, np.zeros(int(usable_mask(split_frame).sum()), dtype=np.int32))["detection_rate"],
            "n": int(len(split_frame)),
            "n_detected": int(usable_mask(split_frame).sum()),
            "by_source": {
                source: {
                    "n": int((split_frame["source"] == source).sum()),
                    "n_detected": int(usable_mask(split_frame[split_frame["source"] == source]).sum()),
                    "detection_rate": float(
                        usable_mask(split_frame[split_frame["source"] == source]).mean()
                    ),
                }
                for source in sorted(split_frame["source"].unique())
            },
        }

    summary = {
        "seed": SEED,
        "n_features": 97,
        "rf_grid_val": rf_results,
        "svm_grid_val": svm_results,
        "detection": detection,
        "random_forest": pack("random_forest", best_rf, rf_test_pred),
        "linear_svm": pack("linear_svm", best_svm, svm_test_pred),
    }
    print("FINAL_RESULTS_START", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("FINAL_RESULTS_END", flush=True)
    out_path = Path(r"C:\Users\dell\AppData\Local\Temp\classical_train_results.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
