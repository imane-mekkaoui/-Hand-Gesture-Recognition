"""Run from the repository root with python -m src.evaluate."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import precision_recall_fscore_support

from src.inference.recognize import (SVM_PATH, load_landmarkers, detect_live_hands,
                                     classical_vector, _class_scores)
from src.inference.preprocess import process

VARIANTS = {"Initial": (False, False), "CLAHE": (False, True),
            "Landweber": (True, False), "Les deux": (True, True)}


def images(n, all_sources):
    refs = pd.read_csv("datasets/prepared/references.csv").query("split == 'test'")
    if not all_sources:
        refs = refs.query("dataset == 'asl_hg'")
    if n:
        keys = ["class_index"] if all_sources else ["class_index", "subject_id"]
        refs = refs.groupby(keys).sample(n=n, random_state=22)
    for path, group in refs.groupby("parquet_path"):
        table = pq.read_table(path, columns=["image"])
        for row in group.sort_values("row_index").itertuples():
            blob = table["image"][row.row_index].as_py()["bytes"]
            if hashlib.sha256(blob).hexdigest() != row.sha256:
                raise ValueError(row.sample_id)
            yield row, cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--all-sources", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/preprocessing"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model = joblib.load(SVM_PATH)
    detectors = load_landmarkers()
    cv2.setNumThreads(1)
    rows = []
    names = list(VARIANTS)
    for i, (row, bgr) in enumerate(images(args.n, args.all_sources)):
        if i == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for opts in VARIANTS.values():
                detect_live_hands(rgb, dict(detectors, options=opts), False)
            _class_scores("svm", model, np.zeros((1, 97)))
        for name in names[i % 4:] + names[:i % 4]:
            detectors["options"] = VARIANTS[name]
            start = perf_counter()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hands = detect_live_hands(rgb, detectors, False)
            pred = -1
            if hands:
                vector, _ = classical_vector(hands)
                if vector is not None:
                    scores, classes = _class_scores("svm", model, vector)
                    pred = classes[np.argmax(scores)]
            ms = 1000 * (perf_counter() - start)
            rows.append((row.sample_id, row.class_index, name, bool(hands), pred, ms))
        if i % 50 == 0:
            print(i, flush=True)
    for detector in (detectors["standard"], detectors["padded"]):
        detector.close()
    df = pd.DataFrame(rows, columns="id truth variant detected prediction ms".split())
    df.to_csv(args.out / "predictions.csv", index=False)
    summary = []
    for name in names:
        g = df[df.variant == name]
        p, r, f, _ = precision_recall_fscore_support(
            g.truth, g.prediction, labels=sorted(g.truth.unique()), average="macro", zero_division=0)
        summary.append([name, len(g), g.detected.sum(), (g.truth == g.prediction).sum(),
                        100*g.detected.mean(), 100*(g.truth == g.prediction).mean(),
                        100*p, 100*r, 100*f, g.ms.mean(), 1000/g.ms.mean()])
    result = pd.DataFrame(summary, columns="variant n hands correct detection accuracy precision recall f1 ms fps".split())
    result.to_csv(args.out / "metrics.csv", index=False)
    print(result.round(2).to_string(index=False))
    plot(args.out, rgb, result)


def plot(out, rgb, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(VARIANTS)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (name, opts) in zip(axes, VARIANTS.items()):
        ax.imshow(process(rgb, *opts))
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=180, bbox_inches="tight")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, key, title in zip(axes, ["detection", "accuracy", "ms"],
                              ["Détection (%)", "Exactitude (%)", "Temps moyen (ms)"]):
        bars = ax.barh(names, result[key], color=["#163758","#008478","#b36320","#624995"])
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_xlim(0, result[key].max()*1.28)
        ax.set_title(title)
        ax.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)


if __name__ == "__main__":
    main()
