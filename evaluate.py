"""Evaluate all trained models: python src/evaluate.py --data data/OCT2017"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from torch.utils.data import DataLoader

from common import CLASSES, EVAL_TF, MODELS, OCTDataset, split_data
from gradcam import load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    _, _, test = split_data(a.data)
    loader = DataLoader(OCTDataset(test, EVAL_TF), 32)
    rows = []
    for name in MODELS:
        checkpoint = Path(a.out, name, "best.pt")
        if not checkpoint.exists():
            continue
        model, _ = load_model(checkpoint)
        truth, preds, confidence = [], [], []
        start = time.time()
        with torch.no_grad():
            for images, labels in loader:
                prob = model(images).softmax(1)
                score, pred = prob.max(1)
                truth += labels.tolist()
                preds += pred.tolist()
                confidence += score.tolist()
        elapsed = time.time() - start
        report = classification_report(
            truth, preds, labels=range(4), target_names=CLASSES,
            output_dict=True, zero_division=0)
        folder = checkpoint.parent
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        matrix = confusion_matrix(truth, preds, labels=range(4))
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot()
        plt.title(name)
        plt.savefig(folder / "confusion.png", bbox_inches="tight")
        plt.close()
        with open(folder / "errors.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "true", "predicted", "confidence"])
            for (path, _), t, y, c in zip(test, truth, preds, confidence):
                if t != y:
                    writer.writerow([path, CLASSES[t], CLASSES[y], f"{c:.3f}"])
        history = json.loads((folder / "history.json").read_text())
        macro = report["macro avg"]
        rows.append({
            "model": name,
            "val_f1": round(history["best_val_f1"], 4),
            "accuracy": round(sum(map(int.__eq__, truth, preds))
                              / len(truth), 4),
            "precision": round(macro["precision"], 4),
            "recall": round(macro["recall"], 4),
            "f1": round(macro["f1-score"], 4),
            "ms_per_image": round(1000 * elapsed / len(test), 1),
            "size_mb": round(checkpoint.stat().st_size / 1e6, 1),
            "train_min": round(history["train_seconds"] / 60, 1)})
    if not rows:
        raise SystemExit("No trained models found. Run train.py first.")
    with open(Path(a.out, "comparison.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    # Choose by validation score so the test set stays unbiased
    best = max(rows, key=lambda r: r["val_f1"])["model"]
    shutil.copy(Path(a.out, best, "best.pt"), Path(a.out, "best_model.pt"))
    print("Best model:", best)


if __name__ == "__main__":
    main()
