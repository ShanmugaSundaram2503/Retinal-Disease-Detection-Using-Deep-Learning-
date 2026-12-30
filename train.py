"""Train one model: python src/train.py --data data/OCT2017 --model resnet18"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from common import (CLASSES, EVAL_TF, MODELS, TRAIN_TF, OCTDataset, seed_all,
                    split_data)
from models import build_model


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:  # keep frozen BatchNorm statistics unchanged
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                m.eval()
    total, truth, preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = loss_fn(output, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
            truth += labels.tolist()
            preds += output.argmax(1).tolist()
    accuracy = sum(a == b for a, b in zip(truth, preds)) / len(truth)
    f1 = f1_score(truth, preds, average="macro", labels=range(4),
                  zero_division=0)
    return total / len(truth), accuracy, f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", choices=MODELS, default="resnet18")
    p.add_argument("--mode", choices=["feature", "finetune"],
                   default="finetune")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--limit", type=int, help="max train images per class")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()

    seed_all()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, _ = split_data(a.data, limit=a.limit)
    train_dl = DataLoader(OCTDataset(train, TRAIN_TF), a.batch_size,
                          shuffle=True, num_workers=2)
    val_dl = DataLoader(OCTDataset(val, EVAL_TF), a.batch_size, num_workers=2)
    model = build_model(a.model, a.mode, not a.no_pretrained,
                        a.dropout).to(device)

    counts = torch.bincount(torch.tensor([y for _, y in train]), minlength=4)
    weights = len(train) / (4 * counts.clamp(min=1).float())
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        [x for x in model.parameters() if x.requires_grad],
        lr=a.lr, weight_decay=a.weight_decay)

    out = Path(a.out, a.model)
    out.mkdir(parents=True, exist_ok=True)
    history, best, waited, start = [], -1.0, 0, time.time()
    print(f"{device} | train {len(train)} | val {len(val)} | "
          f"classes {dict(zip(CLASSES, counts.tolist()))}")
    for epoch in range(1, a.epochs + 1):
        tr = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va = run_epoch(model, val_dl, loss_fn, device)
        history.append({"train_loss": tr[0], "train_acc": tr[1],
                        "val_loss": va[0], "val_acc": va[1], "val_f1": va[2]})
        print(f"epoch {epoch}: train {tr[0]:.3f}/{tr[1]:.3f} "
              f"val {va[0]:.3f}/{va[1]:.3f} f1 {va[2]:.3f}")
        if va[2] > best:
            best, waited = va[2], 0
            torch.save({"name": a.model, "state": model.state_dict()},
                       out / "best.pt")
        else:
            waited += 1
            if waited >= a.patience:
                print("Early stopping")
                break

    info = {"args": vars(a), "best_val_f1": best,
            "train_seconds": time.time() - start, "history": history}
    (out / "history.json").write_text(json.dumps(info, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["loss", "acc"]):
        for split in ["train", "val"]:
            ax.plot([h[f"{split}_{key}"] for h in history], label=split)
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.savefig(out / "curves.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
