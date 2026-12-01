"""Deep models under the shared 5-fold protocol (Steps 5 and 6).

Run from the project root:
    python src/deep_cv.py --method scratch
    python src/deep_cv.py --method transfer     (needs src/pretrain.py first)

Methods
  resnet_scratch     1D ResNet, random initial weights.
  transfer_probe     bacteria-pretrained backbone frozen; only a new 8-class head
                     is trained (stage 1). Measures how useful bacteria features are as-is.
  transfer_finetune  stage 1, then everything unfrozen and trained with a 10x
                     smaller learning rate (stage 2).

Each runs at every training fraction in evaluation.FRACTIONS. Early stopping
uses a validation slice from the training folds; the test fold is scored once.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_marine_processed
from evaluation import (FRACTIONS, OUTPUT_DIR, compute_metrics, format_summary, get_folds,
                        make_train_val_split, save_results, set_seed, subsample, summarize)
from models import ResNet1D
from pretrain import MODEL_PATH
from train_utils import fit, predict_proba

N_CLASSES = 8
MODEL_DIR = OUTPUT_DIR / "models"
SCRATCH = dict(lr=1e-3, max_epochs=200, patience=25)
PROBE = dict(lr=1e-3, max_epochs=150, patience=20, freeze_backbone=True)
FINETUNE = dict(lr=1e-4, max_epochs=200, patience=25)


def batch_size_for(n: int) -> int:
    return 16 if n < 200 else 64


def load_pretrained() -> ResNet1D:
    model = ResNet1D(n_classes=30)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.replace_head(N_CLASSES)
    return model


def score(model, X, y, te):
    return compute_metrics(y[te], predict_proba(model, X[te]).argmax(1), N_CLASSES)


def run_scratch(X, y, folds, frac):
    metrics, logs = [], []
    for k, (tr, te) in enumerate(folds):
        set_seed(42 + k)
        fi, vi = make_train_val_split(subsample(tr, y, frac, k), y)
        model = ResNet1D(N_CLASSES)
        h = fit(model, X[fi], y[fi], X[vi], y[vi], batch_size=batch_size_for(len(fi)), seed=42 + k, **SCRATCH)
        metrics.append(score(model, X, y, te))
        logs.append({"best_epoch": h["best_epoch"], "seconds": round(h["seconds"], 1)})
        if frac == 1.0:
            torch.save(model.state_dict(), MODEL_DIR / f"resnet_scratch_fold{k}.pt")
    return {"resnet_scratch": (metrics, logs)}


def run_transfer(X, y, folds, frac):
    probe_m, fine_m, logs = [], [], []
    for k, (tr, te) in enumerate(folds):
        set_seed(42 + k)
        fi, vi = make_train_val_split(subsample(tr, y, frac, k), y)
        bs = batch_size_for(len(fi))
        model = load_pretrained()
        h1 = fit(model, X[fi], y[fi], X[vi], y[vi], batch_size=bs, seed=42 + k, **PROBE)
        probe_m.append(score(model, X, y, te))
        h2 = fit(model, X[fi], y[fi], X[vi], y[vi], batch_size=bs, seed=42 + k, **FINETUNE)
        fine_m.append(score(model, X, y, te))
        logs.append({"probe_best_epoch": h1["best_epoch"], "finetune_best_epoch": h2["best_epoch"],
                     "seconds": round(h1["seconds"] + h2["seconds"], 1)})
        if frac == 1.0:
            torch.save(model.state_dict(), MODEL_DIR / f"transfer_finetune_fold{k}.pt")
    return {"transfer_probe": (probe_m, logs), "transfer_finetune": (fine_m, logs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["scratch", "transfer"], required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=list(FRACTIONS))
    args = ap.parse_args()

    X, y = load_marine_processed()
    folds = get_folds(y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    runner = run_scratch if args.method == "scratch" else run_transfer
    configs = {"resnet_scratch": SCRATCH, "transfer_probe": PROBE,
               "transfer_finetune": {"probe": PROBE, "finetune": FINETUNE}}

    for frac in args.fractions:
        t0 = time.time()
        for name, (metrics, logs) in runner(X, y, folds, frac).items():
            cfg = {"fraction": frac, "train": configs[name], "fold_logs": logs}
            save_results(f"{name}_frac{frac}", metrics, cfg)
            print(format_summary(f"{name}_frac{frac}", summarize(metrics)),
                  f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
