"""Pretrain the 1D ResNet on the 30-class Bacteria-ID reference set (Step 6, part 1).

Run from the project root:  python src/pretrain.py
Saves outputs/models/bacteria_resnet.pt and outputs/results/pretrain_bacteria.json.

95% of the 60,000 reference spectra are used for training and a stratified 5%
for early stopping. The 'finetune' and 'test' splits were measured under
different conditions in the original study (a domain shift), so they are only
reported as extra information, not used to choose the stopping epoch.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_bacteria_processed
from evaluation import OUTPUT_DIR, compute_metrics, set_seed
from models import ResNet1D, count_parameters
from train_utils import fit, get_device, predict_proba

MODEL_PATH = OUTPUT_DIR / "models" / "bacteria_resnet.pt"
CONFIG = dict(lr=1e-3, batch_size=256, max_epochs=40, patience=6, weight_decay=1e-4)


def main():
    set_seed()
    X_all, y_all = load_bacteria_processed("reference")
    tr, va = train_test_split(np.arange(len(y_all)), test_size=0.05, stratify=y_all, random_state=42)
    X_tr, y_tr, X_val, y_val = X_all[tr], y_all[tr], X_all[va], y_all[va]
    X_te, y_te = load_bacteria_processed("test")
    print(f"train {X_tr.shape}, val {X_val.shape}, test {X_te.shape} on {get_device()}")

    model = ResNet1D(n_classes=30)
    print(f"parameters: {count_parameters(model):,}")
    history = fit(model, X_tr, y_tr, X_val, y_val, verbose=True, **CONFIG)

    val_acc = float((predict_proba(model, X_val).argmax(1) == y_val).mean())
    test_pred = predict_proba(model, X_te).argmax(1)
    metrics = compute_metrics(y_te, test_pred, 30)
    print(f"\nHeld-out reference accuracy {val_acc:.3f}")
    print(f"Bacteria 'test' split (different measurement conditions) accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f} "
          f"(best epoch {history['best_epoch']}, {history['seconds'] / 60:.1f} min)")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    out = OUTPUT_DIR / "results" / "pretrain_bacteria.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": CONFIG, "history": history, "heldout_reference_accuracy": val_acc,
                               "test_accuracy": metrics["accuracy"],
                               "test_macro_f1": metrics["macro_f1"]}, indent=2))
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
