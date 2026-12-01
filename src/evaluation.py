"""Evaluation protocol shared by every method (Step 3).

Rules:
  * Stratified 5-fold cross-validation with a fixed seed. The folds are saved
    to outputs/folds.json, so every method is scored on exactly the same splits.
  * The test fold is used once, for the final score. Epochs, early stopping and
    other settings are chosen on a validation slice carved out of the 4
    training folds (make_train_val_split).
  * Anything that learns from data (PCA, scaling, the network) is fitted on the
    training part only, never on the test fold.
  * Metrics: accuracy and macro F1 (every class counts equally, so the small
    SX-4 class matters as much as the others), reported as mean +/- std over folds.
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FOLDS_PATH = OUTPUT_DIR / "folds.json"
RESULTS_DIR = OUTPUT_DIR / "results"

SEED = 42
N_SPLITS = 5
VAL_FRACTION = 0.15  # share of the training folds held out for early stopping


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator, so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_folds(y: np.ndarray, n_splits: int = N_SPLITS, seed: int = SEED,
              path: Path = FOLDS_PATH) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(train_idx, test_idx), ...], creating outputs/folds.json once.

    Later calls reload the saved file, so every method uses identical folds.
    """
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["n_samples"] != len(y) or saved["n_splits"] != n_splits:
            raise ValueError(f"{path} was made for different data; delete it to rebuild.")
        return [(np.array(f["train"]), np.array(f["test"])) for f in saved["folds"]]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(y)), y))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "seed": seed, "n_splits": n_splits, "n_samples": int(len(y)),
        "folds": [{"train": tr.tolist(), "test": te.tolist()} for tr, te in folds],
    }))
    return folds


def make_train_val_split(train_idx: np.ndarray, y: np.ndarray,
                         val_fraction: float = VAL_FRACTION, seed: int = SEED):
    """Split a fold's training indices into (fit_idx, val_idx), stratified.

    The validation slice picks epochs/settings, so the test fold stays untouched.
    """
    n_classes = len(np.unique(y[train_idx]))
    n_val = max(n_classes, int(round(val_fraction * len(train_idx))))  # >= 1 per class
    return train_test_split(train_idx, test_size=n_val,
                            stratify=y[train_idx], random_state=seed)


def compute_metrics(y_true, y_pred, n_classes: int) -> dict:
    """Accuracy, macro F1, per-class F1 and confusion matrix for one fold."""
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def summarize(fold_metrics: list[dict]) -> dict:
    """Mean and std of each metric across folds; confusion matrices summed."""
    out = {}
    for key in ("accuracy", "macro_f1"):
        vals = np.array([m[key] for m in fold_metrics])
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)), "per_fold": vals.tolist()}
    pcf = np.array([m["per_class_f1"] for m in fold_metrics])
    out["per_class_f1"] = {"mean": pcf.mean(0).tolist(), "std": pcf.std(0, ddof=1).tolist()}
    out["confusion_matrix"] = np.sum([m["confusion_matrix"] for m in fold_metrics], axis=0).tolist()
    return out


def format_summary(name: str, summary: dict) -> str:
    a, f = summary["accuracy"], summary["macro_f1"]
    return (f"{name:28s} accuracy {a['mean']:.3f} ± {a['std']:.3f} | "
            f"macro F1 {f['mean']:.3f} ± {f['std']:.3f}")


def save_results(method: str, fold_metrics: list[dict], config: dict | None = None) -> Path:
    """Write one run (config + per-fold + summary) to outputs/results/<method>_<time>.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{method}_{stamp}.json"
    path.write_text(json.dumps({
        "method": method, "timestamp": stamp, "seed": SEED, "config": config or {},
        "folds": fold_metrics, "summary": summarize(fold_metrics),
    }, indent=2))
    return path


FRACTIONS = (0.05, 0.1, 0.25, 0.5, 1.0)  # share of each training fold used (data-efficiency experiment)


def subsample(train_idx: np.ndarray, y: np.ndarray, fraction: float, fold: int) -> np.ndarray:
    """Stratified subset of a fold's training indices (the test fold is never reduced).

    Seeded by fold number, so every method gets the identical subset.
    """
    if fraction >= 1.0:
        return train_idx
    keep, _ = train_test_split(train_idx, train_size=fraction,
                               stratify=y[train_idx], random_state=SEED + fold)
    return np.sort(keep)


def latest_result(method: str) -> dict:
    """Load the most recent saved run for `method` from outputs/results."""
    files = sorted(RESULTS_DIR.glob(f"{method}_2*.json"))
    if not files:
        raise FileNotFoundError(f"no results for {method}")
    return json.loads(files[-1].read_text())
