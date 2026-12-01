"""Robustness check: are the high scores caused by near-duplicate measurements?

Run from the project root:  python src/robustness.py

The CSV has no isolate or measurement-session IDs, but rows are stored in
acquisition-like order: consecutive spectra of a class are more alike than
random pairs. If random folds put "sibling" measurements in both train and
test, scores would be inflated. Blocked folds keep each class's consecutive
rows together (5 contiguous chunks per class) and are the stricter test.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_marine_processed
from evaluation import RESULTS_DIR, compute_metrics, format_summary, get_folds, summarize

warnings.filterwarnings("ignore")


def blocked_folds(y, n_splits=5):
    blocks = np.zeros(len(y), dtype=int)
    for k in np.unique(y):
        for b, part in enumerate(np.array_split(np.where(y == k)[0], n_splits)):
            blocks[part] = b
    return [(np.where(blocks != b)[0], np.where(blocks == b)[0]) for b in range(n_splits)]


MODELS = {
    "pca_svm": lambda: Pipeline([("pca", PCA(40, random_state=42)), ("scale", StandardScaler()),
                                 ("svm", SVC(C=10, gamma="scale"))]),
    "logreg": lambda: Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=0.01, max_iter=3000))]),
}


def main():
    X, y = load_marine_processed()

    # Evidence of ordering structure
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    adjacent = float((np.abs(nn - np.arange(len(y))) <= 2).mean())
    print(f"Nearest neighbour is within 2 rows: {adjacent:.1%} of spectra "
          f"(~{4 / (len(y) / 8):.1%} expected if order were random)")

    report = {"nn_adjacent_fraction": adjacent, "results": {}}
    for scheme, folds in {"random": get_folds(y), "blocked": blocked_folds(y)}.items():
        for name, make in MODELS.items():
            fm = [compute_metrics(y[te], make().fit(X[tr], y[tr]).predict(X[te]), 8) for tr, te in folds]
            s = summarize(fm)
            report["results"][f"{name}_{scheme}"] = {k: s[k] for k in ("accuracy", "macro_f1")}
            print(format_summary(f"{name} ({scheme} folds)", s))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "robustness_blocked_cv.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
