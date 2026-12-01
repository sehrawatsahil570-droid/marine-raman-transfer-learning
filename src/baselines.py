"""Classical baselines (Step 4): PCA + SVM and logistic regression.

Run from the project root:  python src/baselines.py
Hyperparameters are tuned with a 3-fold grid search INSIDE each training fold,
so the test fold is never used to pick settings.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_marine_processed
from evaluation import (FRACTIONS, SEED, compute_metrics, format_summary, get_folds,
                        save_results, set_seed, subsample, summarize)

warnings.filterwarnings("ignore", category=UserWarning)


def make_svm(n_train: int):
    # PCA cannot keep more components than the inner-CV training size allows.
    max_comp = int(n_train * 2 / 3) - 1
    comps = [c for c in (10, 20, 40, 80) if c <= max_comp] or [max_comp]
    pipe = Pipeline([("pca", PCA(random_state=SEED)), ("scale", StandardScaler()),
                     ("svm", SVC(kernel="rbf", gamma="scale"))])
    grid = {"pca__n_components": comps, "svm__C": [1, 10, 100]}
    return pipe, grid


def make_logreg(n_train: int):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=3000))])
    grid = {"lr__C": [0.001, 0.01, 0.1, 1]}
    return pipe, grid


METHODS = {"pca_svm": make_svm, "logreg": make_logreg}


def main():
    set_seed()
    X, y = load_marine_processed()
    folds = get_folds(y)
    for name, factory in METHODS.items():
        for frac in FRACTIONS:
            t0, fold_metrics, chosen = time.time(), [], []
            for k, (tr, te) in enumerate(folds):
                tr = subsample(tr, y, frac, k)
                pipe, grid = factory(len(tr))
                search = GridSearchCV(pipe, grid, scoring="f1_macro", n_jobs=-1,
                                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
                search.fit(X[tr], y[tr])
                fold_metrics.append(compute_metrics(y[te], search.predict(X[te]), 8))
                chosen.append(search.best_params_)
            method = f"{name}_frac{frac}"
            save_results(method, fold_metrics, {"fraction": frac, "chosen_params": chosen,
                                                "seconds": time.time() - t0})
            print(format_summary(method, summarize(fold_metrics)), f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
