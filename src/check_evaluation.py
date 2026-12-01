"""Step 3 check: build the folds, verify them, and score chance-level baselines.

Run from the project root:  python src/check_evaluation.py
"""
import numpy as np
from sklearn.dummy import DummyClassifier

from data import MARINE_CLASS_NAMES, load_marine
from evaluation import (compute_metrics, format_summary, get_folds,
                        make_train_val_split, save_results, set_seed, summarize)

set_seed()
X, y, _ = load_marine()
n_classes = len(MARINE_CLASS_NAMES)
folds = get_folds(y)

# 1. Every spectrum is tested exactly once, and train/test never overlap.
all_test = np.concatenate([te for _, te in folds])
assert len(all_test) == len(y) and len(np.unique(all_test)) == len(y)
for tr, te in folds:
    assert len(np.intersect1d(tr, te)) == 0

# 2. Each fold keeps the class mix (stratification).
print("Test-fold class counts (rows = folds):")
print("        " + " ".join(f"{n:>5s}" for n in MARINE_CLASS_NAMES))
for i, (tr, te) in enumerate(folds):
    print(f"fold {i}  " + " ".join(f"{c:5d}" for c in np.bincount(y[te], minlength=n_classes)))

# 3. The validation slice comes out of the training folds only.
tr, te = folds[0]
fit_idx, val_idx = make_train_val_split(tr, y)
assert len(np.intersect1d(val_idx, te)) == 0 and len(np.intersect1d(fit_idx, val_idx)) == 0
print(f"\nFold 0 sizes: fit {len(fit_idx)}, validation {len(val_idx)}, test {len(te)}")

# 4. Chance-level baselines through the full protocol: any real model must beat these.
print("\nChance-level reference (5-fold CV):")
for strategy in ["most_frequent", "stratified"]:
    fold_metrics = []
    for tr, te in folds:
        clf = DummyClassifier(strategy=strategy, random_state=42).fit(X[tr], y[tr])
        fold_metrics.append(compute_metrics(y[te], clf.predict(X[te]), n_classes))
    print(format_summary(f"dummy ({strategy})", summarize(fold_metrics)))
    save_results(f"dummy_{strategy}", fold_metrics, {"strategy": strategy})

print("\nAll checks passed. Folds saved to outputs/folds.json")
