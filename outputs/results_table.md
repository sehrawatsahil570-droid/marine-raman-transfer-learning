# Results

Stratified 5-fold cross-validation, mean ± std over folds.

## Full training data

| Method | Accuracy | Macro F1 |
|---|---|---|
| Chance (stratified guess) | 0.127 ± 0.002 | 0.128 ± 0.002 |
| ResNet from scratch | 0.991 ± 0.007 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.994 ± 0.004 | 0.994 ± 0.004 |

## Data efficiency: macro F1 vs training-set size

| Method | 5% (~45 spectra) | 10% (~91 spectra) | 25% (~227 spectra) | 50% (~455 spectra) | 100% (~910 spectra) |
|---|---|---|---|---|---|
| ResNet from scratch | 0.796 ± 0.016 | 0.878 ± 0.025 | 0.962 ± 0.009 | 0.979 ± 0.009 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.847 ± 0.017 | 0.917 ± 0.021 | 0.962 ± 0.012 | 0.975 ± 0.010 | 0.994 ± 0.004 |

## Data efficiency: accuracy vs training-set size

| Method | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| ResNet from scratch | 0.801 ± 0.022 | 0.882 ± 0.025 | 0.963 ± 0.009 | 0.980 ± 0.008 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.857 ± 0.016 | 0.923 ± 0.021 | 0.964 ± 0.011 | 0.976 ± 0.010 | 0.994 ± 0.004 |

## Leakage check: random vs blocked folds (macro F1, simple classifiers used only as a probe)

Nearest neighbour of a spectrum is an adjacent row for 22.1% of spectra.

| Model | Random folds | Blocked folds |
|---|---|---|
| pca_svm | 0.996 ± 0.002 | 0.996 ± 0.006 |
| logreg | 0.996 ± 0.005 | 0.996 ± 0.006 |

## Pretraining (Bacteria-ID, 30 classes)

- Held-out reference accuracy: 0.936
- 'test' split accuracy (different measurement conditions): 0.478
- Best epoch 33 of 39, 38 min
