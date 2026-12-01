#!/usr/bin/env bash
# Reproduce every result in the README. Run from the project root with the venv active.
# Needs the Bacteria-ID .npy files in data/ (see README); the marine CSV downloads itself.
set -euo pipefail
python src/check_evaluation.py          # folds + chance level            (~seconds)
python src/baselines.py                 # PCA+SVM, logistic regression    (~1 min)
python src/robustness.py                # random vs blocked folds         (~1 min)
python src/deep_cv.py --method scratch  # ResNet from scratch             (~25 min on Apple GPU)
python src/pretrain.py                  # pretrain on 57k bacteria        (~40 min on Apple GPU)
python src/deep_cv.py --method transfer # frozen backbone + fine-tuning   (~30 min)
python src/analyze.py                   # tables + figures
