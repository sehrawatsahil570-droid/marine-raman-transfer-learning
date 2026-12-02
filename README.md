# Identifying marine pathogens from Raman spectra with transfer learning

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sehrawatsahil570-droid/marine-raman-transfer-learning/blob/main/notebooks/colab_demo.ipynb) — run the demo in your browser, no installation needed.

Given one Raman spectrum, predict which of 8 bacterial/yeast strains isolated from the marine worm *Urechis unicinctus* it came from. Two methods are compared:

1. **1D ResNet from scratch**, trained only on the marine spectra.
2. **1D ResNet with transfer learning**, pretrained on 57,000 spectra of 30 clinical bacteria (Bacteria-ID), then fine-tuned on the marine spectra.

![Data efficiency](outputs/figures/data_efficiency.png)

## Key findings

- **Both methods reach about 99% accuracy with the full training data:** 99.4% ± 0.4 with transfer learning and 99.1% ± 0.7 from scratch (5-fold cross-validation).
- **Pretraining helps most when labelled data is scarce.** With about 5 spectra per strain, accuracy rises from 80.1% to 85.7% and macro F1 from 0.796 to 0.847. With about 11 per strain, accuracy rises from 88.2% to 92.3%.
- **The gain is concentrated in strains that look alike.** F1 rises by 0.19 for SX-8 and by about 0.11 each for SX-1 and SX-7. SX-4 and SX-5 are not helped.
- **Fine-tuning is essential.** With the bacterial backbone frozen and only the new output layer trained, the model scores lower than training from scratch at every data size (macro F1 0.692 at 5%, 0.895 at 100%).
- **The scores are not caused by data leakage.** Folds that keep neighbouring measurements together give the same score as random folds.

## Results

Stratified 5-fold cross-validation, mean ± std over folds. Both methods use the same folds (`outputs/folds.json`).

**Accuracy vs share of each training fold used** (the test fold is never reduced)

| Method | 5% (~45 spectra) | 10% (~91) | 25% (~227) | 50% (~455) | 100% (~910) |
|---|---|---|---|---|---|
| ResNet from scratch | 0.801 ± 0.022 | 0.882 ± 0.025 | 0.963 ± 0.009 | **0.980 ± 0.008** | 0.991 ± 0.007 |
| ResNet with transfer learning | **0.857 ± 0.016** | **0.923 ± 0.021** | **0.964 ± 0.011** | 0.976 ± 0.010 | **0.994 ± 0.004** |

**Macro F1**

| Method | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| ResNet from scratch | 0.796 ± 0.016 | 0.878 ± 0.025 | 0.962 ± 0.009 | 0.979 ± 0.009 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.847 ± 0.017 | 0.917 ± 0.021 | 0.962 ± 0.012 | 0.975 ± 0.010 | 0.994 ± 0.004 |

Random guessing scores 12.7% accuracy. With full data, the transfer model makes 7 errors out of 1,138 test predictions and the scratch model 10.

More tables are in [outputs/results_table.md](outputs/results_table.md), and the full write-up is in [REPORT.md](REPORT.md).

### Which strains get confused?

With 5% training data, transfer learning cuts SX-1/SX-8 mix-ups from 29 to 7 and SX-7/SX-8 mix-ups from 44 to 14. SX-4 and SX-5 remain the hardest strains for both methods.

![Confusion matrices at 5%](outputs/figures/confusion_5pct.png)

### What does the model look at?

The transfer model's importance (|gradient × input|) peaks at bands commonly assigned to:
- CH₂ deformation in lipids and proteins (~1450 cm⁻¹)
- phenylalanine (~1003 cm⁻¹)
- nucleic acids (~786 cm⁻¹)
- C–C/C–N stretching (~1127 cm⁻¹)

![Saliency](outputs/figures/saliency.png)

## How to run

Tested on macOS (Apple silicon) with Python 3.15 and PyTorch 2.15. Training uses the Apple GPU (MPS) automatically, or CUDA, or the CPU.

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Quick demo (seconds, uses the saved trained models):**

```bash
python src/demo.py                # accuracy of both methods + 5 random test spectra
python src/demo.py --index 523    # classify one specific spectrum (0-1137)
python src/demo.py --show         # also open the plot window
python src/demo.py --train-demo   # watch the ResNet train for 10 epochs (~10 s)
```

The trained models are included in `outputs/models/`, so the demo works right after cloning.

**Data.**
- The marine CSV downloads itself on first use.
- For Bacteria-ID, download `X_reference.npy`, `y_reference.npy`, `X_test.npy`, `y_test.npy` and `wavenumbers.npy` from the [Bacteria-ID data folder](https://www.dropbox.com/sh/gmgduvzyl5tken6/AABtSWXWPjoUBkKyC2e7Ag6Da?dl=0) (linked from [csho33/bacteria-ID](https://github.com/csho33/bacteria-ID)) into `data/`.

**Reproduce everything** (about 1.5 hours on an Apple-silicon laptop):

```bash
./run_all.sh
```

| Command | What it does | Time |
|---|---|---|
| `python src/check_evaluation.py` | builds and checks the 5 folds | seconds |
| `python src/robustness.py` | leakage check: random vs blocked folds | ~1 min |
| `python src/deep_cv.py --method scratch` | Method 1: ResNet from scratch | ~25 min |
| `python src/pretrain.py` | pretrains the ResNet on 57k bacteria spectra | ~40 min |
| `python src/deep_cv.py --method transfer` | Method 2: frozen stage, then fine-tuning | ~25 min |
| `python src/analyze.py` | tables and figures | ~10 s |

Every run is saved to `outputs/results/<method>_<timestamp>.json` with its settings and per-fold scores.

## Project structure

```
data/                   datasets (not in git)
notebooks/01_eda.ipynb  exploratory analysis of both datasets
notebooks/colab_demo.ipynb  one-click demo for Google Colab
src/
  data.py               loading, shared wavenumber grid, SNV
  evaluation.py         folds, validation split, metrics, result saving
  models.py             1D ResNet (backbone + replaceable head)
  train_utils.py        training loop, augmentation, early stopping
  pretrain.py           bacteria pretraining
  deep_cv.py            scratch / transfer experiments
  robustness.py         leakage check
  analyze.py            tables and figures
  demo.py               quick demo with the trained models
outputs/                results JSON, figures, folds, logs
```

## Method in brief

- **Shared preprocessing.** Both datasets are interpolated onto 1,000 points over 600–1790 cm⁻¹, the range they share, then SNV-normalized one spectrum at a time.
- **Evaluation.** Stratified 5-fold CV with a fixed seed.
  - Early stopping uses a 15% validation slice of the training folds.
  - The test fold is only used for the final score.
- **ResNet.** 5 residual blocks, 406k parameters, global average pooling, dropout.
  - Training uses augmentation (intensity scaling, ±3-point shifts, sloped baselines, noise), AdamW, label smoothing and early stopping.
- **Transfer.**
  - Pretrain on Bacteria-ID: 93.6% accuracy on held-out reference spectra.
  - Swap the 30-class head for an 8-class one and train only the head (stage 1).
  - Then fine-tune all layers at a 10× lower learning rate (stage 2).

## Limitations

- **The marine wavenumber axis is reconstructed.** The CSV gives no wavenumbers, so 600–1800 cm⁻¹ is assumed evenly spaced. Peak alignment with Bacteria-ID suggests this is roughly right, but it is not a calibration.
- **There are no isolate or session IDs.** The blocked-fold check is a proxy, not true grouping by biological replicate.
- **Five folds give coarse uncertainty.** The transfer gain is clear at 5–10% of the data but within noise from 25% upward.
- **Deep learning is not strictly needed at full data.** A simple PCA + SVM, used in the leakage check, also reached 99.6% accuracy. The case for the deep model rests on the small-data setting.
- **Some randomness can't be fixed.** GPU (MPS) training is not bit-for-bit deterministic.

## Data and citations

- Marine pathogens: Yu, S. et al. (2021). *Analysis of Raman Spectra by Using Deep Learning Methods in the Identification of Marine Pathogens.* Analytical Chemistry 93(32), 11089–11098. [doi:10.1021/acs.analchem.1c00431](https://doi.org/10.1021/acs.analchem.1c00431). CSV rehosted at [zshicode/Raman-Spectra-Deep-Learning](https://github.com/zshicode/Raman-Spectra-Deep-Learning).
- Bacteria-ID: Ho, C.-S. et al. (2019). *Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning.* Nature Communications 10, 4927. [doi:10.1038/s41467-019-12898-9](https://doi.org/10.1038/s41467-019-12898-9).
