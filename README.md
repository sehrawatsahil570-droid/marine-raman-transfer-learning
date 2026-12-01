# Identifying marine pathogens from Raman spectra, with and without bacterial pretraining

Given one Raman spectrum, predict which of 8 bacterial/yeast strains isolated from the marine worm *Urechis unicinctus* it came from. The project also tests whether a 1D ResNet pretrained on 57,000 spectra of 30 *other* bacteria (Bacteria-ID) helps, especially when only a few labelled marine spectra are available.

![Data efficiency](outputs/figures/data_efficiency.png)

## Key findings

1. **The task is close to solved with full data.** After SNV normalization, logistic regression and PCA + SVM reach **0.997 macro F1** (5-fold CV). The source paper reported >94% accuracy with an LSTM.
2. **Bacterial pretraining helps the deep model when data is scarce.** With ~5 spectra per strain, fine-tuning the pretrained ResNet gives **0.847** macro F1, against **0.796** for the same network trained from scratch. With ~11 per strain it gives 0.917 against 0.878. The gap closes as data grows.
3. **The frozen bacterial features are not enough on their own** (0.69–0.90). The network has to be fine-tuned to adapt to the marine strains.
4. **A linear model is the strongest method at every data size**, including 5%, where logistic regression reaches 0.906. For a small, clean spectral dataset, a well-normalized linear baseline is hard to beat.
5. **The high scores are not caused by data leakage.** Neighbouring rows of the CSV are unusually similar, which suggests batch measurements. Blocked folds that keep neighbouring spectra together give the same score as random folds.

## Results

Stratified 5-fold cross-validation, mean ± std over folds. Every method uses the same folds (`outputs/folds.json`).

**Full training data (~910 spectra per fold)**

| Method | Accuracy | Macro F1 |
|---|---|---|
| Chance (stratified guess) | 0.127 ± 0.002 | 0.128 ± 0.002 |
| PCA + SVM | 0.997 ± 0.002 | 0.997 ± 0.003 |
| Logistic regression | 0.997 ± 0.004 | 0.997 ± 0.004 |
| ResNet, from scratch | 0.991 ± 0.007 | 0.991 ± 0.007 |
| Transfer, frozen backbone | 0.902 ± 0.035 | 0.895 ± 0.038 |
| Transfer, fine-tuned | 0.994 ± 0.004 | 0.994 ± 0.004 |

**Data efficiency: macro F1 vs share of the training fold used** (the test fold is never reduced)

| Method | 5% (~45) | 10% (~91) | 25% (~227) | 50% (~455) | 100% (~910) |
|---|---|---|---|---|---|
| PCA + SVM | 0.829 ± 0.061 | 0.948 ± 0.016 | 0.990 ± 0.010 | 0.997 ± 0.003 | 0.997 ± 0.003 |
| Logistic regression | **0.906 ± 0.029** | **0.956 ± 0.031** | **0.991 ± 0.005** | **0.997 ± 0.002** | **0.997 ± 0.004** |
| ResNet, from scratch | 0.796 ± 0.016 | 0.878 ± 0.025 | 0.962 ± 0.009 | 0.979 ± 0.009 | 0.991 ± 0.007 |
| Transfer, frozen backbone | 0.692 ± 0.060 | 0.796 ± 0.030 | 0.867 ± 0.032 | 0.867 ± 0.037 | 0.895 ± 0.038 |
| Transfer, fine-tuned | 0.847 ± 0.017 | 0.917 ± 0.021 | 0.962 ± 0.012 | 0.975 ± 0.010 | 0.994 ± 0.004 |

More tables (robustness check, pretraining) are in [outputs/results_table.md](outputs/results_table.md). The full write-up is in [REPORT.md](REPORT.md).

### Which strains get confused?

With 5% of the training data, the errors concentrate on SX-4, SX-5, SX-7 and SX-8. SX-4 has the fewest spectra (102) and the noisiest ones. Pretraining helps SX-1 (F1 0.82 → 0.92), SX-8 (0.67 → 0.86) and SX-7 (0.67 → 0.77), but not SX-4 or SX-5.

![Confusion matrices at 5%](outputs/figures/confusion_5pct.png)

### What does the model look at?

The gradient × input importance of the fine-tuned model peaks at bands commonly assigned to CH₂ deformation in lipids and proteins (~1450 cm⁻¹), phenylalanine (~1003), nucleic acids (~786), and C–C/C–N stretching (~1127). SX-4 relies most on the ~785 cm⁻¹ nucleic-acid region.

![Saliency](outputs/figures/saliency.png)

## How to run

Tested on macOS (Apple silicon) with Python 3.15 and PyTorch 2.15. The deep models use the Apple GPU (MPS) automatically, or CUDA, or the CPU.

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Data.**
- The marine CSV downloads itself on first use.
- For Bacteria-ID, download `X_reference.npy`, `y_reference.npy`, `X_test.npy`, `y_test.npy` and `wavenumbers.npy` from the [Bacteria-ID data folder](https://www.dropbox.com/sh/gmgduvzyl5tken6/AABtSWXWPjoUBkKyC2e7Ag6Da?dl=0) (linked from [csho33/bacteria-ID](https://github.com/csho33/bacteria-ID)) into `data/`.

**Reproduce everything** (about 1.5 hours on an Apple-silicon laptop; most of it is pretraining):

```bash
./run_all.sh
```

Or one step at a time:

| Command | What it does | Time |
|---|---|---|
| `python src/check_evaluation.py` | builds and checks the 5 folds, chance-level scores | seconds |
| `python src/baselines.py` | PCA + SVM and logistic regression, tuned inside each training fold | ~1 min |
| `python src/robustness.py` | random vs blocked folds (leakage check) | ~1 min |
| `python src/deep_cv.py --method scratch` | ResNet from scratch | ~25 min |
| `python src/pretrain.py` | pretrains the ResNet on 57k bacteria spectra | ~40 min |
| `python src/deep_cv.py --method transfer` | frozen backbone, then fine-tuning | ~25 min |
| `python src/analyze.py` | tables and figures | ~10 s |

Every run is saved to `outputs/results/<method>_<timestamp>.json` with its settings and per-fold scores.

## Project structure

```
data/                 datasets (not in git)
notebooks/01_eda.ipynb  exploratory analysis of both datasets
src/
  data.py             loading, shared wavenumber grid, SNV
  evaluation.py       folds, validation split, metrics, result saving
  models.py           1D ResNet (backbone + replaceable head)
  train_utils.py      training loop, augmentation, early stopping
  baselines.py        PCA + SVM, logistic regression
  pretrain.py         bacteria pretraining
  deep_cv.py          scratch / transfer experiments
  robustness.py       blocked-fold leakage check
  analyze.py          tables and figures
outputs/              results JSON, figures, folds, logs
```

## Method in brief

- **Shared preprocessing.** Both datasets are interpolated onto 1,000 points over 600–1790 cm⁻¹, the range they share, then SNV-normalized one spectrum at a time.
- **Evaluation.** Stratified 5-fold CV with a fixed seed.
  - Settings are chosen on a 15% validation slice of the training folds, or by an inner grid search for the baselines.
  - The test fold is only used for the final score.
  - Metrics are accuracy and macro F1.
- **ResNet.** 5 residual blocks, 406k parameters, global average pooling, dropout.
  - Training uses augmentation (intensity scaling, ±3-point shifts, sloped baselines, noise), AdamW, label smoothing and early stopping.
- **Transfer.**
  - Pretrain on Bacteria-ID: 93.6% accuracy on held-out reference spectra.
  - Replace the 30-class head with an 8-class head and train only the head (backbone frozen).
  - Then unfreeze everything and fine-tune at a 10× lower learning rate.

## Limitations

- **The marine wavenumber axis is reconstructed.** The CSV gives no wavenumbers, so 600–1800 cm⁻¹ is assumed evenly spaced. The phenylalanine (~1003) and CH₂ (~1450) peaks line up with Bacteria-ID, so the alignment looks roughly right, but it is not a calibration.
- **There are no isolate or session IDs.** Blocked folds are a proxy check, not true grouping by biological replicate.
- **Five folds give coarse uncertainty.** Differences smaller than about one standard deviation should not be over-interpreted.
- **Some randomness can't be fixed.** GPU (MPS) training is not bit-for-bit deterministic, so rerunning the deep models gives slightly different numbers.

## Data and citations

- Marine pathogens: Yu, S. et al. (2021). *Analysis of Raman Spectra by Using Deep Learning Methods in the Identification of Marine Pathogens.* Analytical Chemistry 93(32), 11089–11098. [doi:10.1021/acs.analchem.1c00431](https://doi.org/10.1021/acs.analchem.1c00431). CSV rehosted at [zshicode/Raman-Spectra-Deep-Learning](https://github.com/zshicode/Raman-Spectra-Deep-Learning).
- Bacteria-ID: Ho, C.-S. et al. (2019). *Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning.* Nature Communications 10, 4927. [doi:10.1038/s41467-019-12898-9](https://doi.org/10.1038/s41467-019-12898-9).
