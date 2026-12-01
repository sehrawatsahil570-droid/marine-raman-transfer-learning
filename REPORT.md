# Marine Pathogen Identification from Raman Spectra: Classical Models, 1D ResNet and Cross-Dataset Transfer Learning

## 1. Objectives

1. Classify Raman spectra of 8 strains isolated from *Urechis unicinctus* (SX-1 to SX-8), measured by accuracy and macro F1.
2. Compare classical machine learning (PCA + SVM, logistic regression) with a 1D ResNet trained from scratch.
3. Test whether pretraining the ResNet on a different, larger bacterial dataset (Bacteria-ID, 30 classes) improves marine-strain classification, especially when labelled marine spectra are scarce.
4. Check that the results are not inflated by data leakage, and find which strains are hard to separate and why.

## 2. Datasets

| | Marine pathogens (target) | Bacteria-ID (pretraining) |
|---|---|---|
| Source | Yu et al. 2021, *Anal. Chem.* | Ho et al. 2019, *Nat. Commun.* |
| Spectra | 1,138 | 60,000 (reference split) |
| Classes | 8 | 30 |
| Per class | 149 / 150 / 150 / **102** / 137 / 150 / 150 / 150 | 2,000 |
| Points | 1,200 | 1,000 |
| Range | 600–1800 cm⁻¹ (axis not given; assumed evenly spaced) | 382–1792 cm⁻¹ (given, uneven steps of 1.2–1.56, stored high to low) |
| Missing values | none | none |
| Stored as | min-max normalized to 0–1 | min-max normalized to 0–1 |

**Exploratory findings** (`notebooks/01_eda.ipynb`):
- **SX-4 is the problem class.** It is the smallest class, and its spectra are much noisier and more variable than the others.
- **Some strain pairs have nearly identical average spectra.** The correlations between class means are SX-5/SX-7 r = 0.96, SX-1/SX-8 r = 0.92 and SX-2/SX-3 r = 0.82, which made them the predicted confusions.
- **The two datasets line up.** The overall mean spectra share a sharp ~1003 cm⁻¹ peak (phenylalanine) and a dominant ~1450 cm⁻¹ peak (CH₂ deformation), at the same positions. That supports the reconstructed marine axis.

## 3. Preprocessing

1. **Common grid.** Both datasets are linearly interpolated onto 1,000 evenly spaced points over 600–1790 cm⁻¹, the range they share, after flipping the Bacteria-ID axis to ascending order. All methods use this grid, so the comparison is fair and the pretrained network sees marine spectra in the layout it was trained on.
2. **SNV (standard normal variate).** Each spectrum is centred and scaled by its own mean and standard deviation. This removes overall intensity and offset differences. It uses no information from other spectra, so it cannot leak test data.
3. **Augmentation** (deep models, training batches only):
   - random intensity scaling (0.9–1.1)
   - wavenumber shifts of ±3 points
   - a random sloped baseline
   - Gaussian noise (σ up to 0.05)

## 4. Evaluation protocol

- **Folds.** Stratified 5-fold cross-validation with seed 42. The folds are saved once (`outputs/folds.json`) and reused by every method.
- **Model selection never touches the test fold.**
  - Baselines: hyperparameters come from a 3-fold grid search inside the training folds.
  - Deep models: early stopping uses a stratified 15% validation slice of the training folds.
- **Metrics.** Accuracy and macro F1 (each class weighted equally, so SX-4 counts fully), reported as mean ± sample std over the 5 folds. Confusion matrices are summed over folds.
- **Data-efficiency experiment.** Each training fold is reduced to 5%, 10%, 25%, 50% or 100% by stratified sampling, seeded by fold, so all methods get the same subsets. The test fold is never reduced. At 5% there are about 45 training spectra (~4–6 per strain).
- **Leakage check.** The CSV has no isolate or session IDs. A "blocked" scheme therefore splits each class into 5 contiguous chunks of rows, which keeps measurements taken close together on the same side of the split.

## 5. Models

| Model | Details |
|---|---|
| PCA + SVM | PCA (10–80 components, tuned) → standardize → RBF SVM (C tuned) |
| Logistic regression | standardize → L2 logistic regression (C tuned) |
| 1D ResNet | stem conv (k = 7, 32 ch) → 5 residual blocks (32, 64, 64, 128, 128 ch; four with stride 2) → global average pooling → dropout 0.3 → linear. 406k parameters. AdamW, lr 1e-3, label smoothing 0.05, reduce-on-plateau, early stopping (patience 25) |
| Transfer, frozen backbone | ResNet pretrained on Bacteria-ID; 30-class head replaced by a new 8-class head; only the head trained (lr 1e-3, backbone batch-norm statistics frozen) |
| Transfer, fine-tuned | frozen-backbone stage, then all layers unfrozen and trained at lr 1e-4 |

**Pretraining.**
- **Data.** 57,000 Bacteria-ID reference spectra, with a stratified 5% held out for early stopping.
- **Training.** Batch size 256. The best epoch was 33 of 39, after 38 minutes on an Apple-silicon GPU.
- **Held-out accuracy.** 93.6% on held-out reference spectra.
- **A domain-shift lesson.** The Bacteria-ID "finetune" and "test" splits were measured under different conditions. Using the finetune split for early stopping at first stalled validation accuracy at ~40% and would have stopped pretraining too early. The pretrained model scores 47.8% on the test split, which confirms the shift. This is why held-out reference spectra were used for early stopping instead.

## 6. Results

### 6.1 Full training data

| Method | Accuracy | Macro F1 |
|---|---|---|
| Chance (stratified guess) | 0.127 ± 0.002 | 0.128 ± 0.002 |
| PCA + SVM | 0.997 ± 0.002 | 0.997 ± 0.003 |
| Logistic regression | 0.997 ± 0.004 | 0.997 ± 0.004 |
| ResNet, from scratch | 0.991 ± 0.007 | 0.991 ± 0.007 |
| Transfer, frozen backbone | 0.902 ± 0.035 | 0.895 ± 0.038 |
| Transfer, fine-tuned | 0.994 ± 0.004 | 0.994 ± 0.004 |

Across the 1,138 test predictions, the linear models make 3 errors, the fine-tuned transfer model 7 and the scratch ResNet 10.

### 6.2 Data efficiency (macro F1)

| Method | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| PCA + SVM | 0.829 ± 0.061 | 0.948 ± 0.016 | 0.990 ± 0.010 | 0.997 ± 0.003 | 0.997 ± 0.003 |
| Logistic regression | 0.906 ± 0.029 | 0.956 ± 0.031 | 0.991 ± 0.005 | 0.997 ± 0.002 | 0.997 ± 0.004 |
| ResNet, from scratch | 0.796 ± 0.016 | 0.878 ± 0.025 | 0.962 ± 0.009 | 0.979 ± 0.009 | 0.991 ± 0.007 |
| Transfer, frozen backbone | 0.692 ± 0.060 | 0.796 ± 0.030 | 0.867 ± 0.032 | 0.867 ± 0.037 | 0.895 ± 0.038 |
| Transfer, fine-tuned | 0.847 ± 0.017 | 0.917 ± 0.021 | 0.962 ± 0.012 | 0.975 ± 0.010 | 0.994 ± 0.004 |

### 6.3 Leakage check (macro F1, fixed hyperparameters)

| Model | Random folds | Blocked folds |
|---|---|---|
| PCA + SVM | 0.996 ± 0.002 | 0.996 ± 0.006 |
| Logistic regression | 0.996 ± 0.005 | 0.996 ± 0.006 |

For 22.1% of spectra, the nearest neighbour lies within 2 rows in the CSV, against ~2.8% if row order were random. So the data has acquisition-order structure. Blocking on it does not change the scores.

## 7. Analysis

**Does transfer learning help?** For the deep model, yes, and most where data is scarce:
- Fine-tuning the pretrained backbone improves on training from scratch by +0.051 macro F1 at 5% and +0.039 at 10%.
- It is equal at 25%, and the scratch model is ahead by 0.004 at 50%, which is within one fold standard deviation.
- At 100% the fine-tuned model is ahead by 0.003, also within noise.

So pretraining on unrelated bacteria transfers useful low-level spectral features, such as peak shapes and band positions, that a randomly initialised network has to learn from very few examples.

**Are bacterial features enough on their own?** No. With the backbone frozen, the model trails every other method at every data size (0.692 at 5%, 0.895 at 100%). The features that separate the 30 Bacteria-ID isolates are not the ones that separate the marine strains, so adaptation (fine-tuning) is required. This matches the domain shift seen inside Bacteria-ID itself.

**Does deep learning beat the baselines?** No. Logistic regression on SNV spectra is the best method at every data size and wins clearly at 5% (0.906 vs 0.847). With ~1,000 informative, well-aligned features and few samples, a regularized linear model has the right inductive bias. The ResNet's extra capacity is not needed here. PCA + SVM is weaker than logistic regression at 5% (0.829), probably because there are too few spectra to estimate the principal components reliably.

**Which strains are confused?** At 5% training data:
- **SX-4, SX-5 and SX-7 are the hardest strains.** SX-4 has the lowest F1 for PCA + SVM (0.68) and is near the bottom for the ResNets (0.72–0.73). For logistic regression, SX-7 is lowest (0.82), with SX-5 (0.83) and SX-4 (0.85) close behind. SX-4's errors mostly go to SX-7 and SX-6. This matches the EDA: it is the smallest and noisiest class.
- **SX-5 is confused with SX-2, SX-7 and SX-8.** SX-5/SX-7 was the most correlated pair in the EDA, so that prediction held.
- **SX-8 → SX-1 is the main PCA + SVM error** (21 spectra), again matching a pair predicted by the EDA (r = 0.92).
- **SX-2/SX-3 was predicted but did not happen.** Despite r = 0.82 between their means, they are almost never confused, because SX-3's sharp bands are distinctive.

**Where does pretraining help specifically?** At 5%, comparing scratch with fine-tuned:
- SX-1: 0.818 → 0.923
- SX-8: 0.670 → 0.862
- SX-7: 0.666 → 0.773
- SX-4 (0.723 → 0.728) and SX-5 (0.708 → 0.712): no change

Transfer fixes the confusions between strains with similar overall shape, such as SX-1/SX-8. It does not fix SX-4, whose problem is noise and too few examples.

**What does the network use?** Gradient × input importance of the fine-tuned model, averaged over test spectra, peaks at bands commonly assigned in microbial Raman spectra:
- ~1450 cm⁻¹: CH₂ deformation in lipids and proteins (dominant)
- ~1003: phenylalanine ring breathing
- ~786: nucleic acids
- ~1127: C–C / C–N stretching
- ~1300 and ~1339: CH₂ twisting, adenine/guanine

Per strain, SX-4 relies most on the ~785 cm⁻¹ nucleic-acid region, and SX-2 on a band near 1600 cm⁻¹. The model uses chemically meaningful regions rather than noise or edge artefacts.

## 8. Limitations

- **The marine wavenumber axis is reconstructed**, assumed evenly spaced over 600–1800 cm⁻¹. Peak alignment with Bacteria-ID suggests it is roughly right, but small calibration offsets could reduce the benefit of transfer.
- **There are no isolate or session IDs.** Blocked folds are only a proxy, and generalization to new cultures or new measurement days is untested.
- **Five folds give coarse uncertainty.** The transfer-learning gain is clear at 5–10% but within noise at 25% and above.
- **One architecture and one set of hyperparameters were used for the deep models.** These were not tuned per data size.
- **GPU training is not bit-for-bit reproducible.** Repeated deep-model runs can differ slightly.

## 9. Future work

- Test on spectra from new cultures or new measurement days (true external validation).
- Pretrain with self-supervised objectives such as masked-spectrum reconstruction, which don't depend on the 30 Bacteria-ID labels.
- Try few-shot methods (prototypical networks) and stronger linear models on top of the fine-tuned features.
- Run repeated CV with several seeds to tighten the confidence intervals at small data sizes.

## 10. Reproducibility

Code, folds, per-run results (JSON), logs and figures are in this repository. `./run_all.sh` reproduces everything. See `README.md`.
