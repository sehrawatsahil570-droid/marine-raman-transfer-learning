# Marine Pathogen Identification Using Raman Spectroscopy and Transfer Learning

## Abstract

Pretraining a 1D ResNet on 57,000 Raman spectra of 30 clinical bacteria raised accuracy on 8 marine pathogen strains from 80.1% to 85.7% when only about 5 labelled spectra per strain were available. With the full training set, both methods reach about 99% accuracy: 99.4% with transfer learning and 99.1% from scratch.

The data are 1,138 Raman spectra of 8 strains isolated from *Urechis unicinctus* (Yu et al., 2021). Two methods are compared: a 1D ResNet trained from scratch, and the same network pretrained on Bacteria-ID (Ho et al., 2019) and then fine-tuned. Evaluation uses stratified 5-fold cross-validation, plus a data-efficiency experiment at 5%, 10%, 25%, 50% and 100% of each training fold.

## 1. Objectives

1. Classify Raman spectra of 8 marine strains (SX-1 to SX-8), measured by accuracy and macro F1.
2. Compare a 1D ResNet trained from scratch with the same network using transfer learning from bacterial spectra.
3. Measure how the benefit of pretraining changes as labelled marine data shrinks.
4. Find which strains are confused and which spectral regions the network uses.

## 2. Datasets

| | Marine pathogens (target) | Bacteria-ID (pretraining) |
|---|---|---|
| Source | Yu et al. 2021, *Anal. Chem.* | Ho et al. 2019, *Nat. Commun.* |
| Spectra | 1,138 | 60,000 (reference split) |
| Classes | 8 | 30 |
| Per class | 149 / 150 / 150 / **102** / 137 / 150 / 150 / 150 | 2,000 |
| Range | 600–1800 cm⁻¹ (axis not supplied; assumed evenly spaced) | 382–1792 cm⁻¹ (supplied, stored high to low) |
| Missing values | none | none |

**Exploratory findings** (`notebooks/01_eda.ipynb`):
- **SX-4 is the problem class:** it is the smallest and the noisiest.
- **Some strains look alike:** SX-5/SX-7 (r = 0.96) and SX-1/SX-8 (r = 0.92) have the most similar class-average spectra.
- **The datasets line up:** both share the ~1003 cm⁻¹ (phenylalanine) and ~1450 cm⁻¹ (CH₂) peaks at the same positions.

## 3. Preprocessing

1. **Common grid.** Both datasets are interpolated onto 1,000 evenly spaced points over 600–1790 cm⁻¹, after flipping the Bacteria-ID axis to ascending order.
2. **SNV.** Each spectrum is centred and scaled by its own mean and standard deviation.
3. **Augmentation** (training batches only):
   - intensity scaling (0.9–1.1)
   - shifts of ±3 points
   - a sloped baseline
   - Gaussian noise (σ up to 0.05)

## 4. Evaluation protocol

- **Folds.** Stratified 5-fold cross-validation with seed 42, saved in `outputs/folds.json` and shared by both methods.
- **Validation.** Early stopping uses a stratified 15% validation slice of the training folds. The test fold is used only for the final score.
- **Metrics.** Accuracy and macro F1, reported as mean ± std over folds. Confusion matrices are summed over folds.
- **Data efficiency.** Each training fold is reduced to 5–100% by stratified, fold-seeded sampling, so both methods get identical subsets. The test fold is never reduced.
- **Leakage check.** Neighbouring rows of the marine CSV are unusually similar: 22.1% of spectra have their nearest neighbour within 2 rows, against ~2.8% if the order were random. Blocked folds keep each class's consecutive rows together. Simple PCA + SVM and logistic-regression probes score the same on blocked and random folds (macro F1 0.996), so the results are not inflated by near-duplicates.

## 5. Methods

**1D ResNet** (both methods; 406k parameters):
- a stem convolution (kernel 7, 32 channels)
- 5 residual blocks (32, 64, 64, 128, 128 channels; four with stride 2)
- global average pooling
- dropout 0.3, then a linear head

Training uses AdamW, label smoothing 0.05, reduce-on-plateau and early stopping.

**Method 1: from scratch.** Random initial weights and an 8-class head. Learning rate 1e-3, patience 25.

**Method 2: transfer learning.**
1. Pretrain with a 30-class head on 57,000 Bacteria-ID reference spectra, holding out 5% for early stopping. This reached 93.6% held-out accuracy at the best epoch (33 of 39), after 38 minutes on an Apple-silicon GPU.
2. Replace the head with a new 8-class head.
3. Stage 1: train only the head, with the backbone frozen (learning rate 1e-3).
4. Stage 2: unfreeze all layers and fine-tune (learning rate 1e-4).

The Bacteria-ID "finetune" and "test" splits were measured under different conditions. The pretrained model scores only 47.8% on the test split, so the held-out reference spectra, not these splits, are used for early stopping.

## 6. Results

**Accuracy**

| Method | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| ResNet from scratch | 0.801 ± 0.022 | 0.882 ± 0.025 | 0.963 ± 0.009 | 0.980 ± 0.008 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.857 ± 0.016 | 0.923 ± 0.021 | 0.964 ± 0.011 | 0.976 ± 0.010 | 0.994 ± 0.004 |

**Macro F1**

| Method | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| ResNet from scratch | 0.796 ± 0.016 | 0.878 ± 0.025 | 0.962 ± 0.009 | 0.979 ± 0.009 | 0.991 ± 0.007 |
| ResNet with transfer learning | 0.847 ± 0.017 | 0.917 ± 0.021 | 0.962 ± 0.012 | 0.975 ± 0.010 | 0.994 ± 0.004 |

Random guessing gives 12.7% accuracy. With full data, there are 10 errors from scratch and 7 with transfer, out of 1,138 predictions. With the backbone frozen (stage 1 alone), macro F1 is 0.692 at 5% and 0.895 at 100%.

## 7. Analysis

**Does pretraining help?** Yes, when labelled data is scarce. Accuracy gains are +5.6 points at 5% and +4.1 at 10%. From 25% upward the two methods are within one standard deviation. Fine-tuning is required: the frozen bacterial features alone do worse than training from scratch.

**Per-strain F1 at 5%** (scratch → transfer):

| Strain | Scratch | Transfer |
|---|---|---|
| SX-1 | 0.818 | 0.923 |
| SX-2 | 0.944 | 0.925 |
| SX-3 | 0.983 | 0.993 |
| SX-4 | 0.723 | 0.728 |
| SX-5 | 0.708 | 0.712 |
| SX-6 | 0.852 | 0.862 |
| SX-7 | 0.666 | 0.773 |
| SX-8 | 0.670 | 0.862 |

The gain is concentrated in look-alike strains. SX-1/SX-8 mix-ups fall from 29 to 7, and SX-7/SX-8 from 44 to 14. SX-4 (noisy, fewest spectra) and SX-5 are not helped, and SX-5/SX-7, the most correlated pair, stays confused under both methods.

**What the network uses.** Gradient × input importance of the transfer model peaks at bands commonly assigned to:
- CH₂ deformation (~1451 cm⁻¹)
- phenylalanine (~1003 cm⁻¹)
- nucleic acids (~786 cm⁻¹)
- C–C/C–N stretching (~1127 cm⁻¹)
- CH₂ twisting and adenine/guanine (~1303 and ~1339 cm⁻¹)

## 8. Limitations

- **The marine wavenumber axis is reconstructed**, not calibrated.
- **There are no isolate or session IDs.** The blocked-fold check is only a proxy.
- **Five folds give coarse uncertainty.** The transfer gain is clear only at 5–10% of the data.
- **Deep learning is not strictly needed at full data.** The PCA + SVM probe in the leakage check reached 99.6% accuracy.
- **One architecture and one set of hyperparameters were used.** GPU training is not bit-for-bit deterministic.

## 9. Future work

- Test on spectra from new cultures or measurement days.
- Pretrain with self-supervised objectives such as masked-spectrum reconstruction.
- Try few-shot methods.
- Repeat CV with several seeds.
- Handle SX-4 with class weighting or more data.

## 10. Reproducibility

`./run_all.sh` reproduces every result. See `README.md`.
