# Step 7: Confusion matrices and cross-dataset analysis

All numbers are test-set results, averaged over seeds (5 for the small CNN, 3 for the large ResNet), using plain argmax predictions. Confusion matrices add up the predictions from all seeds. Each row is normalised, so the diagonal is per-class sensitivity, and raw counts appear in brackets. To regenerate everything, run `python -m src.analysis`. The underlying numbers are in `results/analysis.json`.

Figures:
- `reports/figures/cm_task_b_lite.png`, `cm_task_b_ref.png`: Task B, every train/test combination
- `reports/figures/cm_task_a.png`: Task A
- `reports/figures/cross_dataset_gap.png`: per-class F1 within vs across datasets, with AUROC labels

---

## 1. Within- vs cross-dataset performance (Task B, macro-F1)

| Model | Train | Test on MIT-BIH | Test on PTB-XL |
|---|---|---|---|
| Small CNN | MIT-BIH | 0.423 *(within)* | 0.464 *(cross)* |
| Small CNN | PTB-XL | 0.715 *(cross)* | 0.761 *(within)* |
| Small CNN | Both | 0.721 | 0.770 |
| Large ResNet | MIT-BIH | 0.403 *(within)* | 0.374 *(cross)* |
| Large ResNet | PTB-XL | 0.773 *(cross)* | 0.792 *(within)* |
| Large ResNet | Both | 0.775 | 0.787 |

**The drop depends on which way the model moves:**
- **PTB-XL → MIT-BIH: small drop.** The small CNN goes from 0.761 to 0.715 (−0.05) and the large ResNet from 0.792 to 0.773 (−0.02).
- **MIT-BIH → PTB-XL: fails.** Models trained on MIT-BIH perform poorly even on MIT-BIH's own test set: 0.42 for the small CNN and 0.40 for the large ResNet.

Surprisingly, a model trained on PTB-XL scores better on MIT-BIH (0.715) than a model trained on MIT-BIH does (0.423). So the main obstacle isn't a mismatch between the two datasets. It's that MIT-BIH has too few patients to learn from.

## 2. Why: patient diversity, not physiology

Number of distinct patients per class in the training set (non-overlapping 10 s windows):

| Class | MIT-BIH train | PTB-XL train |
|---|---|---|
| SINUS | 16 | 12,677 |
| AF | **1** | 1,023 |
| VE | 11 | 680 |
| SVE | 7 | 259 |

The physiology looks the same in both datasets. Median heart rate and RR variability (coefficient of variation) per class match closely:

| Class | Heart rate, MIT-BIH / PTB-XL (bpm) | RR variability, MIT-BIH / PTB-XL |
|---|---|---|
| SINUS | 70 / 71 | 0.030 / 0.028 |
| AF | 86 / 88 | 0.21 / 0.20 |
| VE | 83 / 78 | 0.18 / 0.20 |
| SVE | 74 / 76 | 0.14 / 0.16 |

So the rhythm signal the models need is consistent across the two datasets. What differs is how many patients each class is learned from. A model trained on MIT-BIH learns AF from **one patient**, record 203, whose AF also contains many multiform PVCs.

The confusion matrices show the result. The MIT-BIH-trained small CNN labels **70% of AF windows and 75% of SVE windows as VE**. It has effectively learned "irregular rhythm = VE".

## 3. AUROC vs F1: what kind of error is it?

AUROC measures whether the model *ranks* examples correctly. F1 also depends on where the decision threshold sits. Comparing them separates two causes:

| Case | Per-class AUROC | Per-class F1 | Interpretation |
|---|---|---|---|
| Small CNN, PTB-XL → MIT-BIH | 0.88–0.99 | AF 0.79, VE 0.79, SVE 0.31 | **The ranking transfers.** Lost F1 comes mostly from thresholds and different class proportions |
| Small CNN, MIT-BIH → PTB-XL | AF 0.82, SVE 0.79 | AF 0.25, SVE 0.20 | **The features don't transfer.** The model never learned AF properly |
| Small CNN, MIT-BIH → MIT-BIH | AF **0.64** | AF 0.10 | Close to chance (0.5) even on its own dataset: one training patient isn't enough |

Class proportions differ a lot between the test sets. MIT-BIH test windows are 15% AF, 17% VE and 7% SVE; PTB-XL test windows are 8% AF, 4% VE and 1.7% SVE. Proportions affect precision and the best threshold, which is why thresholds tuned on one dataset fit the other imperfectly.

## 4. Main cross-dataset error: SVE predicted as AF

When a PTB-XL-trained model is tested on MIT-BIH, **56% of SVE windows are predicted as AF** (50% when trained on both datasets). Frequent premature atrial beats make the rhythm irregular, and in a single 10 s lead that irregularity looks like AF. Within PTB-XL, the main SVE error is different: SVE predicted as SINUS (22%). A single premature beat in an otherwise regular strip is easy to miss.

SVE windows in the MIT-BIH test set have *frequent* ectopy: a median of 7 premature atrial beats per 10 s, and 75% have 3 or more. PTB-XL only marks that PACs are present, not how many, but its main within-dataset error (SVE predicted as SINUS) suggests many of its SVE records have only a few PACs. The same label likely covers a different mix of cases in each dataset, which would make this partly a label-definition mismatch rather than a modelling failure.

## 5. Training on both datasets

Training on both datasets is never worse than the best single source:
- Small CNN: 0.721 on MIT-BIH (vs 0.715 from PTB-XL alone) and 0.770 on PTB-XL (vs 0.761).
- Large ResNet: within noise of the PTB-XL-only model.

The MIT-BIH windows add little on top of PTB-XL's diversity, but they don't hurt.

## 6. Smaller vs larger model across datasets

The large ResNet loses less when moved to the other dataset: −0.02 PTB-XL → MIT-BIH, compared with −0.05 for the small CNN. It also has higher cross-dataset AUROC (AF 1.00 vs 0.99, SVE 0.96 vs 0.88). Extra capacity helps generalisation **when there is enough training data**. With MIT-BIH alone it hurts: the ResNet scores 0.37 on PTB-XL vs 0.46 for the small CNN, because it overfits the 17 patients.

---

## 7. Task A (beats, MIT-BIH DS1 → DS2)

| Class | Small CNN F1 / AUROC | Large ResNet F1 / AUROC | Main error |
|---|---|---|---|
| N | 0.93 / 0.90 | 0.92 / 0.84 | 7% of N beats predicted as F (small CNN) |
| S | 0.14 / 0.70 | 0.14 / 0.65 | S predicted as V (54%, small CNN) or N (66%, ResNet) |
| V | 0.73 / 0.98 | 0.75 / 0.99 | V ranking is excellent; F1 is limited by false positives |
| F | 0.00 / 0.39 | 0.00 / 0.41 | 95% predicted as N. AUROC is below chance |

- **One record decides the S-beat result.** Record 232 contains 75% of the test set's S beats (1,381 of 1,836), and the small CNN gets only 12 of them right. In other records S detection works reasonably: 153 of 209 correct in record 222, and all 33 in record 100. Record 232 has sinus bradycardia with long pauses, so its premature beats don't look premature relative to the local average RR interval. A single unusual patient can sink inter-patient S metrics on MIT-BIH, and this should be stated in the report.
- **F beats don't generalise.** Most training F beats come from one record (208). Test F beats look so different that the model ranks them *below* normal beats (AUROC about 0.4). Meanwhile normal beats in records 233, 210 and 221 get wrongly called F.
- **V beats are fine in principle** (AUROC 0.98–0.99). The F1 of about 0.73 comes from S beats and some N beats predicted as V, which lowers precision.

## 8. Takeaways for the report

1. **Patient diversity matters more than dataset identity.** A model trained on about 15,000 PTB-XL patients transfers to MIT-BIH with a small loss. A model trained on 17 MIT-BIH patients fails on both datasets.
2. **Where transfer works, most of the remaining loss is calibration, not features.** AUROC stays at 0.96–0.99 while F1 drops. Recalibrating on a small amount of target-device data would be a cheap fix.
3. **SVE probably means different things in each dataset.** In MIT-BIH it means frequent PACs (median 7 per window); in PTB-XL, PAC count is unrecorded and likely lower. This mismatch probably limits SVE scores across datasets.
4. **MIT-BIH beat-level S and F results depend on single records (232 and 208).** Report per-record breakdowns or medians alongside pooled scores.
5. **The larger model transfers better given enough data, and overfits worse without it.** The small CNN's cost is about −0.03 within a dataset and about −0.06 across datasets. That is the gap distillation (planned improvement) aims to close.
