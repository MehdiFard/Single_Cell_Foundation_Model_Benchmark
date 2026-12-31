# HIHA fine-tuning final evaluation

This analysis uses the saved AIFI_L3 predictions on 366,958 cells from 22 held-out donors. The classifier protocol and selected checkpoints are those of the original 10-donor experiment.

## Donor-level performance

Macro-F1 and balanced accuracy average over the true labels present within each donor. Paired percentile intervals use 2,000 draws of 22 donors with replacement and seed 2026. The same multiplicities apply to all methods. Each donor has equal weight in the donor-mean estimand. The separate pooled-cell estimand combines donor confusion counts within each draw.

| Fine-tuned probe minus | Metric | Mean difference (pp) | 95% CI (pp) | Donors favoring fine-tuned / comparator / tied |
|---|---|---:|---:|---:|
| PCA | Macro-F1 | +5.18 | +4.12 to +6.12 | 21 / 1 / 0 |
| PCA | Accuracy | +4.38 | +3.25 to +5.58 | 21 / 1 / 0 |
| PCA | Balanced accuracy | +3.07 | +1.96 to +4.09 | 20 / 2 / 0 |
| Frozen scGPT | Macro-F1 | +10.06 | +9.21 to +10.93 | 22 / 0 / 0 |
| Frozen scGPT | Accuracy | +8.81 | +8.43 to +9.21 | 22 / 0 / 0 |
| Frozen scGPT | Balanced accuracy | +6.55 | +5.75 to +7.42 | 22 / 0 / 0 |

Compared with the end-to-end head, the fine-tuned probe gained 1.89 macro-F1 points. The head led by 2.01 balanced accuracy points.

[All pairwise intervals and donor counts](paired_donor_bootstrap.csv) · [Paired differences figure](../../../../../figures/HIHA/fine_tuning/full/final_evaluation/donor_differences.pdf)

## Compute and storage

The classifier had 50,842,183 parameters, all trainable. This includes 50,278,400 encoder and 563,783 head parameters. Training used one NVIDIA A100-SXM4-80GB GPU for 132.73 minutes. The training passes took 17.66–17.68 minutes per epoch and validation took 8.84 minutes per epoch. PyTorch peak allocated and reserved GPU memory were 7.80 and 8.46 GiB. SLURM sampled 8.96 GiB GPU memory and 3.48 GiB host RSS.

The three extraction tasks used one A100 each and finished in 9.22 wall minutes with 22.73 minutes summed across allocations. The extraction timer includes model forward passes, normalization, and output writes. Isolated forward-only and head-only inference times are unavailable.

The selected checkpoint takes 0.57 GiB including optimizer state. All five checkpoints occupy 2.84 GiB. The three fine-tuned embedding files occupy 1.72 GiB. The resource table keeps the reused 10-donor PCA build and the original full-cohort frozen embedding build separate from the three CPU probes.

[Measured stages](resource_stages.csv) · [Per-epoch timing](epoch_resources.csv) · [File sizes](storage.csv) · [SLURM accounting](slurm_accounting.csv)

## Cell-type performance

The fine-tuned probe improved F1 for 60 of 71 classes versus PCA. The rank correlation between true test support and F1 gain was -0.097. Among the 4 classes with at most 100 test cells, the mean gain was +7.61 points. The largest gain was C1Q+ CD16 monocyte (+32.15 points), and the largest decline was ASDC (-10.86 points).

The fine-tuned probe improved F1 for 69 of 71 classes versus Frozen scGPT. The rank correlation between true test support and F1 gain was -0.206. Among the 4 classes with at most 100 test cells, the mean gain was +9.82 points. The largest gain was Naive Vd1 gdT (+30.05 points), and the largest decline was Erythrocyte (-1.89 points).

Proliferating NK cells had 699 true test cells. The fine-tuned embedding probe improved both precision and recall relative to both baselines while calling fewer cells as that class.

| Approach | Precision | Recall | F1 | Predicted cells |
|---|---:|---:|---:|---:|
| PCA | 53.86% | 74.82% | 0.6263 | 971 |
| Frozen scGPT | 50.75% | 76.97% | 0.6117 | 1,060 |
| Fine-tuned scGPT | 74.94% | 83.83% | 0.7914 | 782 |
| Fine-tuned head | 69.00% | 90.13% | 0.7816 | 913 |

[All 71 types](../../../../../figures/HIHA/fine_tuning/full/final_evaluation/all_type_f1.pdf) · [Largest gains and declines](../../../../../figures/HIHA/fine_tuning/full/final_evaluation/largest_f1_changes.pdf) · [Abundance association](../../../../../figures/HIHA/fine_tuning/full/final_evaluation/abundance_and_f1.pdf) · [Class changes](per_type_changes.csv) · [Selected populations](selected_populations.csv)

## Interpretation and limitations

The intervals quantify held-out donor variability conditional on this one fitted training draw and checkpoint. The many class and pairwise comparisons are descriptive. Class support is measured on the test cohort, and several classes have few cells. The abundance correlations are exploratory associations. The proliferating NK analysis uses L3 annotations and cannot attribute changes to a class-weighting intervention. The cached token draws differ between the frozen and fine-tuned representations.
