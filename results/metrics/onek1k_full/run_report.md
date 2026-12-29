# OneK1K full-cohort benchmark

The benchmark used 1,213,834 labeled cells from 981 donors. The train, validation, and test splits contained 491, 245, and 245 donors, respectively. All 14 cell types were scored on the held-out test donors.

## Primary held-out comparison

| Representation | Macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| PCA | 0.8415 | 85.01% | 91.95% |
| scGPT whole-human | 0.8183 | 83.18% | 90.53% |
| scGPT_CP | 0.8102 | 82.62% | 90.05% |

The secondary PCA sweep selected 512 PCs by validation macro-F1. The primary comparison fixes the representation size at 512 dimensions.

[Classifier scores](classifier_scores.csv) · [Per-class scores](per_class_scores.csv) · [Paired donor-bootstrap intervals](paired_macro_f1.csv)

## Training-donor learning curve

| Training donors | PCA | scGPT whole-human | scGPT_CP |
|---:|---:|---:|---:|
| 10 | 0.8136 | 0.8015 | 0.7957 |
| 25 | 0.8208 | 0.8084 | 0.8025 |
| 50 | 0.8278 | 0.8125 | 0.8059 |
| 100 | 0.8355 | 0.8157 | 0.8085 |
| 491 | 0.8415 | 0.8183 | 0.8102 |

[Learning-curve scores](learning_curve/summary.csv) · [Figures](../../figures/onek1k_full)

## Resource use

| Stage | Job wall time in minutes | Peak task RSS in GiB |
|---|---:|---:|
| counts | 1.4 | 0.91 |
| cp | 49.0 | 5.44 |
| whole | 49.0 | 5.46 |
| assemble | 3.2 | 1.09 |
| probe pca | 14.7 | 6.67 |
| probe cp | 34.2 | 4.53 |
| probe whole | 36.5 | 4.53 |
| summary | 1.2 | 1.25 |
| plots | 0.2 | 0.74 |
| umap | 3.5 | 2.03 |
| learning | 212.0 | 5.39 |
| learning summary | 0.1 | 0.32 |
| pca | 5.0 | 10.56 |
| assemble cp | 3.2 | 1.09 |

Array job wall times are summed across serial tasks. [Stage accounting](resource_profile_full.csv) · [Step accounting](resource_steps_full.csv) · [50,000-cell pilot](resource_profile_50k_pilot.csv)
