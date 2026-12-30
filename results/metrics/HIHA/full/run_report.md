# Human Immune Health Atlas benchmark

The benchmark used 1,821,725 labeled cells from 108 donors. The test set contained 366,958 cells from 22 donors.

## Held-out classification

| Level | Representation | Dimensions | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---:|---:|---:|---:|
| AIFI_L1 | PCA | 512 | 0.9447 | 99.51% | 97.88% |
| AIFI_L1 | scGPT whole-human | 512 | 0.9295 | 99.37% | 98.72% |
| AIFI_L1 | scGPT_CP | 512 | 0.9295 | 99.30% | 98.32% |
| AIFI_L2 | PCA | 512 | 0.8525 | 92.00% | 93.48% |
| AIFI_L2 | scGPT whole-human | 512 | 0.8217 | 88.81% | 91.50% |
| AIFI_L2 | scGPT_CP | 512 | 0.8072 | 87.82% | 90.90% |
| AIFI_L3 | PCA | 512 | 0.6737 | 75.97% | 81.02% |
| AIFI_L3 | scGPT whole-human | 512 | 0.6184 | 70.45% | 76.88% |
| AIFI_L3 | scGPT_CP | 512 | 0.6010 | 69.01% | 75.78% |

Each label level selects the PCA dimension and regularization on validation donors. The learning curves hold representation dimension at 512 and refit PCA on each training subset.

[Resolution comparison](../../../figures/HIHA/full/annotation_resolution_comparison.png) · [Learning curves](learning_curve_summary.csv) · [Pretraining provenance](../pretraining_provenance.md)

## Computational efficiency

| Representation | Build minutes | Peak host GiB | Final H5AD GiB | Retained shards GiB |
|---|---:|---:|---:|---:|
| PCA | 8.9 | 1.70 | 3.36 | 0.00 |
| scGPT_CP | 78.3 | 4.65 | 3.36 | 3.32 |
| scGPT whole-human | 78.3 | 4.65 | 3.36 | 3.32 |

[Stage accounting](resource_profile.csv) · [Per-step accounting](resource_steps.csv) · [Efficiency details](efficiency_by_representation.csv)
