# HIHA full-cohort comparison

The analysis used 1,821,725 cells from 108 donors. The 64 training donors contributed 1,095,584 cells, the 22 validation donors contributed 359,183 cells, and the 22 test donors contributed 366,958 cells. All annotation labels occurred in each split. HIHA is an external cohort with a later documented public release. Earlier source-sample availability remains uncertain. [Split coverage](split_label_coverage.csv) · [Pretraining provenance](../pretraining_provenance.md)

| Annotation level | Labels | PCA macro-F1 | scGPT whole-human | scGPT_CP |
|---|---:|---:|---:|---:|
| AIFI_L1 | 9 | **0.9447** | 0.9295 | 0.9295 |
| AIFI_L2 | 29 | **0.8525** | 0.8217 | 0.8072 |
| AIFI_L3 | 71 | **0.6737** | 0.6184 | 0.6010 |

All three resolutions selected 512 PCs using validation macro-F1. The pooled-cell macro-F1 lead over whole-human rose with annotation depth. Paired bootstrap intervals use 2,000 draws over the same 22 test donors.

| Annotation level | PCA minus whole-human | 95% interval |
|---|---:|---:|
| AIFI_L1 | +0.0152 | −0.0013 to +0.0227 |
| AIFI_L2 | +0.0308 | +0.0266 to +0.0350 |
| AIFI_L3 | +0.0553 | +0.0492 to +0.0618 |

At L3, four classes had 100 or fewer test cells. Across those classes, mean F1 was 0.5566 for PCA, 0.5217 for whole-human, and 0.5291 for scGPT_CP. Performance varied by class. For example, all three methods scored above 0.92 on the 19 BaEoMaP cells, while all scored below 0.17 on the 72 activated memory B cells. [All metrics](annotation_resolution_scores.csv) · [L3 rare-class scores](AIFI_L3/rare_classes.csv) · [L3 paired intervals](AIFI_L3/paired_donor_bootstrap.csv)

PCA fit and projection took 8m 55s and peaked at 1.70 GiB host RSS. Each scGPT job took 1h 13m 25s on one A100, with CPU shard assembly adding about five minutes. The final representation files are each about 3.36 GiB. Both vocabularies match 23,325 of the 33,538 raw symbols and 1,888 of the 2,000 selected PCA genes. [Efficiency by representation](efficiency_by_representation.csv) · [Vocabulary coverage](vocabulary_coverage.csv) · [Figures](../../../figures/HIHA/full)

The serial learning-curve array uses the same validation and test donors at each budget. Its summary is produced after all five draws complete. [Job IDs](submitted_jobs.csv)
