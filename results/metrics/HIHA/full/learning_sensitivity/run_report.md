# HIHA learning-curve sensitivity

This exploratory analysis uses the first existing 10-donor draw and all 64 original training donors. The validation and test sets are held fixed. Only validation macro-F1 selects C. The sample-size-adjusted grid uses the 10-donor count as its reference. The stronger grids add reference values 0.0001 and 0.001. Every distinct selected model is also fit from a cold start at tolerance 1e-6 with a 4,000-iteration limit. The cold repeats use the same validation-selected C.

## Change in test macro-F1 from 10 to 64 training donors

| Level | Representation | Class weights | Grid | Warm fit | Cold repeat |
|---|---|---|---|---:|---:|
| AIFI_L1 | PCA | balanced | Extended adjusted | -1.21 pp | -1.03 pp |
| AIFI_L1 | PCA | balanced | Sample-size adjusted | -1.21 pp | -1.03 pp |
| AIFI_L1 | PCA | balanced | Extended fixed | -1.21 pp | -1.07 pp |
| AIFI_L1 | PCA | balanced | Original fixed | -1.21 pp | -1.07 pp |
| AIFI_L1 | PCA | unweighted | Extended adjusted | +0.63 pp | +1.23 pp |
| AIFI_L1 | PCA | unweighted | Sample-size adjusted | +0.63 pp | +1.23 pp |
| AIFI_L1 | PCA | unweighted | Extended fixed | +0.61 pp | +1.24 pp |
| AIFI_L1 | PCA | unweighted | Original fixed | +0.61 pp | +1.24 pp |
| AIFI_L1 | scGPT whole-human | balanced | Extended adjusted | -0.95 pp | -0.38 pp |
| AIFI_L1 | scGPT whole-human | balanced | Sample-size adjusted | -0.95 pp | -0.38 pp |
| AIFI_L1 | scGPT whole-human | balanced | Extended fixed | -0.95 pp | -0.47 pp |
| AIFI_L1 | scGPT whole-human | balanced | Original fixed | -0.95 pp | -0.47 pp |
| AIFI_L1 | scGPT whole-human | unweighted | Extended adjusted | -0.02 pp | +0.39 pp |
| AIFI_L1 | scGPT whole-human | unweighted | Sample-size adjusted | -0.02 pp | +0.39 pp |
| AIFI_L1 | scGPT whole-human | unweighted | Extended fixed | -0.02 pp | +0.36 pp |
| AIFI_L1 | scGPT whole-human | unweighted | Original fixed | -0.02 pp | +0.36 pp |
| AIFI_L2 | PCA | balanced | Extended adjusted | -1.32 pp | -1.11 pp |
| AIFI_L2 | PCA | balanced | Sample-size adjusted | -1.32 pp | -1.11 pp |
| AIFI_L2 | PCA | balanced | Extended fixed | -1.30 pp | -1.03 pp |
| AIFI_L2 | PCA | balanced | Original fixed | -1.30 pp | -1.03 pp |
| AIFI_L2 | PCA | unweighted | Extended adjusted | +2.34 pp | +2.34 pp |
| AIFI_L2 | PCA | unweighted | Sample-size adjusted | +2.34 pp | +2.34 pp |
| AIFI_L2 | PCA | unweighted | Extended fixed | +2.32 pp | +2.39 pp |
| AIFI_L2 | PCA | unweighted | Original fixed | +2.32 pp | +2.39 pp |
| AIFI_L2 | scGPT whole-human | balanced | Extended adjusted | -0.65 pp | -0.66 pp |
| AIFI_L2 | scGPT whole-human | balanced | Sample-size adjusted | -0.65 pp | -0.66 pp |
| AIFI_L2 | scGPT whole-human | balanced | Extended fixed | -0.65 pp | -0.73 pp |
| AIFI_L2 | scGPT whole-human | balanced | Original fixed | -0.65 pp | -0.73 pp |
| AIFI_L2 | scGPT whole-human | unweighted | Extended adjusted | +2.11 pp | +2.35 pp |
| AIFI_L2 | scGPT whole-human | unweighted | Sample-size adjusted | +2.11 pp | +2.35 pp |
| AIFI_L2 | scGPT whole-human | unweighted | Extended fixed | +2.11 pp | +2.24 pp |
| AIFI_L2 | scGPT whole-human | unweighted | Original fixed | +2.11 pp | +2.24 pp |

## Optimization and reproducibility

The recreated benchmark differs from its saved test macro-F1 by at most 0.000000. At a fixed selected C, the largest absolute difference between warm and cold test macro-F1 is 0.011726. Cold repeats met the recorded convergence criterion in 18 of 24 distinct checks.

[Budget changes](budget_deltas.csv) · [Per-class changes](per_class_budget_deltas.csv) · [Optimization checks](optimization.csv) · [Validation trials](trials.csv) · [Benchmark reproduction](benchmark_reproduction.csv)
