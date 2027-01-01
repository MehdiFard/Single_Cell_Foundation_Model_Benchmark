# Benchmarking and Fine-Tuning Single-Cell Foundation Models

This project evaluates whether a pretrained single-cell foundation model improves immune cell-type classification over a conventional PCA baseline. It compares [scGPT](https://www.nature.com/articles/s41592-024-02201-0) (single-cell Generative Pretrained Transformer) with PCA on about 3 million human blood cells from two cohorts, OneK1K and the Human Immune Health Atlas (HIHA). Test donors were excluded from all downstream model fitting, fine-tuning and model selection. This does not guarantee their absence from scGPT's original pretraining corpus (see [Limitations](#limitations)).

**Although optimized PCA generally outperformed frozen scGPT representations across the two cohorts, supervised fine-tuning on only 10 donors substantially improved scGPT's predictive performance, enabling it to surpass PCA in classifying 71 immune cell types.**

## Main findings

1. **Optimized PCA generally outperformed frozen scGPT in both cohorts.** Pooled macro-F1 was 0.842 vs 0.818 for the better checkpoint on OneK1K. PCA also led at HIHA levels L2 and L3, while the L1 comparison was inconclusive.
2. **The gap widened with annotation detail.** On HIHA, PCA's lead in pooled macro-F1 increased from 1.5 percentage points (pp) with 9 cell types to 5.5 pp with 71.
3. **Preprocessing and class weighting substantially influenced performance.** A 1% gene detection threshold raised PCA macro-F1 from 0.803 to 0.820 in a 200-donor analysis. On HIHA L2, removing class weights changed the effect of adding training donors from −1.30 to +2.32 pp for PCA.
4. **Supervised fine-tuning enabled scGPT to outperform PCA.** With 71 cell types and 10 training donors, pooled macro-F1 was 0.712 for fine-tuned scGPT embeddings, 0.660 for PCA and 0.609 for frozen scGPT.
5. **PCA required substantially less compute.** Building the HIHA representation took about 9 minutes on CPU, compared with 78 minutes per frozen scGPT checkpoint, mostly on an A100 GPU.

## Study design

| | OneK1K | HIHA |
|---|---:|---:|
| Labeled cells | 1,213,834 | 1,821,725 |
| Donors | 981 | 108 |
| Train / validation / test donors | 491 / 245 / 245 | 64 / 22 / 22 |
| Cell types | 14 | 9, 29 or 71 (levels L1, L2, L3) |

Three 512-dimensional representations were compared:

- **PCA:** fitted on training donors only, using 2,000 highly variable genes selected from those detected in at least 1% of training cells
- **scGPT whole-human:** embeddings from the general human checkpoint, with frozen weights
- **scGPT_CP:** embeddings from the continually pretrained checkpoint, with frozen weights

**Classification.** A class-balanced logistic regression was trained on each representation. Regularization was selected by macro-F1 on the validation donors.

**Evaluation.** The primary metric is macro-F1, which weights all cell types equally regardless of abundance. It is reported in two forms:

- **Pooled-cell macro-F1** is computed once from all test cells combined. It is the default in this README.
- **Donor-averaged macro-F1** is computed within each test donor, over the cell types present in that donor, and then averaged with equal weight per donor.

**Uncertainty.** The 95% confidence intervals (CIs) come from 2,000 paired bootstrap resamples of the test donors. They quantify test-donor variability conditional on the fitted models, not variability between independent training runs.

**Learning curves.** Classifiers were retrained on five random draws of donors at each training size. Gene selection and PCA were refitted for every draw, and the validation and test donors were held fixed.

## Results

### Frozen scGPT vs PCA

| Dataset | Cell types | PCA | scGPT whole-human | scGPT_CP |
|---|---:|---:|---:|---:|
| OneK1K | 14 | **0.842** | 0.818 | 0.810 |
| HIHA L1 | 9 | **0.945** | 0.929 | 0.929 |
| HIHA L2 | 29 | **0.853** | 0.822 | 0.807 |
| HIHA L3 | 71 | **0.674** | 0.618 | 0.601 |

*Pooled-cell test macro-F1. Higher is better.*

PCA's lead over scGPT whole-human, in percentage points with 95% CIs, was:

| Dataset | Pooled-cell macro-F1 | Donor-averaged macro-F1 |
|---|---:|---:|
| OneK1K | +2.3 (2.1 to 2.5) | +2.6 (2.3 to 2.8) |
| HIHA L1 | +1.5 (−0.1 to 2.3) | −0.8 (−2.3 to 0.5) |
| HIHA L2 | +3.1 (2.7 to 3.5) | +3.2 (2.7 to 3.7) |
| HIHA L3 | +5.5 (4.9 to 6.2) | +5.6 (4.9 to 6.3) |

At HIHA L1, both intervals include zero and the direction depends on the aggregation method, so neither method was clearly better.

![Macro-F1 on HIHA at three levels of label detail](results/figures/HIHA/full_frozen/annotation_resolution_comparison.png)

Frozen scGPT showed no advantage at the smaller donor budgets evaluated. On OneK1K, PCA had the higher mean pooled macro-F1 at every budget, from 10 donors (0.814 vs 0.802 for whole-human) to all 491 (0.842 vs 0.818). Budgets below 10 donors were not tested. See the [OneK1K learning curve](results/figures/onek1k/full/donor_learning_curve.png).

### Effect of the number of principal components

PCA was evaluated with 25, 50, 100, 256 and 512 components, all taken from the same fit. Test macro-F1 increased at every step in both cohorts and at all three HIHA levels, and 512 components were selected on the validation donors in every case.

With 71 cell types, macro-F1 rose from 0.557 with 25 components to 0.674 with 512. PCA exceeded both frozen scGPT checkpoints from 100 components onward on OneK1K and HIHA L3, and from 256 onward on HIHA L1 and L2. The comparison is therefore sensitive to PCA dimensionality: a baseline limited to 50 components would have favored frozen scGPT whole-human on every task. See the comparisons for [OneK1K](results/figures/onek1k/full/pca_checkpoint_comparison.png) and [HIHA L3](results/figures/HIHA/full_frozen/AIFI_L3/pca_checkpoint_comparison.png).

### Sensitivity to preprocessing and class weighting

**Gene filtering and standardization.** In the OneK1K 200-donor analysis, restricting gene selection to genes detected in at least 1% of training cells raised PCA macro-F1 from 0.803 to 0.820. Without the filter, scGPT whole-human scored slightly higher than PCA (0.812), although the 95% CI for the difference included zero. Standardizing genes to unit variance lowered macro-F1 in every matched comparison, by 2.8 to 2.9 pp. See the [configuration scores](results/metrics/onek1k/benchmark_200_donors/pca_hvg_sensitivity/configuration_scores.csv).

**Class weighting.** On HIHA L1 and L2, macro-F1 unexpectedly declined as training donors were added, even though balanced accuracy generally improved. For PCA at L2, mean macro-F1 fell from 0.868 with 10 donors to 0.853 with 64, while balanced accuracy rose from 91.9% to 93.5%. A follow-up analysis refitted the classifiers with and without class weights:

| HIHA L2 representation | Balanced weights | Unweighted |
|---|---:|---:|
| PCA | −1.30 pp | +2.32 pp |
| Frozen scGPT | −0.65 pp | +2.11 pp |

*Change in pooled test macro-F1 from 10 to 64 training donors, in one predetermined 10-donor draw. Frozen scGPT is the whole-human checkpoint.*

Among the factors tested in this draw, class weighting was the strongest explanation. Extending the regularization grid or scaling regularization with sample size did not remove the decline.

![Effect of class weighting on HIHA L2 macro-F1 and on precision and recall for proliferating NK cells](results/figures/HIHA/full_frozen/learning_sensitivity/class_weighting_effect.png)

*Class-weighting sensitivity at HIHA L2, comparing one predetermined 10-donor training draw with the full 64-donor training set, using fixed validation and test donors. (A, B) Pooled test macro-F1 for PCA and frozen scGPT whole-human. Changes are calculated from unrounded values. (C) Precision and recall for proliferating NK cells, with arrows pointing from 10 to 64 donors.*

The decline reflects a precision-recall trade-off in rare populations. With balanced weights, PCA recall for proliferating NK cells rose from 76.1% to 86.7% between 10 and 64 donors, but precision fell from 52.3% to 26.8%. Balanced accuracy rewards the added recall, whereas F1 also penalizes the false positives. At L2, removing class weights also increased PCA macro-F1 from 0.853 to 0.903 with 64 training donors, although balanced accuracy decreased from 93.5% to 89.4%. PCA remained ahead of frozen scGPT under both weighting schemes. This is an exploratory result and does not show that unweighted classification is universally preferable, so balanced weighting remains the primary benchmark protocol. See the [sensitivity report](results/metrics/HIHA/full_frozen/learning_sensitivity/run_report.md).

### Supervised fine-tuning

The whole-human checkpoint was fine-tuned end to end on 10 HIHA donors (174,141 cells) with the 71 L3 labels. All 50.8 million model parameters were trainable, using a class-weighted loss for up to five epochs. The final checkpoint was selected by validation macro-F1. PCA and frozen scGPT were evaluated using the same 10 training donors.

The fine-tuned model was assessed in two ways: with a logistic regression probe on its embeddings, matching the protocol for PCA and frozen scGPT, and with its own end-to-end classification head.

| Method | Pooled macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| PCA | 0.660 | 75.5% | 73.7% |
| Frozen scGPT | 0.609 | 71.0% | 69.4% |
| Fine-tuned scGPT, embedding probe | **0.712** | **79.9%** | 76.6% |
| Fine-tuned scGPT, end-to-end head | 0.692 | 75.4% | **78.6%** |

The probe had the higher macro-F1 and accuracy, and the head had the higher balanced accuracy. The results below refer to the embedding probe.

**The improvement was consistent across donors.** Fine-tuned embeddings outperformed PCA in 21 of 22 test donors and frozen scGPT in all 22.

| Fine-tuned embedding probe vs | Pooled-cell gain, pp (95% CI) | Donor-averaged gain, pp (95% CI) |
|---|---:|---:|
| PCA | +5.2 (4.4 to 6.0) | +5.2 (4.1 to 6.1) |
| Frozen scGPT | +10.3 (9.7 to 11.0) | +10.1 (9.2 to 10.9) |

The pooled macro-F1 (0.712) also exceeded that of PCA trained on all 64 donors (0.674).

Of the 366,958 test cells, the fine-tuned embeddings correctly classified 293,108, compared with 260,700 for frozen scGPT and 276,936 for PCA. This corresponds to 32,408 more correct classifications than frozen scGPT and 16,172 more than PCA.

![Per-donor gains from fine-tuning](results/figures/HIHA/fine_tuning/full/final_evaluation/donor_differences.png)

*Each point is one test donor. Diamonds and bars show donor-averaged differences with 95% CIs.*

**Gains varied by cell type.** Compared with PCA, pooled F1 improved for 60 of 71 cell types. The largest gain was in C1Q+ CD16 monocytes (+32.1 points), and the largest decline was in ASDCs (−10.9 points), a rare population with 108 test cells.

![Largest changes in F1 by cell type after fine-tuning](results/figures/HIHA/fine_tuning/full/final_evaluation/largest_f1_changes.png)

*Numbers in parentheses are test cells per type.*

Proliferating NK cells (699 test cells) illustrate the improvement. Compared with PCA, precision increased from 53.9% to 74.9% and recall from 74.8% to 83.8%, indicating fewer false positives and fewer missed cells.

### Computational cost

| Dataset | Representation | Build time | Hardware |
|---|---|---:|---|
| OneK1K | PCA | 5 min | CPU |
| OneK1K | Frozen scGPT, per checkpoint | 52 min | A100 GPU, then CPU assembly |
| HIHA | PCA | 9 min | CPU |
| HIHA | Frozen scGPT, per checkpoint | 78 min | A100 GPU, then CPU assembly |

Times cover building the representation and exclude classifier training. Fine-tuning on the 10 HIHA donors took a further 2 h 13 min on one A100, with peak allocated GPU memory of 7.8 GiB.

Detailed results are available in the reports for [OneK1K](results/metrics/onek1k/full/run_report.md), [HIHA](results/metrics/HIHA/full_frozen/main_report.md) and [fine-tuning](results/metrics/HIHA/fine_tuning/full/final_evaluation/final_report.md).

## Limitations

- **Fine-tuning was evaluated in a single run**, using one set of 10 donors, one checkpoint and one annotation level. Variability between training runs was not measured.
- **The contribution of pretraining was not isolated.** Without a randomly initialized Transformer control, the fine-tuning advantage cannot be attributed to pretraining itself.
- **Potential overlap between OneK1K and scGPT's pretraining data.** OneK1K is available in the CELLxGENE Census release cited by the scGPT paper, but its inclusion in the pretraining corpus is not confirmed. The OneK1K results should therefore not be read as performance on data known to be unseen by scGPT. See the [provenance notes](results/metrics/HIHA/pretraining_provenance.md).
- **HIHA independence is unverified.** The atlas was released publicly after scGPT was trained, but overlap at the donor or source-sample level cannot be excluded. See the [provenance notes](results/metrics/HIHA/pretraining_provenance.md).
- **Class weighting was examined in one donor draw** at L1 and L2 only. The main benchmark uses balanced weights throughout.
- **The scope is limited** to blood immune cells, one model family and one task. The findings may not generalize to other tissues or applications.

## Reproducing the analysis

The analysis requires Linux, conda and, for the scGPT steps, an NVIDIA GPU. The Snakemake workflow can submit its jobs to SLURM.

```bash
# Create the analysis and workflow environments
conda env create --file envs/environment.yaml
conda env create --file workflow/envs/snakemake.yaml

# Download and verify the scGPT checkpoints
python scripts/shared/stage_scgpt_checkpoint.py --checkpoint whole-human
python scripts/shared/stage_scgpt_checkpoint.py --checkpoint cp

# Preview the HIHA run; remove --dry-run to submit it
conda activate scfm-snakemake
snakemake all --profile profiles/slurm --dry-run \
  --config dataset=HIHA mode=full run_name=hiha_v1
```

Data is not included in the repository. Download [OneK1K](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196735) and [HIHA](https://support.allenimmunology.org/aifi/resources/imm-health-atlas/downloads/scrna/), then set the file paths in [config/onek1k.yaml](config/onek1k.yaml) and [config/hiha.yaml](config/hiha.yaml).

The [workflow guide](workflow/docs/commands.md) covers cluster settings, the OneK1K split file and running individual stages. The reported benchmark results came from the original scripts. The Snakemake version has completed small test runs, but the full-size runs have only been checked with dry runs.

## References

1. Cui H, Wang C, Maan H, et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* 21, 1470–1480 (2024). [doi:10.1038/s41592-024-02201-0](https://doi.org/10.1038/s41592-024-02201-0)
2. Yazar S, Alquicira-Hernandez J, Wing K, et al. Single-cell eQTL mapping identifies cell type–specific genetic control of autoimmune disease. *Science* 376, eabf3041 (2022). [doi:10.1126/science.abf3041](https://doi.org/10.1126/science.abf3041)
3. Gong Q, Sharma M, Glass MC, et al. Multi-omic profiling reveals age-related immune dynamics in healthy adults. *Nature* 648, 696–706 (2025). [doi:10.1038/s41586-025-09686-5](https://doi.org/10.1038/s41586-025-09686-5)

## Author

Mehdi Esmaeili-Fard (mehdi.esmaeilifard@gmail.com).

## License

Code is released under the [MIT License](LICENSE). The datasets and scGPT checkpoints have their own terms.
