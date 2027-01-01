# Workflow implementation and validation

The [Snakefile](../../Snakefile) joins nine [rule modules](../rules). It runs the existing Python entry points in the pinned analysis environment. The workflow owns a separate output tree for each run, dataset, and mode. Historical data products, checkpoints, SLURM scripts, and results are available in their existing directories. See the [run commands](commands.md), [OneK1K rule DAG](onek1k_rules.pdf), and [HIHA rule DAG](HIHA_rules.pdf). Detailed job graphs are available as [OneK1K DOT](onek1k_jobs.dot) and [HIHA DOT](HIHA_jobs.dot).

Dataset-specific entry points live under [OneK1K](../../scripts/onek1k) and [HIHA](../../scripts/HIHA). Both use [shared scripts](../../scripts/shared) for count access, representation building, and classifier fitting.

## Analyses represented in the DAG

| Stage | OneK1K | HIHA |
| --- | --- | --- |
| Prepare raw counts and donor folds | Row-aligned H5AD and metadata. The full 981-donor split keeps the 209 prior donors in training. | Backed access to raw/X and raw/var. A 64/22/22 donor split with the established minimum class coverage. The production counts H5AD links to raw sparse storage. |
| Build frozen representations | Centered full-cohort PCA with a 1% training-cell detection cutoff, 2,000 HVGs, and 512 axes. Frozen scGPT whole-human and scGPT_CP with bounded shards. | Same full-cohort PCA and frozen checkpoint protocol. The three annotation levels share the representation files. |
| Fit and evaluate probes | Five PC prefixes (25, 50, 100, 256, 512), L-BFGS probes, and validation macro-F1 for regularization. The full-cohort head-to-head comparison uses the prespecified 512-PC endpoint. | Same sweep and separate training by annotation level. Validation selects the PCA dimension for the frozen head-to-head comparison. |
| Learning curves | Five nested draws at 10/25/50/100 training donors in the full cohort. The 200-donor mode includes original and detection-filtered curves at 10/25/50 training donors. | Five nested draws at 10/25/50 training donors, identical holdouts, and an independently evaluated 64-donor endpoint. The draw tables report validation macro-F1 and three held-out metrics. |
| Sensitivity | The 200-donor mode compares the original A–D filtering and gene-scaling configurations at the established gene detection cutoffs. | The AIFI_L1 and AIFI_L2 analysis compares balanced and unweighted fits, original and extended fixed and sample-size-adjusted C grids, and cold-start tight-tolerance repeats. |
| Supervised transfer | Applicable to HIHA only. | Full-model scGPT whole-human fine-tuning at AIFI_L3 on the first 10-donor draw, train-derived balanced loss, and checkpoint choice by validation macro-F1. Separate train, validation, and test extraction tasks feed the three linear probes and the direct classifier comparison. |
| Figures and inference | Performance curves, scree, confusion matrices, UMAPs, per-class tables, and 2,000 paired donor bootstrap draws. | The same frozen evaluation at each annotation level, plus the fine-tuning donor and per-type comparisons, class abundance analysis, training curves, and compute and storage tables. |

The [shared YAML](../../config/config.yaml) controls checkpoint paths, PCA dimensions, Seurat HVG count and minimum detection, regularization, seeds, shard sizes, and resources. The [OneK1K](../../config/onek1k.yaml) and [HIHA](../../config/hiha.yaml) YAMLs hold split sizes, learning budgets, and cohort-specific settings. HIHA's levels setting selects annotation analyses and split_levels controls the donor coverage check. Keeping split_levels fixed preserves the donor split when selecting a subset of analyses. The HIHA sensitivity and fine-tuning stages use their audited donor designs. Full count and donor tally checks fail when the inputs differ from the configured cohort.

## Leakage and reproducibility checks

- The workflow checks donor separation before representation building. Classifier code fits feature scalers and models with training rows. The C grid and eligible HIHA PCA dimensions are ranked on validation macro-F1 before choosing the final comparison. Subset learning curves recompute HVGs, PCA, and feature scaling on the selected training donors. Frozen embeddings come from checkpoint inference and can be reused across budgets.
- The donor bootstrap applies the same donor draws to every method. The donor-mean and pooled-cell estimands retain the legacy definitions. The fine-tuning evaluation also includes balanced accuracy in its paired analysis.
- OneK1K donor assignment was replayed from raw metadata and the pilot manifests in a read-only check. All 981 donors and their labeled cell counts matched the archive. Training had 491 donors and 608,137 cells. Validation had 245 donors and 295,571 cells. Test had 245 donors and 310,126 cells.
- The regenerated 200-donor cell manifest matched the archive byte for byte. The production-only HIHA count preparation reproduced the archived full donor assignments and retained the external link to raw counts.
- The 200-donor PCA sensitivity tables reproduced the archived results from existing fit outputs. The summary uses the shared A/B gene set to report training detection statistics.
- The fine-tuning resource adapter was checked against archived training and extraction metadata, file sizes, and the saved checkpoint. It recovered five epochs and 50,842,183 parameters. That check used temporary benchmark fixtures from the archived resource table.

## Dry-run coverage and remaining limits

The workflow parsed with Snakemake 9.25.2 and SLURM executor 1.4.0. The job counts below include aggregate targets and configuration-writing rules. They describe fresh runs at the default settings.

| Target | Planned steps | Validation |
| --- | ---: | --- |
| OneK1K full | 140 | SLURM-profile dry run and donor-manifest replay |
| OneK1K benchmark_200_donors | 31 | SLURM-profile dry run |
| HIHA full | 217 | SLURM-profile dry run |

An override dry run also selected only AIFI_L1 and checked optional CPU and GPU partition settings. Full model fitting, sensitivity fits, fine-tuning, and submission through the SLURM executor plugin are dry-run validated.

New runs produce per-job benchmark TSVs, separate application timing where available, and a representation efficiency table with host peak RSS, PyTorch GPU allocation, and output sizes. Summed job time measures work across tasks and may exceed elapsed workflow time when tasks run in parallel. The public resource tables retain aggregate timings and memory measurements. Historical scheduler records are stored locally. New reports use Snakemake process measurements and application telemetry. Scheduler-sampled GPU memory and isolated forward-only timing are listed as unavailable when they were not recorded.

The archived pretraining provenance notes remain the source for interpretation of cohort overlap. Dataset and checkpoint acquisition and cross-cohort provenance verification are outside the execution DAG.

## Historical development validation

The following runs validated the workflow during development. Their scripts and results are retained for reference. The production OneK1K rules read only the original nine donor IDs from the configured historical manifest to reproduce the established splits.

- The OneK1K smoke run completed all 15 workflow steps on one A100. The regenerated manifest matched the archive byte for byte. The run used 4,500 cells from nine donors (five train, two validation, two test) and produced PCA, both frozen scGPT representations, classifier and paired bootstrap tables, six figures, and resource tables. Both dataset smoke runs are available under `workflow_runs/validation/`.
- The HIHA smoke run completed 24 workflow steps on one A100, with four CPUs and 16 GiB requested host memory. Scheduler elapsed time was **4 min 45 s**. The workflow generated all three sets of UMAPs, confusion matrices, per-class tables, and paired bootstrap intervals. The smoke intervals use two test donors and serve as a technical check.
- The HIHA smoke split matched the archived cell order, labels, and donor IDs. Its 3,200 training cells came from eight donors. Validation and test each contained 800 cells from two distinct donors. All 2,000 selected HVGs matched the archived order, the explained-variance ratios matched exactly, and each selected gene was detected in at least 32 training cells.
- All nine HIHA smoke probes matched the archived validation and test metrics, selected C values, and all 7,200 method-by-level test predictions. The immediate repeat dry run confirmed that the completed intermediates were reusable. The final resource aggregation was also exercised separately with the saved smoke benchmarks.
