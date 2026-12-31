# Single Cell Foundation Model Benchmark

This project compares PCA with frozen embeddings from **scGPT whole-human** and **scGPT_CP** for cell-type classification on human PBMCs from OneK1K. Identical classifiers are fitted on training donors and tuned on validation donors. [OneK1K study](https://onek1k.org/publications) · [scGPT zero-shot tutorial](https://github.com/bowang-lab/scGPT/tree/main/tutorials/zero-shot)

## 200-donor benchmark

The 200-donor benchmark contains 50,000 labeled cells, with 250 cells per donor. The train, validation, and test splits contain 100, 50, and 50 donors, respectively. Donors from the smoke test are excluded. The five candidate PCA sizes are 25, 50, 100, 256, and 512, all from one full-SVD fit on training donors. Validation macro-F1 selects the PCA size and regularization. Both checkpoints produce 512-dimensional embeddings. The UMAP figures project all test cells into layouts fitted on the same seeded sample of 8,000 training cells.

- [Benchmark scores](results/metrics/benchmark_200_donors/classifier_scores.csv), [per-class scores](results/metrics/benchmark_200_donors/per_class_scores.csv), and [paired test-donor bootstrap intervals](results/metrics/benchmark_200_donors/paired_macro_f1.csv)
- [PCA sweep and checkpoint comparison](results/figures/benchmark_200_donors/pca_checkpoint_comparison.png), [per-class F1](results/figures/benchmark_200_donors/per_class_f1.png), [confusion matrices](results/figures/benchmark_200_donors/confusion_matrices.png), and [UMAPs](results/figures/benchmark_200_donors/representation_umaps.png)

### PCA variance audit

PCA centers the log-normalized values for 2,000 training-selected genes. Gene variances retain their original scales. The 512 retained components explain 98.64% of the total variance across those 2,000 input columns. The 100 genes with the largest variances account for 65.7% of that total, and the median selected gene is detected in 9 of 25,000 training cells. Scaling the same genes to unit variance lowers the 512-PC share to 43.08%. The original benchmark classifications use the centered-only PCA. [Audit script](scripts/audit_pca_variance.py) · [Revised scree plots](results/figures/benchmark_200_donors/pca_variance_audit.png) · [Variance by PC](results/metrics/benchmark_200_donors/pca_variance_audit.csv)

### HVG detection and scaling sensitivity

The original benchmark ranks genes with Scanpy's Seurat dispersion method on library-normalized, log-transformed training counts. The ranking applies no minimum detection count. In the original set, 1,296 of the 2,000 genes are detected in fewer than 25 training cells and 282 are detected in one cell. The 1,296 genes contribute 0.73% of the centered input variance. [Top 100 variance contributors](results/metrics/benchmark_200_donors/hvg_top_100_by_variance.csv) · [All 2,000 selected genes](results/metrics/benchmark_200_donors/hvg_variance_ranking.csv)

The sensitivity comparison holds the donor split and 512-PC dimension fixed. A is the original PCA. B adds training-gene scaling to the original gene set. C and D rerank eligible training genes after applying a 0.1% or 1% detection cutoff, then fit centered or centered-and-scaled PCA, respectively. Every new classifier uses the original regularization grid and selects its regularization by validation macro-F1. [Configuration scores](results/metrics/benchmark_200_donors/pca_hvg_sensitivity/configuration_scores.csv) · [Per-class scores](results/metrics/benchmark_200_donors/pca_hvg_sensitivity/per_class_scores.csv)

Validation macro-F1 selected centered PCA with the 1% cutoff. It reached 0.8196 test macro-F1, compared with 0.8026 for A. The centered 0.1% cutoff reached 0.8195 on the same test donors. Gene scaling lowered both validation and test macro-F1 in each matched comparison.

### Training-donor learning curve

Five seeded donor orders define nested training subsets of 10, 25, and 50 donors. Each draw refits the variable gene set, the 512-PC decomposition, and the three classifiers. The curve uses the original PCA configuration A. All fits reuse the original validation and test donors and the existing scGPT embeddings. The 100-donor endpoint comes from the full benchmark. The shading shows one standard deviation across the five training draws. [Learning curve](results/figures/benchmark_200_donors/donor_learning_curve.png) · [Summary scores](results/metrics/benchmark_200_donors/learning_curve/summary.csv)

The filtered learning curve uses the same five donor orders. It applies the 1% detection threshold within each training subset, then refits HVG selection, centered PCA, and the classifier. The minimum detection counts are 25, 63, and 125 for the 10-, 25-, and 50-donor subsets. The 100-donor PCA result comes from the 1% sensitivity fit. Both scGPT curves reuse their original scores. [Filtered learning curve](results/figures/benchmark_200_donors/donor_learning_curve_hvg_1pct.png) · [Filtered curve scores](results/metrics/benchmark_200_donors/learning_curve_hvg_1pct/summary.csv)

### Reproduce the benchmark

From the project root, place or symlink the OneK1K count matrix and its aligned `cell_type_2` annotations at `data/raw/eQTLAutoimmune.h5ad` and `data/raw/metadata.csv`. [Public OneK1K expression data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196735)

```bash
conda env create --file env/environment.yaml
conda activate scfm-benchmark
mkdir -p data/processed/benchmark_200_donors
python scripts/stage_scgpt_checkpoint.py --checkpoint cp
python scripts/stage_scgpt_checkpoint.py --checkpoint whole-human

python scripts/smoke_test/make_onek1k_smoke_split.py
python scripts/make_onek1k_smoke_split.py --split-donors 100 50 50 \
    --cells-per-donor 250 --exclude-manifest data/splits/onek1k_smoke_test.csv \
    --output data/splits/onek1k_benchmark_200_donors.csv
```

Submit the full benchmark from the project root. The CPU and GPU job scripts can also run each stage separately.

```bash
counts=$(sbatch --parsable --cpus-per-task=2 scripts/run_benchmark_200_cpu.slurm counts)
pca=$(sbatch --parsable --dependency=afterok:"$counts" scripts/run_benchmark_200_cpu.slurm pca)
cp=$(sbatch --parsable --mem=40G --dependency=afterok:"$counts" scripts/run_scgpt_smoke.slurm \
    --h5ad data/processed/benchmark_200_donors/counts.h5ad --model-dir models/scGPT_CP \
    --output data/processed/benchmark_200_donors/cp.h5ad)
whole=$(sbatch --parsable --mem=40G --dependency=afterok:"$counts" scripts/run_scgpt_smoke.slurm \
    --h5ad data/processed/benchmark_200_donors/counts.h5ad --model-dir models/scGPT_whole_human \
    --output data/processed/benchmark_200_donors/whole-human.h5ad)
evaluation=$(sbatch --parsable --dependency=afterok:"$pca:$cp:$whole" scripts/run_benchmark_200_cpu.slurm evaluate)
sbatch --dependency=afterok:"$evaluation" scripts/run_benchmark_200_cpu.slurm plots
sbatch --dependency=afterok:"$evaluation" scripts/run_benchmark_200_cpu.slurm umap
```

Run the variance audit from the project root after PCA finishes.

```bash
python scripts/audit_pca_variance.py \
    --counts data/processed/benchmark_200_donors/counts.h5ad \
    --pca data/processed/benchmark_200_donors/pca.h5ad \
    --study 'OneK1K 200-donor benchmark' \
    --figure results/figures/benchmark_200_donors/pca_variance_audit.png \
    --metrics results/metrics/benchmark_200_donors/pca_variance_audit.csv
```

After the full benchmark evaluation finishes, submit the five learning-curve draws. Run the summary command once all five finish.

```bash
sbatch --array=0-4%3 --job-name=onek1k-learning-curve \
    --output=logs/onek1k-learning-curve-%A_%a.log \
    scripts/run_benchmark_200_cpu.slurm learning-curve
python scripts/run_donor_learning_curve.py --summarize
```

Run the HVG audit and submit the PCA sensitivity fits after the full benchmark evaluation. Summarize once all three array tasks finish.

```bash
python scripts/audit_hvg_selection.py
sbatch --array=0-2 --job-name=onek1k-hvg-sensitivity \
    --output=logs/onek1k-hvg-sensitivity-%A_%a.log \
    scripts/run_benchmark_200_cpu.slurm hvg-sensitivity
python scripts/run_pca_hvg_sensitivity.py --summarize
```

After the original learning curve and the PCA sensitivity summary are available, run the filtered PCA fits. Summarize once all five tasks finish.

```bash
sbatch --array=0-4%3 --job-name=onek1k-curve-hvg1 \
    --output=logs/onek1k-curve-hvg1-%A_%a.log \
    scripts/run_benchmark_200_cpu.slurm learning-curve --filter-hvgs
python scripts/run_donor_learning_curve.py --summarize --filter-hvgs
```

## Backed processing pilot

The pilot processes the same 50,000 benchmark cells at 10,000 and 25,000 rows per chunk. The backed PCA fit aggregates training-gene detections, dispersion moments, and one covariance matrix before projecting cells in chunks. The scGPT_CP pilot passes each backed row slice to the existing scGPT pipeline. Each slice has a recorded row range and seed. The assembler checks complete, disjoint barcode coverage and writes a single H5AD in input order.

The CPU pilot compares both backed runs with full SVD on the pilot dataset. The GPU pilot starts after the CPU pilot and runs its shards on one GPU. [Historical measurements](results/metrics/onek1k_full/resource_baseline_50k.csv) · [Pilot measurements](results/metrics/onek1k_full/resource_profile_50k_pilot.csv)

The 10,000-row PCA run took 21 seconds and peaked at 1.34 GiB host RSS, compared with 17 seconds and 2.30 GiB for the full-SVD reference. Both backed fits selected the same genes and explained 71.27% of training variance. For scGPT_CP, the 25,000-row run took 119 seconds across two serial steps and peaked at 5.18 GiB host RSS. The historical eager run took 110 seconds and peaked at 8.80 GiB. Both pilot shard layouts assembled into one 50,000 × 512 H5AD with complete, ordered barcode coverage. The reported GPU processing times exclude assembly.

```bash
pca_pilot=$(sbatch --parsable scripts/run_onek1k_backed_pilot.slurm pca)
sbatch --dependency=afterok:"$pca_pilot" --partition=gpu-gdml --gres=gpu:1 \
    scripts/run_onek1k_backed_pilot.slurm scgpt
```

## Full OneK1K cohort

The full run uses all **1,213,834 labeled cells from 981 donors**. The fixed split has 491 training donors (608,137 cells), 245 validation donors (295,571 cells), and 245 test donors (310,126 cells). All donors from the exploratory runs were assigned to training. Each split contains all 14 cell types. [Cell-type coverage by split](results/metrics/onek1k_full/split_coverage.csv)

The count stage reads the source CSR matrix in contiguous blocks and writes a split-annotated backed H5AD. PCA applies the 1% training-cell detection cutoff before selecting 2,000 Seurat-style HVGs. A global centered training covariance defines the 512 axes. Fitting and projection run in separate processes and use 10,000 row blocks. A single GPU processes 25,000-cell scGPT shards serially. The assemble stage checks complete barcode coverage and writes one aligned H5AD per checkpoint.

The full benchmark compares the two frozen checkpoints and filtered 512-PC PCA using class-balanced logistic regression. The secondary PCA sweep uses prefixes of the same fit. Validation macro-F1 selects classifier regularization. The test set supports per-class F1, confusion matrices, and paired donor-bootstrap intervals. UMAP layouts use the same sample of 8,000 training cells and display the same 12,500 test cells for each representation. The learning curve uses five draws at 10, 25, 50, and 100 training donors, with the full 491-donor benchmark as its endpoint.

On the 245 test donors, filtered 512-PC PCA reached **0.8415 macro-F1**, scGPT whole-human reached **0.8183**, and scGPT_CP reached **0.8102**. The paired 95% donor-bootstrap interval for PCA's macro-F1 lead over whole-human was 0.0212 to 0.0251. [Full test scores](results/metrics/onek1k_full/classifier_scores.csv) · [Per-class F1](results/metrics/onek1k_full/per_class_scores.csv) · [Paired intervals](results/metrics/onek1k_full/paired_macro_f1.csv)

Filtered PCA led whole-human in all five draws at each of the four smaller budgets. At 10 donors, average macro-F1 was 0.8136 for PCA, 0.8015 for whole-human, and 0.7957 for scGPT_CP. [Full learning curve](results/figures/onek1k_full/donor_learning_curve.png) · [Learning-curve scores](results/metrics/onek1k_full/learning_curve/summary.csv)

The [SLURM stage runner](scripts/run_onek1k_full.slurm) provides count preparation, PCA, frozen embeddings, shard assembly, classification, plots, the serial learning-curve array, and reporting. The GPU stages use `gpu-gdml` with one GPU and a serial dependency. The CP assembly and probe can run during whole-human inference, with CPU analysis stages scheduled serially. [Jobs](results/metrics/onek1k_full/submitted_jobs.csv) · [Retries](results/metrics/onek1k_full/job_retries.csv) · [Inference runtime and memory](results/metrics/onek1k_full/inference_profile_full.csv) · [PCA variance](results/metrics/onek1k_full/pca_variance.csv) · [Full report](results/metrics/onek1k_full/run_report.md)

### Donor-level performance and efficiency

Each donor's macro-F1 averages over the cell types observed in that donor. Accuracy is the fraction of the donor's cells classified correctly. There are 245 paired donor differences per metric and checkpoint. The 2,000 bootstrap draws use the same sampled donor multiplicities for all three methods. The bootstrap table reports both the mean across equally weighted donors and the score computed from their pooled confusion counts. Positive differences favor PCA. [Paired differences figure](results/figures/onek1k_full/donor_paired_differences.png) · [Bootstrap estimates and intervals](results/metrics/onek1k_full/paired_donor_bootstrap.csv)

The efficiency table includes PCA fit and projection time or scGPT embedding and shard assembly time. It gives 512-dimensional probe timing separately. Storage includes the final H5AD, any retained shards, and the separate fitted PCA parameters or staged checkpoint files. The shared count H5AD is 4.61 GiB. A 512-dimensional probe also uses about 3.45 GiB of temporary feature-cache disk space. [Efficiency measurements](results/metrics/onek1k_full/efficiency_by_representation.csv)

Run `python scripts/analyze_onek1k_donors.py` after the full benchmark. It reads the saved predictions, donor split, and local SLURM logs. The donor-level scores and paired differences are written under `data/processed/onek1k_full/donor_analysis/`.

## Smoke test archive

The nine-donor smoke test contains 4,500 cells. Its original scripts are preserved in [scripts/smoke_test](scripts/smoke_test). Its [figures](results/figures/smoke_test) and [metrics](results/metrics/smoke_test) are separate from the final benchmark. Its local processed files are in `data/processed/smoke_test/`. Pass explicit input and output paths to the archived scripts when using the new folder layout.

The smoke-test variance audit uses the saved 512-PC randomized fit and its 2,500 training cells. [Revised smoke-test scree plots](results/figures/smoke_test/pca_variance_audit.png) · [Smoke-test variance by PC](results/metrics/smoke_test/pca_variance_audit.csv)

Datasets and checkpoint files are stored locally and ignored by Git. Project code is available under the [MIT License](LICENSE).

## Human Immune Health Atlas extension

The HIHA input is `data/raw/HIHA/human_immune_health_atlas_full.h5ad`. It contains 1,821,725 cells, 108 donors, 36 batches, and 33,538 raw gene symbols. The full run reads unsigned integer counts from `raw/X` through a backed H5AD link and uses `raw/var` for feature names. The donor manifest uses `subject.subjectGuid`. OneK1K remains accessible at its original paths and through `data/raw/onek1k/` links. HIHA writes under `data/processed/HIHA/` and `results/{metrics,figures}/HIHA/`, with separate `smoke_test` and `full` runs. [HIHA download documentation](https://support.allenimmunology.org/aifi/resources/imm-health-atlas/downloads/scrna/) · [Pretraining provenance](results/metrics/HIHA/pretraining_provenance.md)

The full donor split uses 64 training donors with 1,095,584 cells, 22 validation donors with 359,183 cells, and 22 test donors with 366,958 cells. The seeded split requires at least five donors supporting each class in each fold, and all 9, 29, and 71 labels are present at their respective levels. The 4,800-cell technical smoke test uses donors drawn from the full training fold. Both checkpoint vocabularies match 23,325 raw genes and 98.37% of raw UMI counts, based on the source gene totals. The conventional PCA baseline ranks genes across the full input vocabulary after the 1% training detection cutoff. [Label coverage](results/metrics/HIHA/full/split_label_coverage.csv) · [Batch coverage](results/metrics/HIHA/full/batch_coverage.csv) · [Vocabulary audit](results/metrics/HIHA/full/vocabulary_coverage.csv)

The same three 512-dimensional representations are reused across annotation levels. The PCA sweep uses prefixes of a single centered, training-only 2,000-HVG fit. Validation macro-F1 selects the PCA width and the probe regularization separately at each level. The balanced multinomial logistic probes warm-start adjacent values in the original C grid and record convergence. Held-out scores include classes present in the evaluation fold, even when they have zero training examples. Per-class tables flag test labels with at most 100 cells, and there is a separate table for test labels absent from training. Uncertainty uses 2,000 paired donor-bootstrap draws. The learning curves use the fixed holdouts and refit HVG selection and centered PCA for five draws at 10, 25, and 50 training donors, with a 64-donor endpoint. The UMAP panels share sampled cells and use rare-label sampling for visual coverage. Classifier metrics use the full held-out split.

[Configuration](config/hiha.json) · [SLURM stage runner](scripts/run_atlas.slurm) · [Submitted jobs](results/metrics/HIHA/full/submitted_jobs.csv)

On 22 held-out donors, test macro-F1 for filtered PCA was 0.9447, 0.8525, and 0.6737 at L1, L2, and L3. Whole-human scored 0.9295, 0.8217, and 0.6184. scGPT_CP scored 0.9295, 0.8072, and 0.6010. The paired pooled-cell bootstrap intervals for PCA's lead over whole-human exclude zero at L2 and L3. [Main report](results/metrics/HIHA/full/main_report.md) · [Main scores](results/metrics/HIHA/full/annotation_resolution_scores.csv) · [Resolution comparison](results/figures/HIHA/full/annotation_resolution_comparison.png) · [Main SLURM measurements](results/metrics/HIHA/full/resource_profile_main.csv)

## HIHA supervised scGPT fine-tuning

The AIFI_L3 experiment uses the first existing 10-donor draw (174,141 cells) and the established 22 validation and 22 test donors. It updates the whole-human gene encoder, value encoder, and 12 transformer layers together with a new 71-class head. The smoke dataset has 4,096 training cells and 2,048 validation cells. It verifies complete encoder loading, gradient flow, parameter updates, and checkpoint round-trip consistency. [scGPT annotation tutorial](https://scgpt.readthedocs.io/en/latest/tutorial_annotation.html) · [Smoke checks](results/metrics/HIHA/fine_tuning/smoke_test/smoke_verification.json)

Tokenization streams the original sparse counts into compact per-split memory maps. It uses 51 per-cell bins, a 1,200-token cap including CLS, and fixed seeded gene sampling. Training uses AdamW, class weights estimated from the 10 training donors, gradient clipping, and mixed precision. The encoder and head learning rates are `1e-5` and `1e-4`. Training starts with three epochs and can extend to five when the most recent validation macro-F1 improves by at least 0.002. The checkpoint with the highest validation macro-F1 is selected. [Fine-tuning configuration](config/hiha_finetune.json)

The `tokenize`, `train`, `extract`, `probe`, and `report` stages run through the existing SLURM environment. Training uses one GPU. The three extraction tasks use one GPU per split. The three `probe` tasks use CPU and share the existing balanced logistic regression protocol with training-only scaling. The four reported evaluations are the existing 10-donor PCA and frozen scGPT probes, a probe on unit-normalized fine-tuned CLS embeddings, and the fine-tuned classification head. The frozen embeddings retain their original token draws. This comparison uses a single training draw, checkpoint, and annotation level. [SLURM stage runner](scripts/run_hiha_finetuning.slurm) · [Job manifest](results/metrics/HIHA/fine_tuning/full/submitted_jobs.csv)

Epoch 5 was selected by validation macro-F1 (0.6763). On the fixed 22 test donors, the fine-tuned embedding probe reached 0.7123 macro-F1, the end-to-end head reached 0.6921, the PCA probe reached 0.6598, and the frozen scGPT probe reached 0.6089. The end-to-end head had the highest balanced accuracy at 78.63%. Training took 2 hours and 13 minutes on one A100, with about 7.8 GiB of peak GPU allocation. [Fine-tuning report](results/metrics/HIHA/fine_tuning/full/run_report.md) · [Test comparison](results/figures/HIHA/fine_tuning/full/test_performance.png) · [Training curves](results/figures/HIHA/fine_tuning/full/training_curves.png)

The final evaluation uses the saved predictions to measure per-donor and per-cell-type performance, paired donor-bootstrap uncertainty, and measured resource use. The finalizer accepts the archived accounting CSV and an unused `--output-subdir` to reproduce the report and figures. [Final evaluation](results/metrics/HIHA/fine_tuning/full/final_evaluation/final_report.md) · [Finalizer](scripts/finalize_hiha_finetuning.py) · [Accounting snapshot](results/metrics/HIHA/fine_tuning/full/final_evaluation/slurm_accounting.csv)
