# Single Cell Foundation Model Benchmark

This project compares PCA with frozen embeddings from **scGPT whole-human** and **scGPT_CP** for cell-type classification on human PBMCs from OneK1K. Identical classifiers are fitted on training donors and tuned on validation donors. [OneK1K study](https://onek1k.org/publications) · [scGPT zero-shot tutorial](https://github.com/bowang-lab/scGPT/tree/main/tutorials/zero-shot)

## 200-donor benchmark

The final benchmark contains 50,000 labeled cells, with 250 cells per donor. The train, validation, and test splits contain 100, 50, and 50 donors, respectively. Donors from the smoke test are excluded. The five candidate PCA sizes are 25, 50, 100, 256, and 512, all from one full-SVD fit on training donors. Validation macro-F1 selects the PCA size and regularization. Both checkpoints produce 512-dimensional embeddings. The UMAP figures project all test cells into layouts fitted on the same seeded sample of 8,000 training cells.

- [Benchmark scores](results/metrics/benchmark_200_donors/classifier_scores.csv), [per-class scores](results/metrics/benchmark_200_donors/per_class_scores.csv), and [paired test-donor bootstrap intervals](results/metrics/benchmark_200_donors/paired_macro_f1.csv)
- [Scree plot](results/figures/benchmark_200_donors/pca_scree.png), [PCA sweep and checkpoint comparison](results/figures/benchmark_200_donors/pca_checkpoint_comparison.png), [per-class F1](results/figures/benchmark_200_donors/per_class_f1.png), [confusion matrices](results/figures/benchmark_200_donors/confusion_matrices.png), and [UMAPs](results/figures/benchmark_200_donors/representation_umaps.png)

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

## Smoke test archive

The nine-donor smoke test contains 4,500 cells. Its original scripts are preserved in [scripts/smoke_test](scripts/smoke_test). Its [figures](results/figures/smoke_test) and [metrics](results/metrics/smoke_test) are separate from the final benchmark. Its local processed files are in `data/processed/smoke_test/`. Pass explicit input and output paths to the archived scripts when using the new folder layout.

Datasets and checkpoint files are stored locally and ignored by Git. Project code is available under the [MIT License](LICENSE).
