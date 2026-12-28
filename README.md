# Single Cell Foundation Model Benchmark

This project compares frozen embeddings from the **scGPT_CP** checkpoint with PCA for cell-type classification on human PBMCs from OneK1K. The scGPT package generates the embeddings in zero-shot mode. We fit PCA on training donors and evaluate the same type of classifier on both representations using held-out donors. [OneK1K study](https://onek1k.org/publications) · [scGPT zero-shot tutorial](https://github.com/bowang-lab/scGPT/tree/main/tutorials/zero-shot)

## Smoke test

The smoke test uses 4,500 labeled cells from nine donors, with five donors for training, two for validation, and two for testing. It includes GPU embedding generation, a training-only PCA fit, and held-out classifier evaluation.

From the project root, place or symlink the local OneK1K count matrix and its aligned label file at `data/raw/eQTLAutoimmune.h5ad` and `data/raw/metadata.csv`. The label file supplies `cell_type_2`. [Public OneK1K expression data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196735)

```bash
conda env create --file env/environment.yaml
conda activate scfm-benchmark

python scripts/make_onek1k_smoke_split.py
python scripts/prepare_onek1k_smoke_counts.py
python scripts/stage_scgpt_checkpoint.py
python scripts/check_scgpt_vocab.py
```

Submit scGPT_CP inference with `sbatch scripts/run_scgpt_smoke.slurm`. After the job finishes, run the baseline and comparison.

```bash
python scripts/run_pca_baseline.py
python scripts/run_cell_type_classification.py
python scripts/plot_smoke_classification.py
```

## PCA dimension check

The [50-PC audit](results/metrics/onek1k_smoke_pca50_audit.csv) compares the directly fitted randomized 50 PCs with the first 50 of a randomized 512-PC fit. The [scree plot](results/figures/onek1k_smoke_pca_scree.png) and [initial classifier scores](results/metrics/onek1k_smoke_pca_dimensions.csv) record that exploratory run. The [PC-count sweep](results/metrics/onek1k_smoke_pca_sweep.csv) uses 25, 50, 100, 256, and 512 PCs from a single full-SVD fit on training donors.

```bash
python scripts/run_pca_baseline.py --n-components 512 --output data/processed/onek1k_smoke_pca512.h5ad
python scripts/audit_pca_50.py
python scripts/run_pca_baseline.py --svd-solver full --n-components 512 --output data/processed/onek1k_smoke_pca512_full.h5ad
python scripts/evaluate_pca_dimensions.py
```

## Checkpoint comparison

Both checkpoints produce 512-dimensional embeddings for the same counts and donor split. The [score comparison](results/figures/onek1k_smoke_pca_checkpoint_comparison.png) includes both checkpoints and all five PCA sizes. The [checkpoint UMAPs](results/figures/onek1k_smoke_checkpoint_umap.png) project the same test cells into layouts fitted on training donors.

```bash
python scripts/stage_scgpt_checkpoint.py --checkpoint whole-human
sbatch scripts/run_scgpt_smoke.slurm --model-dir models/scGPT_whole_human --output data/processed/onek1k_smoke_scgpt_whole_human.h5ad
```

After the GPU job completes, run the classifier and plot the scores and UMAPs.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 python scripts/evaluate_smoke_checkpoints.py
python scripts/plot_smoke_representations.py --figure comparison
python scripts/plot_smoke_representations.py --figure checkpoint-umap
```

Datasets and checkpoint files are stored locally and ignored by Git. Project code is available under the [MIT License](LICENSE).
