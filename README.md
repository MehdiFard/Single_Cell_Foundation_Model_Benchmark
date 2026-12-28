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

We compare the first 50 and all 512 components of one training-only PCA fit on the smoke-test split. The [scree plot](results/figures/onek1k_smoke_pca_scree.png) shows how much training variance the extra PCs retain. The [classifier scores](results/metrics/onek1k_smoke_pca_dimensions.csv) show how the two PC counts affect prediction. The [UMAPs](results/figures/onek1k_smoke_representation_umap.png) display test cells projected into layouts fitted on training donors.

```bash
python scripts/run_pca_baseline.py --n-components 512 --output data/processed/onek1k_smoke_pca512.h5ad
python scripts/evaluate_pca_dimensions.py
python scripts/plot_smoke_representations.py --figure scree
python scripts/plot_smoke_representations.py --figure umap
```

Datasets and checkpoint files are stored locally and ignored by Git. Project code is available under the [MIT License](LICENSE).
