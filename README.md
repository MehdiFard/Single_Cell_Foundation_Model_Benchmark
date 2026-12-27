# Single Cell Foundation Model Benchmark

This project compares frozen scGPT cell embeddings with a PCA baseline for cell-type classification on human PBMCs from OneK1K. scGPT generates embeddings in zero-shot mode using the pretrained scGPT_CP checkpoint. The planned benchmark fits PCA on training donors and evaluates the same type of classifier on both representations using held-out donors. [OneK1K study](https://onek1k.org/publications) · [scGPT zero-shot tutorial](https://github.com/bowang-lab/scGPT/tree/main/tutorials/zero-shot)

## Smoke test

The smoke test uses 4,500 labeled cells from nine donors, with five donors for training, two for validation, and two for testing. Split creation, count extraction, checkpoint staging, and gene vocabulary checks are implemented. GPU embedding generation and classifier evaluation are planned.

From the project root, place or symlink the local OneK1K count matrix and its aligned label file at `data/raw/eQTLAutoimmune.h5ad` and `data/raw/metadata.csv`. The label file supplies `cell_type_2`. [Public OneK1K expression data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196735)

```bash
conda env create --file env/environment.yaml
conda activate scfm-benchmark

python scripts/make_onek1k_smoke_split.py
python scripts/prepare_onek1k_smoke_counts.py
python scripts/stage_scgpt_checkpoint.py
python scripts/check_scgpt_vocab.py
```

Datasets and checkpoint files are stored locally and ignored by Git. Project code is available under the [MIT License](LICENSE).
