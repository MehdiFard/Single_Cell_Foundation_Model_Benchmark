# Running the benchmark workflow

Run from the repository root. The workflow uses the installed `scfm-benchmark` environment for analysis and a separate environment for scheduling. The environment definitions are [analysis](../../envs/environment.yaml) and [scheduler](../../workflow/envs/snakemake.yaml).

```bash
conda activate scfm-snakemake
snakemake --version
```

To create either environment on a new installation, use the corresponding command below. The checkpoints and raw data are external inputs. Set their paths in [the configuration](../../config/config.yaml) and the dataset YAMLs.

```bash
conda env create --file envs/environment.yaml
conda env create --file workflow/envs/snakemake.yaml
conda activate scfm-snakemake
```

## Production benchmark runs

The production entry point supports OneK1K in benchmark_200_donors or full mode and HIHA in full mode. Run the dry runs first. The matching command without `--dry-run` submits jobs to SLURM. The default HIHA full target includes supervised fine-tuning. Choose `frozen` when the goal is the three frozen representation comparisons.

```bash
snakemake all --profile profiles/slurm --dry-run --config dataset=onek1k mode=benchmark_200_donors run_name=onek1k_200
snakemake all --profile profiles/slurm --dry-run --config dataset=onek1k mode=full run_name=onek1k_v1
snakemake all --profile profiles/slurm --dry-run --config dataset=HIHA mode=full run_name=hiha_v1

snakemake all --profile profiles/slurm --config dataset=onek1k mode=benchmark_200_donors run_name=onek1k_200
snakemake all --profile profiles/slurm --config dataset=onek1k mode=full run_name=onek1k_v1
snakemake all --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1
```

The [SLURM profile](../../profiles/slurm/config.yaml) limits concurrent GPU work to one slot and keeps scheduler logs. Configure scheduling for your site in an ignored local YAML file such as `config/cluster_lab.yaml`.

```yaml
slurm_account: your_account
partitions:
  cpu: your_cpu_partition
  gpu: your_gpu_partition
gpu_model: null
```

Use `null` for settings handled by your site's defaults. Set `gpu_model` only when your cluster requires a specific GPU type. Pass the local file as an override.

```bash
snakemake all --profile profiles/slurm --configfile config/cluster_lab.yaml \
  --dry-run --config dataset=HIHA mode=full run_name=hiha_v1
```

For standalone batch scripts, pass site settings to `sbatch` as command-line flags or use `SBATCH_ACCOUNT` and `SBATCH_PARTITION`. GPU stages that use a shared CPU/GPU script need a GPU request at submission.

Set HIHA.levels in the dataset YAML or a config override to select annotation analyses. Keep HIHA.split_levels fixed to reproduce the original donor folds. For a different donor design, the settings HIHA.fine_tuning.enabled and HIHA.sensitivity_enabled control the two fixed-design branches.

Keep the run name and configuration when retrying. The profile enables `--rerun-incomplete`. Shards, PCA fits and projections, probe fits, learning draws, and extraction splits each have independent outputs. An interrupted fine-tuning job restarts training from its configured pretrained checkpoint. Its downstream stages only run after model selection completes. Keep enough node-local space for the largest probe feature cache and enough project storage for both final embeddings and retained shards. HIHA's full count file links to `raw/X` in the original H5AD, so keep that source accessible from the workers.

## OneK1K split input

Set `onek1k.prior_donor_manifest` in [config/onek1k.yaml](../../config/onek1k.yaml) to the existing manifest containing the original nine donor IDs. A CSV with a `donor_id` column is sufficient. The 200-donor split excludes those donors. The full split includes them and the 200-donor cohort in training. This preserves the validated OneK1K holdouts. The manifest is read as a fixed input.

## Individual stages

Add `--dry-run` to see each target's prerequisites before submitting it. Using the same run name as the corresponding full command reuses its valid outputs.

```bash
# OneK1K full count preparation, train-only PCA, and projection
snakemake project_pca --profile profiles/slurm --config dataset=onek1k mode=full run_name=onek1k_v1

# Both frozen checkpoints, PCA, probes, classification figures, and UMAPs
snakemake frozen --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1

# One HIHA probe, identified by its output
snakemake workflow_runs/hiha_v1/HIHA/full/metrics/full_frozen/probe_fits/AIFI_L3_pca_512.csv \
  --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1

# Donor bootstrap, and donor learning curves with their fixed holdouts
snakemake donor_evaluation learning_curves --profile profiles/slurm --config dataset=onek1k mode=full run_name=onek1k_v1
snakemake learning_curves --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1

# Original and revised 200-donor baseline, sensitivity, and learning curves
snakemake sensitivity --profile profiles/slurm --config dataset=onek1k mode=benchmark_200_donors run_name=onek1k_200

# HIHA sensitivity and supervised fine-tuning and final evaluation
snakemake sensitivity --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1
snakemake fine_tuning --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1

# Report measured resources for the configured run, with its stage prerequisites
snakemake profiling --profile profiles/slurm --config dataset=HIHA mode=full run_name=hiha_v1
```

Results are written under `workflow_runs/<run_name>/<dataset>/<mode>/` in `data/`, `metrics/`, `figures/`, `models/`, `benchmarks/`, and `logs/` as applicable. The frozen HIHA products retain the `full_frozen` subdirectory. Create a new run name to retain outputs from different parameter settings.

## Historical analyses

The earlier smoke outputs are under `workflow_runs/validation/` and the archived dataset-specific results directories. The original [OneK1K smoke scripts](../../scripts/onek1k/smoke_test_archive), [backed pilot script](../../scripts/onek1k/full/run_onek1k_backed_pilot.slurm), and [HIHA learning-curve diagnostic script](../../scripts/HIHA/full_frozen/plot_atlas_learning_diagnostics.py) are available for reference.

## Regenerating the workflow diagrams

```bash
snakemake all --cores 1 --rulegraph --config dataset=HIHA mode=full run_name=dag_validation > hiha_rules.dot
dot -Tpdf hiha_rules.dot -o hiha_rules.pdf

snakemake all --cores 1 --dag --config dataset=onek1k mode=full run_name=dag_validation > onek1k_jobs.dot
```

- [Snakemake command line and profiles](https://snakemake.readthedocs.io/en/stable/executing/cli.html)
- [SLURM executor resources and options](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html)
