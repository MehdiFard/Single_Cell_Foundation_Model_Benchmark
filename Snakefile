import json
import re
import shlex

configfile: "config/config.yaml"
configfile: "config/onek1k.yaml"
configfile: "config/hiha.yaml"

DATASET, MODE = config["dataset"], config["mode"]
MODES = {"onek1k": ("benchmark_200_donors", "full"), "HIHA": ("full",)}
if DATASET not in MODES or MODE not in MODES[DATASET]:
    raise ValueError(f"Choose a supported dataset and mode: {MODES}")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config["run_name"]):
    raise ValueError("run_name must be a single path component")

DS = config[DATASET]
HIHA, FULL = DATASET == "HIHA", MODE == "full"
ROOT = f'{config["work_root"]}/{config["run_name"]}/{DATASET}/{MODE}'
SUBDIR = "full_frozen" if HIHA and FULL else MODE
D, M, F = [f"{ROOT}/{kind}/{SUBDIR}" for kind in ("data", "metrics", "figures")]
L, B = f"{ROOT}/logs", f"{ROOT}/benchmarks"
SETTINGS, ATLAS, FT_CONFIG = [f"{ROOT}/{name}.json" for name in ("protocol", "atlas", "fine_tuning")]
RAW, COUNTS, PCA = DS["raw"], f"{D}/counts.h5ad", f"{D}/pca.h5ad"
LEVELS = DS["levels"] if HIHA else []
if HIHA and (not LEVELS or len(set(LEVELS)) != len(LEVELS) or not set(LEVELS) <= {"AIFI_L1", "AIFI_L2", "AIFI_L3"}):
    raise ValueError("Select one or more distinct HIHA AIFI annotation levels")
if config["hvg_flavor"] != "seurat" or not 0 <= config["detection_fraction"] <= 1:
    raise ValueError("This benchmark uses Seurat HVG ranking and a detection fraction from 0 to 1")
METHODS = ["pca", "whole-human", "cp"]
FROZEN = METHODS[1:]
REPS = [f"{D}/{method}.h5ad" for method in METHODS]
CHECKPOINTS = config["checkpoints"]
MODEL_FILES = ("args.json", "vocab.json", "best_model.pt")
DIMS = config["pca_dimensions"]
if not DIMS or sorted(set(DIMS)) != DIMS or not 1 <= DIMS[0] <= DIMS[-1] == 512:
    raise ValueError("Use distinct increasing PCA dimensions through the required 512-PC endpoint")

if HIHA:
    N_CELLS = DS["full_cells"]
else:
    DONORS = DS["benchmark_donors"]
    CELLS_PER_DONOR = DS["benchmark_cells_per_donor"]
    N_CELLS = sum(DS["full_cells"].values()) if FULL else sum(DONORS) * CELLS_PER_DONOR
SHARD_ROWS = config["frozen"]["shard_rows"] if FULL else N_CELLS
STARTS = list(range(0, N_CELLS, SHARD_ROWS))
CHUNK = DS["pca_chunk_rows"]
USE_BACKED = FULL or HIHA
DRAWS = list(range(1, DS["learning_draws"] + 1))
BUDGETS = DS["learning_budgets"] if HIHA else DS["full_learning_budgets"] if FULL else DS["benchmark_learning_budgets"]
BENCH_SPLIT = f"{ROOT}/splits/onek1k_benchmark_200_donors.csv"

# The JSON adapter lets the existing scripts retain their standalone CLI defaults.
PROTOCOL = {key: config[key] for key in ("seed", "bootstrap_draws", "pca_dimensions", "n_hvg", "detection_fraction",
                                         "probe_c", "probe_class_weight")}
PROTOCOL.update(learning_draws=DS["learning_draws"], learning_budgets=BUDGETS, pca_chunk_rows=CHUNK)
if not HIHA:
    PROTOCOL.update(full_donors=DS["full_donors"], full_cells=DS["full_cells"], evaluation_donors=DONORS, evaluation_cells=N_CELLS,
                    pilot_donors=DS["prior_donor_count"] + sum(DS["benchmark_donors"]),
                    sensitivity_minimums=DS["sensitivity_minimums"], benchmark_donors=DS["benchmark_donors"],
                    benchmark_cells_per_donor=DS["benchmark_cells_per_donor"])
else:
    PROTOCOL.update(sensitivity_levels=[level for level in DS["sensitivity_levels"] if level in LEVELS],
                    sensitivity_stronger_c=DS["sensitivity_stronger_c"], sensitivity_weights=DS["sensitivity_weights"])

PY = f'conda run --no-capture-output -n {shlex.quote(config["analysis_env"])} python -u'
COMMON = ["scripts/shared/protocol.py", "envs/environment.yaml"]
O_FULL = "scripts.onek1k.full"
O_BENCH = "scripts.onek1k.benchmark_200_donors"
O_SMOKE = "scripts.onek1k.smoke_test"
H_FULL = "scripts.HIHA.full_frozen"
H_TUNE = "scripts.HIHA.fine_tuning"

def source(module, *dependencies):
    return [name.replace(".", "/") + ".py" for name in (module, *dependencies)]

def threads_for(tier):
    return config["resources"][tier]["threads"]

def request(tier):
    values = {key: value for key, value in config["resources"][tier].items() if key != "threads"}
    if tier == "frozen" and config["frozen"]["device"] == "cpu":
        values.pop("gpu", None)
    gpu = values.get("gpu", 0)
    partition = config["partitions"]["gpu" if gpu else "cpu"]
    if partition:
        values["slurm_partition"] = partition
    if config["slurm_account"]:
        values["slurm_account"] = config["slurm_account"]
    if gpu and config.get("gpu_model"):
        values["gpu_model"] = config["gpu_model"]
    return values

def checkpoint_files(method):
    return [f"{CHECKPOINTS[method]}/{name}" for name in MODEL_FILES]

def paths(root, names):
    return [f"{root}/{name}" for name in names]

def pca_dims(method):
    return DIMS if method == "pca" else [512]

def save_config(path, values):
    from pathlib import Path

    target = Path(path)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    temporary.replace(target)

# Snakemake sets the BLAS thread limits per job. Keep Numba's writable cache in this run.
shell.prefix(
    f"export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; export SCFM_PROTOCOL={shlex.quote(SETTINGS)}; "
    f"export NUMBA_CACHE_DIR={shlex.quote(ROOT + '/cache/numba')} "
    f"MPLCONFIGDIR={shlex.quote(ROOT + '/cache/matplotlib')} NUMBA_NUM_THREADS=1; "
)

rule all:
    input:
        lambda w: rules.frozen.input,
        lambda w: [] if HIHA else rules.donor_evaluation.input,
        lambda w: rules.learning_curves.input,
        lambda w: rules.sensitivity.input,
        lambda w: rules.fine_tuning.input if FT_ENABLED else [],
        lambda w: rules.profiling.input,
    default_target: True

include: "workflow/rules/preprocessing.smk"
include: "workflow/rules/pca.smk"
include: "workflow/rules/scgpt.smk"
include: "workflow/rules/classification.smk"
include: "workflow/rules/learning_curves.smk"
include: "workflow/rules/sensitivity.smk"
include: "workflow/rules/fine_tuning.smk"
include: "workflow/rules/evaluation.smk"
include: "workflow/rules/visualization.smk"

rule frozen:
    input:
        rules.verify_split.output,
        FROZEN_METRICS,
        FROZEN_FIGURES,
