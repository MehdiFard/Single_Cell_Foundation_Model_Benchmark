FT_OUTPUTS = []
FT_BENCH = []
FT_ENABLED = HIHA and DS["fine_tuning"]["enabled"] and DS["fine_tuning"]["level"] in LEVELS

if FT_ENABLED:
    FT_BASE = DS["fine_tuning"]
    if (FT_BASE["training_donors"], FT_BASE["training_draw"], FT_BASE["level"]) != (10, 0, "AIFI_L3"):
        raise ValueError("The audited HIHA fine-tuning comparators use AIFI_L3 and the first 10-donor draw")
    FT_SIZE = MODE
    FT_JSON = dict(FT_BASE, atlas_config=ATLAS, checkpoint=CHECKPOINTS["whole-human"],
                   output_subdir="fine_tuning", models_root=f"{ROOT}/models",
                   seed=config["seed"], epoch_metric_subdir="epoch_metrics")
    FD, FM, FF, FC = [f"{ROOT}/{kind}/fine_tuning/{FT_SIZE}" for kind in ("data", "metrics", "figures", "models")]
    FT_TOKENS = f"{FD}/tokens"
    FT_STAGE = f"{H_TUNE}.run_hiha_finetuning"
    FT_PREPARE = f"{H_TUNE}.prepare_hiha_finetuning"
    FT_EVAL = f"{H_TUNE}.evaluate_hiha_finetuning"
    FT_FINAL = f"{H_TUNE}.finalize_hiha_finetuning"
    FT_CODE = PROBE_CODE + source(FT_PREPARE, f"{H_FULL}.evaluate_atlas", f"{H_FULL}.prepare_atlas", "scripts.shared.onek1k_csr")

    rule finetune_config:
        output: FT_CONFIG
        params: settings=json.dumps(FT_JSON, sort_keys=True)
        run:
            save_config(output[0], json.loads(params.settings))

    rule finetune_tokens:
        input:
            counts=f"{FULL_DATA}/counts.h5ad",
            raw=RAW,
            donors=f"{FULL_DATA}/donor_split.csv",
            settings=[FT_CONFIG, ATLAS],
            checkpoint=checkpoint_files("whole-human")[:2],
            code=FT_CODE,
        output:
            tokens=directory(FT_TOKENS),
            metrics=f"{FM}/tokenization.json",
        threads: threads_for("prepare")
        resources: **request("prepare")
        log: f"{L}/fine_tuning/tokenize.log"
        benchmark: f"{B}/fine_tuning/tokenize.tsv"
        shell:
            "{PY} -m {FT_PREPARE} --config {FT_CONFIG:q} --size {FT_SIZE} > {log:q} 2>&1"

    FT_TRAIN_METRICS = paths(FM, ("training_configuration.json", "model_selection.json", "epoch_history.csv"))

    rule finetune_train:
        input:
            tokens=rules.finetune_tokens.output,
            settings=[FT_CONFIG, ATLAS],
            checkpoint=checkpoint_files("whole-human"),
            code=FT_CODE + source(FT_STAGE),
        output:
            checkpoints=directory(FC),
            metrics=FT_TRAIN_METRICS,
        threads: threads_for("train")
        resources: **request("train")
        log: f"{L}/fine_tuning/train.log"
        benchmark: f"{B}/fine_tuning/train.tsv"
        shell:
            "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {PY} -m {FT_STAGE} train --config {FT_CONFIG:q} --size {FT_SIZE} > {log:q} 2>&1"

    FT_SPLITS = ["train", "validation", "test"]
    FT_REPS = ["pca", "frozen", "tuned"]

    rule finetune_extract:
        input:
            tokens=rules.finetune_tokens.output,
            training=rules.finetune_train.output,
            settings=[FT_CONFIG, ATLAS],
            vocab=checkpoint_files("whole-human")[:2],
            code=FT_CODE + source(FT_STAGE),
        output:
            embeddings=f"{FD}/embeddings/{{split}}.npy",
            heads=f"{FD}/embeddings/{{split}}_head.npy",
            profile=f"{FM}/embedding_extraction_{{split}}.json",
        wildcard_constraints: split="train|validation|test"
        threads: threads_for("extract")
        resources: **request("extract")
        log: f"{L}/fine_tuning/extract_{{split}}.log"
        benchmark: f"{B}/fine_tuning/extract_{{split}}.tsv"
        shell:
            "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {PY} -m {FT_STAGE} extract --config {FT_CONFIG:q} --size full "
            "--split {wildcards.split} > {log:q} 2>&1"

    EXTRACT_FILES = expand(f"{FD}/embeddings/{{split}}{{kind}}.npy", split=FT_SPLITS, kind=["", "_head"])
    EXTRACT_FILES += expand(f"{FM}/embedding_extraction_{{split}}.json", split=FT_SPLITS)
    FT_BASELINES = {"pca": SUBSET_PCA, "frozen": [f"{D}/whole-human.h5ad"], "tuned": EXTRACT_FILES}

    rule finetune_probe:
        input:
            counts=COUNTS,
            tokens=rules.finetune_tokens.output,
            features=lambda w: FT_BASELINES[w.representation],
            reference=lambda w: [f"{M}/learning_curve/draw_{FT_BASE['training_draw'] + 1}_{FT_BASE['training_donors']}.csv"]
                                 if w.representation in ("pca", "frozen") else [],
            settings=[FT_CONFIG, ATLAS, SETTINGS],
            code=FT_CODE + source(FT_EVAL),
        output:
            predictions=f"{FD}/{{representation}}_probe_test.npy",
            metrics=f"{FM}/{{representation}}_probe_scores.csv",
            resources=f"{FM}/{{representation}}_probe_resources.json",
        wildcard_constraints: representation="pca|frozen|tuned"
        threads: threads_for("probe")
        resources: **request("probe")
        log: f"{L}/fine_tuning/probe_{{representation}}.log"
        benchmark: f"{B}/fine_tuning/probe_{{representation}}.tsv"
        shell:
            "{PY} -m {FT_EVAL} probe --config {FT_CONFIG:q} --representation {wildcards.representation} > {log:q} 2>&1"

    FT_PROBES = expand(f"{FD}/{{key}}_probe_test.npy", key=FT_REPS)
    FT_PROBES += expand(f"{FM}/{{key}}_probe_{{name}}", key=FT_REPS, name=["scores.csv", "resources.json"])

    rule finetune_evaluate:
        input:
            counts=COUNTS,
            tokens=rules.finetune_tokens.output,
            training=rules.finetune_train.output,
            probes=FT_PROBES,
            extraction=EXTRACT_FILES,
            settings=[FT_CONFIG, ATLAS],
            code=FT_CODE + source(FT_EVAL, f"{H_FULL}.plot_atlas"),
        output:
            metrics=paths(FM, ("embedding_extraction.csv", "test_scores.csv", "per_class_scores.csv",
                               "confusion_counts.npz", "runtime_and_memory.csv", "run_report.md")),
            figures=paths(FF, ("test_performance.png", "training_curves.png", "confusion_matrices.png")),
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/fine_tuning/evaluate.log"
        benchmark: f"{B}/fine_tuning/evaluate.tsv"
        shell:
            "{PY} -m {FT_EVAL} report --config {FT_CONFIG:q} > {log:q} 2>&1"

    FT_TIMING = paths(B, ("subset_pca.tsv", "assemble_whole-human.tsv", "fine_tuning/tokenize.tsv", "fine_tuning/train.tsv"))
    FT_TIMING += expand(f"{B}/fine_tuning/extract_{{split}}.tsv", split=FT_SPLITS)
    FT_TIMING += expand(f"{B}/fine_tuning/probe_{{key}}.tsv", key=FT_REPS)
    FT_TIMING += expand(f"{B}/frozen/whole-human/{{start}}.tsv", start=STARTS)

    rule finetune_finalize:
        input:
            counts=COUNTS,
            donors=f"{D}/donor_split.csv",
            tokens=rules.finetune_tokens.output,
            training=rules.finetune_train.output,
            evaluated=rules.finetune_evaluate.output,
            probes=FT_PROBES,
            extraction=EXTRACT_FILES,
            references=[*SUBSET_PCA, f"{D}/whole-human.h5ad", CHECKPOINTS["whole-human"] + "/best_model.pt"],
            benchmarks=FT_TIMING,
            settings=[FT_CONFIG, ATLAS, SETTINGS],
            code=FT_CODE + source(FT_FINAL, f"{H_TUNE}.profile_hiha_finetuning", f"{H_TUNE}.workflow_profile"),
        output:
            directory(f"{FD}/final_evaluation"),
            directory(f"{FM}/final_evaluation"),
            directory(f"{FF}/final_evaluation"),
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/fine_tuning/finalize.log"
        benchmark: f"{B}/fine_tuning/finalize.tsv"
        shell:
            "{PY} -m {FT_FINAL} --config {FT_CONFIG:q} --benchmarks {B:q} > {log:q} 2>&1"

    FT_OUTPUTS = list(rules.finetune_finalize.output)
    FT_BENCH = FT_TIMING + paths(B, ("fine_tuning/evaluate.tsv", "fine_tuning/finalize.tsv"))

rule fine_tuning:
    input: FT_OUTPUTS if FT_ENABLED else []
