DONOR_OUTPUTS = []
DONOR_BENCH = []

if not HIHA:
    DONOR_MODULE = f"{O_FULL}.analyze_onek1k_donors"

    rule onek1k_donor_evaluation:
        input:
            predictions=TEST_PRED,
            donors=f"{D}/donor_split.csv" if FULL else BENCH_SPLIT,
            settings=SETTINGS,
            code=source(DONOR_MODULE, f"{O_BENCH}.plot_benchmark_200") + COMMON,
        output:
            scores=f"{D}/donor_analysis/donor_scores.csv",
            differences=f"{D}/donor_analysis/donor_paired_differences.csv",
            intervals=f"{M}/paired_donor_bootstrap.csv",
            figure=f"{F}/donor_paired_differences.png",
        params:
            draws=config["bootstrap_draws"],
            manifest="" if FULL else "--cell-manifest " + shlex.quote(BENCH_SPLIT),
        threads: threads_for("small")
        resources: **request("small")
        log: f"{L}/donor_evaluation.log"
        benchmark: f"{B}/donor_evaluation.tsv"
        shell:
            "{PY} -m {DONOR_MODULE} --data-dir {D:q} --metrics-dir {M:q} --figures-dir {F:q} "
            "--bootstrap-iterations {params.draws} {params.manifest} --skip-efficiency > {log:q} 2>&1"

    DONOR_OUTPUTS = list(rules.onek1k_donor_evaluation.output)
    DONOR_BENCH = [f"{B}/donor_evaluation.tsv"]

rule donor_evaluation:
    input: FROZEN_METRICS if HIHA else DONOR_OUTPUTS

REP_BENCH = [f"{B}/prepare_counts.tsv", f"{B}/verify_split.tsv", f"{B}/project_pca.tsv"]
REP_BENCH += expand(f"{B}/frozen/{{method}}/{{start}}.tsv", method=FROZEN, start=STARTS)
REP_BENCH += expand(f"{B}/assemble_{{method}}.tsv", method=FROZEN)
if USE_BACKED:
    REP_BENCH.append(f"{B}/fit_pca.tsv")
if not HIHA:
    REP_BENCH.append(f"{B}/benchmark_split.tsv")

BENCHMARKS = [*REP_BENCH, *PROBE_BENCH, *DONOR_BENCH, *LEARNING_BENCH, *SENSITIVITY_BENCH]
BENCHMARKS += paths(B, ("summarize_probes.tsv", "classification_figures.tsv", "umaps.tsv"))
if FT_ENABLED:
    BENCHMARKS += FT_BENCH
BENCHMARKS = sorted(set(BENCHMARKS))

rule resource_summary:
    input:
        benchmarks=BENCHMARKS,
        representations=REPS,
        shards=expand(SHARD, model=FROZEN, start=STARTS),
        fit=[f"{D}/pca_fit.npz"] if USE_BACKED else [],
        checkpoints=[f"{path}/best_model.pt" for path in CHECKPOINTS.values()],
        code="scripts/shared/resource_summary.py",
    output:
        jobs=f"{M}/workflow_resources.csv",
        representation=f"{M}/efficiency_by_representation.csv",
    params:
        root=ROOT,
        device=config["frozen"]["device"],
        fit=("--pca-fit " + shlex.quote(f"{D}/pca_fit.npz")) if USE_BACKED else "",
    threads: threads_for("small")
    resources: **request("small")
    log: f"{L}/resource_summary.log"
    shell:
        "{PY} {input.code:q} --root {params.root:q} --benchmarks {input.benchmarks:q} "
        "--representations {input.representations:q} --checkpoints {input.checkpoints:q} "
        "--shards {input.shards:q} {params.fit} --device {params.device} --jobs {output.jobs:q} --summary {output.representation:q} > {log:q} 2>&1"


rule profiling:
    input: rules.resource_summary.output
