rule protocol:
    output:
        SETTINGS
    params:
        settings=json.dumps(PROTOCOL, sort_keys=True)
    run:
        save_config(output[0], json.loads(params.settings))


if HIHA:
    ATLAS_CONFIG = dict(
        raw=RAW, processed=f"{ROOT}/data", metrics=f"{ROOT}/metrics", figures=f"{ROOT}/figures",
        full_run="full_frozen", donor_column=DS["donor_column"], batch_column=DS["batch_column"],
        levels=LEVELS, split_levels=DS["split_levels"], donor_counts=DS["donor_counts"], full_cells=DS["full_cells"],
        detection_fraction=config["detection_fraction"], seed=config["seed"], pca_chunk_rows=CHUNK,
        pca_dimensions=DIMS, learning_donor_sizes=BUDGETS, learning_draws=DS["learning_draws"],
        bootstrap_draws=config["bootstrap_draws"], checkpoints=CHECKPOINTS,
    )
    FULL_DATA, FULL_METRICS = f"{ROOT}/data/full_frozen", f"{ROOT}/metrics/full_frozen"
    AUDIT = ["dataset.json", "split_summary.csv", "split_label_coverage.csv", "batch_coverage.csv", "vocabulary_coverage.csv"]

    rule atlas_config:
        output:
            ATLAS
        params:
            settings=json.dumps(ATLAS_CONFIG, sort_keys=True)
        run:
            save_config(output[0], json.loads(params.settings))

    rule prepare_hiha:
        input:
            raw=RAW,
            settings=ATLAS,
            vocab=[f"{folder}/vocab.json" for folder in CHECKPOINTS.values()],
            code=source(f"{H_FULL}.prepare_atlas", f"{O_SMOKE}.make_onek1k_smoke_split") + COMMON,
        output:
            full=f"{FULL_DATA}/counts.h5ad",
            donors=f"{FULL_DATA}/donor_split.csv",
            audit=paths(FULL_METRICS, AUDIT),
        threads: threads_for("prepare")
        resources: **request("prepare")
        log: f"{L}/prepare_counts.log"
        benchmark: f"{B}/prepare_counts.tsv"
        shell:
            "{PY} -m {H_FULL}.prepare_atlas --config {input.settings:q} --full-only > {log:q} 2>&1"

else:
    SPLIT_MODULE = f"{O_SMOKE}.make_onek1k_smoke_split"

    rule onek1k_benchmark_split:
        input:
            raw=RAW,
            metadata=DS["metadata"],
            excluded=DS["prior_donor_manifest"],
            code=source(SPLIT_MODULE),
        output: BENCH_SPLIT
        params:
            donors=DS["benchmark_donors"],
            cells=DS["benchmark_cells_per_donor"],
            seed=config["seed"],
        threads: threads_for("small")
        resources: **request("small")
        log: f"{L}/benchmark_split.log"
        benchmark: f"{B}/benchmark_split.tsv"
        shell:
            "{PY} -m {SPLIT_MODULE} --h5ad {input.raw:q} --metadata {input.metadata:q} --exclude-manifest {input.excluded:q} "
            "--seed {params.seed} --split-donors {params.donors} --cells-per-donor {params.cells} "
            "--output {output:q} > {log:q} 2>&1"

    if FULL:
        rule prepare_onek1k:
            input:
                raw=RAW,
                metadata=DS["metadata"],
                manifests=[DS["prior_donor_manifest"], BENCH_SPLIT],
                settings=SETTINGS,
                code=source(f"{O_FULL}.prepare_onek1k_full", SPLIT_MODULE, "scripts.shared.onek1k_csr") + COMMON,
            output:
                counts=COUNTS,
                donors=f"{D}/donor_split.csv",
                coverage=f"{M}/split_coverage.csv",
            threads: threads_for("prepare")
            resources: **request("prepare")
            log: f"{L}/prepare_counts.log"
            benchmark: f"{B}/prepare_counts.tsv"
            shell:
                "{PY} -m {O_FULL}.prepare_onek1k_full --h5ad {input.raw:q} --metadata {input.metadata:q} "
                "--manifests {input.manifests:q} --data-dir {D:q} --metrics-dir {M:q} > {log:q} 2>&1"
    else:
        rule prepare_onek1k:
            input:
                raw=RAW,
                manifest=BENCH_SPLIT,
                code=source(f"{O_SMOKE}.prepare_onek1k_smoke_counts", SPLIT_MODULE, "scripts.shared.onek1k_csr"),
            output: COUNTS
            threads: threads_for("prepare")
            resources: **request("prepare")
            log: f"{L}/prepare_counts.log"
            benchmark: f"{B}/prepare_counts.tsv"
            shell:
                "{PY} -m {O_SMOKE}.prepare_onek1k_smoke_counts --h5ad {input.raw:q} "
                "--manifest {input.manifest:q} --output {output:q} > {log:q} 2>&1"


rule verify_split:
    input:
        counts=COUNTS,
        raw=RAW,
        code="scripts/shared/check_counts.py",
    output: f"{M}/verified_split.json"
    params:
        cells=N_CELLS,
        donors=DS["donor_counts"] if HIHA else (
            list(DS["full_donors"].values()) if FULL else DONORS),
    threads: threads_for("small")
    resources: **request("small")
    log: f"{L}/verify_split.log"
    benchmark: f"{B}/verify_split.tsv"
    shell:
        "{PY} {input.code:q} --counts {input.counts:q} --cells {params.cells} "
        "--donors {params.donors} --output {output:q} > {log:q} 2>&1"
