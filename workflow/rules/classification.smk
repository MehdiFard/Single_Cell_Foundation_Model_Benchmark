PROBE_CODE = source(
    "scripts.shared.run_cell_type_classification", f"{O_FULL}.evaluate_onek1k_full",
    f"{O_BENCH}.evaluate_benchmark_200", f"{O_SMOKE}.evaluate_pca_dimensions",
) + COMMON
PROBE_DATA = f"{M}/probe_fits"
CLASS_FILES = ("classifier_scores.csv", "per_class_scores.csv")

if HIHA:
    HIHA_PROBE = f"{H_FULL}.evaluate_atlas"
    ATLAS_CLASS_FILES = (*CLASS_FILES, "rare_classes.csv", "unsupported_classes.csv",
                         "class_support_scores.csv", "paired_donor_bootstrap.csv", "confusion_counts.npz")
    FROZEN_METRICS = expand(f"{M}/{{level}}/{{file}}", level=LEVELS, file=ATLAS_CLASS_FILES)
    DONOR_SCORES = expand(f"{D}/donor_scores_{{level}}.csv", level=LEVELS) if FULL else []
    FROZEN_METRICS += DONOR_SCORES

    rule atlas_probe:
        input:
            features=f"{D}/{{method}}.h5ad",
            settings=[SETTINGS, ATLAS],
            code=PROBE_CODE + source(HIHA_PROBE, f"{O_FULL}.analyze_onek1k_donors"),
        output:
            csv=f"{PROBE_DATA}/{{level}}_{{method}}_{{dim}}.csv",
            predictions=f"{D}/test_{{level}}_{{method}}_{{dim}}.npy",
        params:
            size=MODE,
        wildcard_constraints:
            level="|".join(LEVELS),
            method="pca|cp|whole-human",
            dim="\\d+",
        threads: threads_for("probe")
        resources: **request("probe")
        log: f"{L}/probe/{{level}}_{{method}}_{{dim}}.log"
        benchmark: f"{B}/probe/{{level}}_{{method}}_{{dim}}.tsv"
        shell:
            "{PY} -m {HIHA_PROBE} --config {ATLAS:q} --size {params.size} "
            "{wildcards.method} --level {wildcards.level} --dimensions {wildcards.dim} > {log:q} 2>&1"

    PROBE_FITS = [
        f"{folder}/{prefix}{level}_{method}_{dim}.{suffix}"
        for level in LEVELS for method in METHODS for dim in pca_dims(method)
        for folder, prefix, suffix in ((PROBE_DATA, "", "csv"), (D, "test_", "npy"))
    ]
    PROBE_BENCH = [f"{B}/probe/{level}_{method}_{dim}.tsv"
                   for level in LEVELS for method in METHODS for dim in pca_dims(method)]

    rule summarize_probes:
        input:
            features=REPS,
            probes=PROBE_FITS,
            settings=[SETTINGS, ATLAS],
            code=PROBE_CODE + source(HIHA_PROBE, f"{O_FULL}.analyze_onek1k_donors"),
        output: FROZEN_METRICS
        threads: threads_for("small")
        resources: **request("small")
        log: f"{L}/summarize_probes.log"
        benchmark: f"{B}/summarize_probes.tsv"
        shell:
            "{PY} -m {HIHA_PROBE} --config {ATLAS:q} --size {MODE} summary > {log:q} 2>&1"

else:
    FULL_PROBE = f"{O_FULL}.evaluate_onek1k_full"
    FROZEN_METRICS = paths(M, (*CLASS_FILES, "paired_macro_f1.csv"))
    TEST_PRED = f"{D}/test_predictions.csv"
    FROZEN_METRICS.append(TEST_PRED)

    if FULL:
        rule onek1k_probe:
            input:
                features=f"{D}/{{method}}.h5ad",
                settings=SETTINGS,
                code=PROBE_CODE,
            output:
                csv=f"{PROBE_DATA}/{{method}}_{{dim}}.csv",
                predictions=f"{D}/test_{{method}}_{{dim}}.npy",
            wildcard_constraints:
                method="pca|cp|whole-human",
                dim="\\d+",
            threads: threads_for("probe")
            resources: **request("probe")
            log: f"{L}/probe/{{method}}_{{dim}}.log"
            benchmark: f"{B}/probe/{{method}}_{{dim}}.tsv"
            shell:
                "{PY} -m {FULL_PROBE} {wildcards.method} --dimensions {wildcards.dim} "
                "--data-dir {D:q} --metrics-dir {M:q} > {log:q} 2>&1"

        PROBE_FITS = [f"{folder}/{prefix}{method}_{dim}.{suffix}" for method in METHODS for dim in pca_dims(method)
                      for folder, prefix, suffix in ((PROBE_DATA, "", "csv"), (D, "test_", "npy"))]
        PROBE_BENCH = [f"{B}/probe/{method}_{dim}.tsv" for method in METHODS for dim in pca_dims(method)]

        rule summarize_probes:
            input:
                features=REPS,
                probes=PROBE_FITS,
                settings=SETTINGS,
                code=PROBE_CODE,
            output: FROZEN_METRICS
            threads: threads_for("small")
            resources: **request("small")
            log: f"{L}/summarize_probes.log"
            benchmark: f"{B}/summarize_probes.tsv"
            shell:
                "{PY} -m {FULL_PROBE} summary --data-dir {D:q} --metrics-dir {M:q} > {log:q} 2>&1"

    else:
        PROBE_BENCH = [f"{B}/summarize_probes.tsv"]
        FROZEN_METRICS.append(f"{M}/cell_type_coverage.csv")

        rule summarize_probes:
            input:
                features=REPS,
                settings=SETTINGS,
                code=PROBE_CODE,
            output: FROZEN_METRICS
            threads: threads_for("probe")
            resources: **request("probe")
            log: f"{L}/summarize_probes.log"
            benchmark: f"{B}/summarize_probes.tsv"
            shell:
                "{PY} -m {O_BENCH}.evaluate_benchmark_200 --data-dir {D:q} --metrics-dir {M:q} > {log:q} 2>&1"
