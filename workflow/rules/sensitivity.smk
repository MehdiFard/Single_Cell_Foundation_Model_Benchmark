SENSITIVITY_OUTPUTS = []
SENSITIVITY_BENCH = []

if HIHA:
    HIHA_SENS = f"{H_FULL}.run_hiha_learning_sensitivity"
    SENS_LEVELS = [level for level in DS["sensitivity_levels"] if level in LEVELS]
    SENS_BUDGETS = DS["sensitivity_budgets"]
    SENS_METHODS = ["pca", "whole-human"]
    SENS = "learning_sensitivity"
    SUBSET_PCA = [f"{D}/{SENS}/pca_10.npy", f"{D}/{SENS}/pca_10_fit.npz"]

    rule subset_pca:
        input:
            counts=COUNTS,
            raw=RAW,
            verified=rules.verify_split.output,
            settings=[ATLAS, SETTINGS],
            code=SUBSET_CODE + source(HIHA_SENS),
        output: SUBSET_PCA
        threads: threads_for("pca")
        resources: **request("pca")
        log: f"{L}/subset_pca.log"
        benchmark: f"{B}/subset_pca.tsv"
        shell:
            "{PY} -m {HIHA_SENS} prepare --config {ATLAS:q} > {log:q} 2>&1"

    SENS_FIT = "{level}_{method}_{budget}"

    rule hiha_sensitivity_fit:
        input:
            features=f"{D}/{{method}}.h5ad",
            subset=lambda w: SUBSET_PCA if w.method == "pca" and int(w.budget) == 10 else [],
            settings=[ATLAS, SETTINGS],
            code=SUBSET_CODE + source(HIHA_SENS),
        output:
            directory(f"{M}/{SENS}/{SENS_FIT}"),
            directory(f"{D}/{SENS}/{SENS_FIT}"),
        wildcard_constraints:
            level="|".join(SENS_LEVELS),
            budget="|".join(map(str, SENS_BUDGETS)),
            method="pca|whole-human",
        threads: threads_for("sensitivity")
        resources: **request("sensitivity")
        log: f"{L}/sensitivity/{SENS_FIT}.log"
        benchmark: f"{B}/sensitivity/{SENS_FIT}.tsv"
        shell:
            "{PY} -m {HIHA_SENS} fit --config {ATLAS:q} --budget {wildcards.budget} "
            "--representation {wildcards.method} --level {wildcards.level} > {log:q} 2>&1"

    rule hiha_sensitivity_report:
        input:
            fits=expand(f"{M}/{SENS}/{SENS_FIT}", level=SENS_LEVELS, method=SENS_METHODS, budget=SENS_BUDGETS),
            reference=expand(f"{M}/{{level}}/learning_curve/scores.csv", level=SENS_LEVELS),
            settings=[ATLAS, SETTINGS],
            code=source(f"{H_FULL}.report_hiha_learning_sensitivity", HIHA_SENS, f"{O_BENCH}.plot_benchmark_200") + COMMON,
        output:
            tables=paths(f"{M}/{SENS}", ("selected.csv", "per_class.csv", "optimization.csv", "trials.csv",
                         "benchmark_reproduction.csv", "budget_deltas.csv", "per_class_budget_deltas.csv", "run_report.md")),
            figure=f"{F}/{SENS}/precision_recall_changes.png",
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/sensitivity_report.log"
        benchmark: f"{B}/sensitivity_report.tsv"
        shell:
            "{PY} -m {H_FULL}.report_hiha_learning_sensitivity --config {ATLAS:q} > {log:q} 2>&1"

    if SENS_LEVELS and DS["sensitivity_enabled"]:
        if "balanced" not in DS["sensitivity_weights"] or set(DS["sensitivity_weights"]) - {"balanced", "unweighted"}:
            raise ValueError("The sensitivity comparison requires the balanced reference and supports an unweighted fit")
        if SENS_BUDGETS != [10, 64] or DS["donor_counts"][0] != 64:
            raise ValueError("The HIHA sensitivity comparison requires its audited 10- and 64-donor budgets")
        SENSITIVITY_OUTPUTS = list(rules.hiha_sensitivity_report.output)
        SENSITIVITY_BENCH = expand(f"{B}/sensitivity/{SENS_FIT}.tsv", level=SENS_LEVELS, method=SENS_METHODS, budget=SENS_BUDGETS)
        SENSITIVITY_BENCH += [f"{B}/sensitivity_report.tsv", f"{B}/subset_pca.tsv"]

elif not FULL:
    ONE_SENS = f"{O_BENCH}.run_pca_hvg_sensitivity"
    THRESHOLDS = DS["sensitivity_minimums"]
    SENS_METRICS = f"{M}/pca_hvg_sensitivity"
    SENS_FILES = ("scores", "per_class")

    rule onek1k_sensitivity_fit:
        input:
            counts=COUNTS,
            pca=PCA,
            settings=SETTINGS,
            code=SUBSET_CODE + source(ONE_SENS),
        output:
            f"{SENS_METRICS}/scores_min_{{minimum}}.csv",
            f"{SENS_METRICS}/per_class_min_{{minimum}}.csv",
        wildcard_constraints: minimum="|".join(map(str, THRESHOLDS))
        threads: threads_for("sensitivity")
        resources: **request("sensitivity")
        log: f"{L}/sensitivity/min_{{minimum}}.log"
        benchmark: f"{B}/sensitivity/min_{{minimum}}.tsv"
        shell:
            "{PY} -m {ONE_SENS} --min-detected-cells {wildcards.minimum} --data-dir {D:q} "
            "--metrics-dir {M:q} > {log:q} 2>&1"

    rule onek1k_sensitivity_report:
        input:
            fits=expand(f"{SENS_METRICS}/{{file}}_min_{{minimum}}.csv", file=SENS_FILES, minimum=THRESHOLDS),
            metrics=rules.summarize_probes.output,
            pca=PCA,
            settings=SETTINGS,
            code=SUBSET_CODE + source(ONE_SENS),
        output: paths(SENS_METRICS, ("configuration_scores.csv", "per_class_scores.csv"))
        threads: threads_for("small")
        resources: **request("small")
        log: f"{L}/sensitivity_report.log"
        benchmark: f"{B}/sensitivity_report.tsv"
        shell:
            "{PY} -m {ONE_SENS} --summarize --data-dir {D:q} --metrics-dir {M:q} > {log:q} 2>&1"

    SENSITIVITY_OUTPUTS = list(rules.onek1k_sensitivity_report.output)
    SENSITIVITY_BENCH = expand(f"{B}/sensitivity/min_{{minimum}}.tsv", minimum=THRESHOLDS)
    SENSITIVITY_BENCH.append(f"{B}/sensitivity_report.tsv")


rule sensitivity:
    input: SENSITIVITY_OUTPUTS
