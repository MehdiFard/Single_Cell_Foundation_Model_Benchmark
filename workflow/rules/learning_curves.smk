LEARNING_OUTPUTS = []
LEARNING_BENCH = []
SUBSET_CODE = PROBE_CODE + PCA_CODE + source(f"{O_BENCH}.run_donor_learning_curve")
LEARNING_INPUTS = [COUNTS, RAW, *REPS[1:]]

if HIHA or FULL:
    LEARNING_MODULE = f"{H_FULL}.run_atlas_learning" if HIHA else f"{O_FULL}.run_onek1k_full_learning_curve"
    LEARNING_CODE = SUBSET_CODE + source(LEARNING_MODULE)
    LEARNING_DRAW = f"{M}/learning_curve/draw_{{draw}}_{{budget}}.csv"
    LEARNING_BENCH = expand(f"{B}/learning/draw_{{draw}}_{{budget}}.tsv", draw=DRAWS, budget=BUDGETS)
    LEARNING_BENCH.append(f"{B}/learning_summary.tsv")

    rule learning_draw:
        input:
            features=LEARNING_INPUTS,
            verified=rules.verify_split.output,
            settings=[SETTINGS, ATLAS] if HIHA else [SETTINGS],
            code=LEARNING_CODE,
        output: LEARNING_DRAW
        params:
            args=f"--config {shlex.quote(ATLAS)} --size full" if HIHA else
                 f"--data-dir {shlex.quote(D)} --metrics-dir {shlex.quote(M)}",
            draw=lambda w: int(w.draw) - 1,
            draw_flag="--draw" if HIHA else "--replicate",
        wildcard_constraints:
            draw="|".join(map(str, DRAWS)),
            budget="|".join(map(str, BUDGETS)),
        threads: threads_for("learning")
        resources: **request("learning")
        log: f"{L}/learning/draw_{{draw}}_{{budget}}.log"
        benchmark: f"{B}/learning/draw_{{draw}}_{{budget}}.tsv"
        shell:
            "{PY} -m {LEARNING_MODULE} {params.args} {params.draw_flag} {params.draw} "
            "--budget {wildcards.budget} > {log:q} 2>&1"

    LEARNING_FOLDERS = [f"{level}/learning_curve" for level in LEVELS] if HIHA else ["learning_curve"]
    LEARNING_PLOTS = [f"{F}/{level}/donor_learning_curve.png" for level in LEVELS] if HIHA else [f"{F}/donor_learning_curve.png"]

    rule learning_summary:
        input:
            draws=expand(LEARNING_DRAW, draw=DRAWS, budget=BUDGETS),
            metrics=rules.summarize_probes.output,
            split=[f"{M}/split_summary.csv"] if HIHA else [],
            settings=[SETTINGS, ATLAS] if HIHA else [SETTINGS],
            code=LEARNING_CODE,
        output:
            [f"{M}/{folder}/{file}" for folder in LEARNING_FOLDERS for file in ("scores.csv", "summary.csv")],
            LEARNING_PLOTS,
        params:
            args=f"--config {shlex.quote(ATLAS)} --summary" if HIHA else
                 f"--data-dir {shlex.quote(D)} --metrics-dir {shlex.quote(M)} --figure {shlex.quote(LEARNING_PLOTS[0])} --summarize",
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/learning_summary.log"
        benchmark: f"{B}/learning_summary.tsv"
        shell:
            "{PY} -m {LEARNING_MODULE} {params.args} > {log:q} 2>&1"

    LEARNING_OUTPUTS = list(rules.learning_summary.output)

else:
    BENCH_LEARN = f"{O_BENCH}.run_donor_learning_curve"

    rule benchmark_learning_draw:
        input:
            features=LEARNING_INPUTS,
            endpoint=f"{M}/classifier_scores.csv",
            settings=SETTINGS,
            code=SUBSET_CODE,
        output: f"{M}/{{curve}}/draw_{{draw}}.csv"
        params:
            draw=lambda w: int(w.draw) - 1,
            filtered=lambda w: "--filter-hvgs" if w.curve.endswith("1pct") else "",
        wildcard_constraints:
            curve="learning_curve|learning_curve_hvg_1pct",
            draw="|".join(map(str, DRAWS)),
        threads: threads_for("learning")
        resources: **request("learning")
        log: f"{L}/{{curve}}/draw_{{draw}}.log"
        benchmark: f"{B}/{{curve}}/draw_{{draw}}.tsv"
        shell:
            "{PY} -m {BENCH_LEARN} --metrics-dir {M:q} --data-dir {D:q} "
            "--replicate {params.draw} {params.filtered} > {log:q} 2>&1"

    rule benchmark_learning_summary:
        input:
            draws=lambda w: expand(f"{M}/{{curve}}/draw_{{draw}}.csv", curve=w.curve, draw=DRAWS),
            endpoint=f"{M}/classifier_scores.csv",
            reference=lambda w: [f"{M}/pca_hvg_sensitivity/configuration_scores.csv",
                                 f"{M}/learning_curve/scores.csv"] if w.curve.endswith("1pct") else [],
            settings=SETTINGS,
            code=SUBSET_CODE,
        output:
            scores=f"{M}/{{curve}}/scores.csv",
            summary=f"{M}/{{curve}}/summary.csv",
            figure=f"{F}/{{curve}}/donor_learning_curve.png",
        params:
            filtered=lambda w: "--filter-hvgs" if w.curve.endswith("1pct") else "",
        wildcard_constraints: curve="learning_curve|learning_curve_hvg_1pct"
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/{{curve}}/summary.log"
        benchmark: f"{B}/{{curve}}/summary.tsv"
        shell:
            "{PY} -m {BENCH_LEARN} --metrics-dir {M:q} --data-dir {D:q} "
            "--summarize --figure {output.figure:q} {params.filtered} > {log:q} 2>&1"

    CURVES = ["learning_curve", "learning_curve_hvg_1pct"]
    LEARNING_OUTPUTS = expand(f"{M}/{{curve}}/summary.csv", curve=CURVES)
    LEARNING_BENCH = expand(f"{B}/{{curve}}/draw_{{draw}}.tsv", curve=CURVES, draw=DRAWS)
    LEARNING_BENCH += expand(f"{B}/{{curve}}/summary.tsv", curve=CURVES)


rule learning_curves:
    input: LEARNING_OUTPUTS
