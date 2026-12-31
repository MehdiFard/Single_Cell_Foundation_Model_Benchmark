PLOT_FILES = ("pca_checkpoint_comparison.png", "per_class_f1.png", "confusion_matrices.png")
PLOT_MODULE = f"{O_BENCH}.plot_benchmark_200"
PLOT_CODE = source(PLOT_MODULE, f"{O_SMOKE}.plot_smoke_representations",
                   f"{O_SMOKE}.plot_smoke_classification") + COMMON

if HIHA:
    PLOT_ATLAS = f"{H_FULL}.plot_atlas"
    atlas_plot_files = (*PLOT_FILES, "donor_paired_differences.png") if FULL else PLOT_FILES

    rule classification_figures:
        input:
            metrics=rules.summarize_probes.output,
            pca=PCA,
            settings=[ATLAS, SETTINGS],
            code=PLOT_CODE + source(PLOT_ATLAS, f"{O_FULL}.analyze_onek1k_donors"),
        output:
            expand(f"{F}/{{level}}/{{file}}", level=LEVELS, file=atlas_plot_files),
            paths(F, ("pca_scree.png", "annotation_resolution_comparison.png")),
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/classification_figures.log"
        benchmark: f"{B}/classification_figures.tsv"
        shell:
            "{PY} -m {PLOT_ATLAS} --config {ATLAS:q} --size {MODE} classification > {log:q} 2>&1"

    rule representation_umaps:
        input:
            features=REPS,
            settings=ATLAS,
            code=PLOT_CODE + source(PLOT_ATLAS),
        output: expand(f"{F}/{{level}}/representation_umaps.png", level=LEVELS)
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/umaps.log"
        benchmark: f"{B}/umaps.tsv"
        shell:
            "{PY} -m {PLOT_ATLAS} --config {ATLAS:q} --size {MODE} umap > {log:q} 2>&1"

else:
    STUDY = "OneK1K · " + ("full cohort" if FULL else "200 donors")

    rule classification_figures:
        input:
            metrics=rules.summarize_probes.output,
            pca=PCA,
            settings=SETTINGS,
            code=PLOT_CODE,
        output: paths(F, (*PLOT_FILES, "pca_scree.png"))
        params: study=STUDY
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/classification_figures.log"
        benchmark: f"{B}/classification_figures.tsv"
        shell:
            "{PY} -m {PLOT_MODULE} --stage plots --data-dir {D:q} --metrics-dir {M:q} "
            "--output-dir {F:q} --study {params.study:q} > {log:q} 2>&1"

    rule representation_umaps:
        input:
            features=REPS,
            scores=f"{M}/classifier_scores.csv",
            settings=SETTINGS,
            code=PLOT_CODE,
        output: f"{F}/representation_umaps.png"
        params:
            study=STUDY,
            test_cells="--umap-test-cells 12500" if FULL else "",
        threads: threads_for("plots")
        resources: **request("plots")
        log: f"{L}/umaps.log"
        benchmark: f"{B}/umaps.tsv"
        shell:
            "{PY} -m {PLOT_MODULE} --stage umap --data-dir {D:q} --metrics-dir {M:q} "
            "--output-dir {F:q} --study {params.study:q} {params.test_cells} > {log:q} 2>&1"

FROZEN_FIGURES = [*rules.classification_figures.output, *rules.representation_umaps.output]
