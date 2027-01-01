PCA_MODULE = "scripts.shared.run_filtered_pca_backed"
PCA_CODE = source(PCA_MODULE, "scripts.shared.run_pca_baseline", "scripts.shared.onek1k_csr") + COMMON

if USE_BACKED:
    rule fit_pca:
        input:
            counts=COUNTS,
            raw=RAW,
            verified=rules.verify_split.output,
            settings=SETTINGS,
            code=PCA_CODE,
        output: f"{D}/pca_fit.npz"
        params: chunk=CHUNK
        threads: threads_for("pca")
        resources: **request("pca")
        log: f"{L}/fit_pca.log"
        benchmark: f"{B}/fit_pca.tsv"
        shell:
            "{PY} -m {PCA_MODULE} --input {input.counts:q} --chunk-rows {params.chunk} "
            "--fit-only --output {output:q} > {log:q} 2>&1"

    rule project_pca:
        input:
            counts=COUNTS,
            raw=RAW,
            fit=rules.fit_pca.output,
            settings=SETTINGS,
            code=PCA_CODE,
        output: PCA
        params: chunk=CHUNK
        threads: threads_for("pca")
        resources: **request("pca")
        log: f"{L}/project_pca.log"
        benchmark: f"{B}/project_pca.tsv"
        shell:
            "{PY} -m {PCA_MODULE} --input {input.counts:q} --chunk-rows {params.chunk} "
            "--from-fit {input.fit:q} --output {output:q} > {log:q} 2>&1"
else:
    rule project_pca:
        input:
            counts=COUNTS,
            verified=rules.verify_split.output,
            code=source("scripts.shared.run_pca_baseline"),
        output: PCA
        params:
            hvg=config["n_hvg"],
            seed=config["seed"],
        threads: threads_for("pca")
        resources: **request("pca")
        log: f"{L}/project_pca.log"
        benchmark: f"{B}/project_pca.tsv"
        shell:
            "{PY} -m scripts.shared.run_pca_baseline --h5ad {input.counts:q} --output {output:q} "
            "--n-hvg {params.hvg} --n-components 512 --svd-solver full --seed {params.seed} > {log:q} 2>&1"
