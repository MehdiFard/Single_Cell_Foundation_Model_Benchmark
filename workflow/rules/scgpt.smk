SHARD = f"{D}/shards/{{model}}/{{start}}.h5ad"

rule frozen_shard:
    input:
        counts=COUNTS,
        raw=RAW,
        verified=rules.verify_split.output,
        checkpoint=lambda w: checkpoint_files(w.model),
        code=source("scripts.shared.run_scgpt_embeddings", "scripts.shared.onek1k_csr") + COMMON,
    output: SHARD
    wildcard_constraints:
        model="whole-human|cp",
        start="\\d+",
    params:
        model=lambda w: CHECKPOINTS[w.model],
        stop=lambda w: min(N_CELLS, int(w.start) + SHARD_ROWS),
        seed=lambda w: config["seed"] + int(w.start),
        batch=config["frozen"]["batch_size"],
        maxlen=config["frozen"]["max_length"],
        device=config["frozen"]["device"],
    threads: threads_for("frozen")
    resources: **request("frozen")
    log: f"{L}/frozen/{{model}}/{{start}}.log"
    benchmark: f"{B}/frozen/{{model}}/{{start}}.tsv"
    shell:
        "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {PY} -m scripts.shared.run_scgpt_embeddings --h5ad {input.counts:q} --model-dir {params.model:q} "
        "--device {params.device} --row-start {wildcards.start} --row-stop {params.stop} --seed {params.seed} "
        "--batch-size {params.batch} --max-length {params.maxlen} --output {output:q} > {log:q} 2>&1"


rule assemble_frozen:
    input:
        counts=COUNTS,
        shards=lambda w: expand(SHARD, model=w.model, start=STARTS),
        code=source("scripts.shared.assemble_scgpt_shards"),
    output: f"{D}/{{model}}.h5ad"
    wildcard_constraints: model="whole-human|cp"
    threads: threads_for("small")
    resources: **request("small")
    log: f"{L}/assemble_{{model}}.log"
    benchmark: f"{B}/assemble_{{model}}.tsv"
    shell:
        "{PY} -m scripts.shared.assemble_scgpt_shards --input {input.counts:q} "
        "--output {output:q} {input.shards:q} > {log:q} 2>&1"
