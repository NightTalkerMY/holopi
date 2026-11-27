# LARA Experiment Code

## One-command verification and reproduction

Verify every retained count and optional external-input checksum:

```bash
python3 code/reproduce_lara.py \
  --candidates /path/to/top1000.dev \
  --qrels /path/to/qrels.dev.tsv
```

Add `--evidence /path/to/lara-ranking-evidence.sqlite3.zip` to regenerate all
ranking tables from the separately retained compact evidence artifact without
rerunning the cross-encoder. Add `--full-gpu` to rerun query preparation,
cross-encoder scoring, ranking evaluation and the repeated MS MARCO batching
benchmark. Add `--retail` to rebuild and benchmark the public Retail workload.

Build the portable code, provenance and retained-results package with:

```bash
python3 code/build_release_package.py
```

## Query filtering and partitioning

Reproduce the retained 1,000-candidate/exactly-one-relevant filter and create a
deterministic query-level tuning/test split:

```bash
python3 prepare_query_split.py \
  --candidates "/path/to/ms_macro/top1000.dev" \
  --qrels "/path/to/ms_macro/qrels.dev.tsv"
```

The script writes only query IDs and audit metadata under `../raw-data/`; it
does not copy the public benchmark passages.

## Cross-encoder scoring

After installing the CUDA build of PyTorch and `requirements.txt`, run once:

```bash
python3 score_cross_encoder.py \
  --candidates "/path/to/ms_macro/top1000.dev" \
  --qrels "/path/to/ms_macro/qrels.dev.tsv"
```

The default batch size is 128. If CUDA memory is exhausted, rerun the identical
command with `--batch-size 64`; the SQLite checkpoint resumes from the last
committed batch. Inspect progress without loading the model using:

```bash
python3 score_cross_encoder.py \
  --candidates "/path/to/ms_macro/top1000.dev" \
  --qrels "/path/to/ms_macro/qrels.dev.tsv" \
  --status-only
```

## Ranking evaluation

After cross-encoder scoring reports `complete: true`, install SciPy from the
updated requirements and run:

```bash
python3 evaluate_rankers.py
```

This resumably creates within-pool BM25 scores, selects LARA, interpolation
and RRF parameters on the tuning queries, evaluates the frozen settings on the
test queries, and writes per-query metrics and paired tests under
`../processed-results/`.

## Guarded-anchor exploration

The existing test split has already been observed and must not be used to
develop another formula. Explore the predefined scale-aware guarded anchor on
the tuning queries only:

```bash
python3 explore_guarded_anchor.py
```

The script uses deterministic five-fold cross-validation and records zero test
queries accessed. A configuration is selected only when it improves MRR@10 in
at least four folds, does not materially reduce Recall@10, and produces more
query wins than losses.

## Repeated batching benchmark

Run the fixed 200-query RTX benchmark after the score database is complete:

```bash
python3 benchmark_batching.py
```

It compares source-order and length-sorted batches of 32 over five alternating
repeats, records padding, throughput, query latency, peak VRAM and an attention
cost estimate, and performs a paired latency test. Each method/repeat is
checkpointed in CSV and safely skipped after interruption. Check progress with
`python3 benchmark_batching.py --status-only`.

## Retail QnA efficiency workload

Build the deterministic public Bitext retail-ecommerce workload and run the
same five-repeat benchmark in a separate output directory:

```bash
python3 code/prepare_retail_workload.py
python3 code/benchmark_batching.py \
  --scores raw-data/retail_workload.sqlite3 \
  --config configs/retail_batching_benchmark.json \
  --output-dir processed-results/retail
```

The preparation script downloads a pinned CDLA-Sharing-1.0 source revision,
verifies its SHA-256 hash and deterministically creates 100 queries crossed
with 169 fixed passages (16,900 pairs). It does not use the historical private
PUMA Chroma database.

## Export ranking evidence

On the machine holding the complete score and lexical-feature databases, run:

```bash
python3 code/export_ranking_evidence.py
```

This creates an ignored compressed artifact containing all 5,161,000 candidate
IDs, labels, cross-encoder scores/ranks and local BM25 scores/ranks without
copying public passage text. Commit only
`raw-results/ranking_evidence_manifest.json`; retain the ZIP as the separate
upon-request artifact. Verify that the compact artifact can regenerate the
ranking outputs with:

```bash
python3 code/evaluate_exported_evidence.py
```

