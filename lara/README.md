# LARA Revision Experiment

- `code/`: ranking, batching and statistical-analysis scripts.
- `configs/`: splits, model settings, weights and timing settings.
- `raw-data/`: frozen query split and input manifests.
- `raw-results/`: ranking-evidence provenance. Scoring scripts generate the local SQLite files here.
- `processed-results/`: final tables, confidence intervals and figures.

## Frozen experimental scope

The ranking study and both efficiency workloads are complete. No further
parameter or formula selection may use the held-out test queries.

The efficiency comparison intentionally uses the two endpoints relevant to
length-aware batching: ordinary source-order batches and globally length-sorted
batches. A random order is not a stronger scheduling method, and fixed-width
length buckets are an intermediate deployment trade-off rather than a method
claimed or tuned in this study. The two retained endpoints were evaluated with
identical pairs, model settings and five alternating repeats on both MS MARCO
and the public Retail workload.

## Get the source datasets

- **MS MARCO passage reranking.** Download `top1000.dev.tar.gz` and
  `qrels.dev.tsv` from [Microsoft's MS MARCO dataset page](https://microsoft.github.io/msmarco/Datasets.html).
  Extract `top1000.dev` and put both files in `raw-data/external/` for the commands below.
  Their SHA-256 checksums are listed in [Data Acquisition](DATA_ACQUISITION.md).
- **Retail QnA efficiency workload.** The
  [pinned Bitext source on Hugging Face](https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset/tree/12dd624ddcd3057382b2faad661bcda1fa869491)
  supplies the original CSV. `python3 code/prepare_retail_workload.py` downloads
  and verifies it and rebuilds `raw-data/retail_workload.sqlite3` with the 100
  queries and 169 passages used in the manuscript. For a downloaded local CSV,
  pass `--no-download --source-csv /path/to/bitext-retail-ecommerce.csv`.

This repo retains the [MS MARCO query split](raw-data/query_split.csv),
[Retail workload manifest](raw-data/retail_workload_manifest.json), and
original evaluation outputs. The public source files can be obtained directly
from the links above.

## Reproduce the manuscript results

Run from the LARA directory. See the [frozen environment](ENVIRONMENT.md) for
the CUDA, PyTorch and dependency versions used for scoring and timing.

```bash
python3 code/verify_reproducibility.py --candidates raw-data/external/top1000.dev --qrels raw-data/external/qrels.dev.tsv
python3 code/score_cross_encoder.py --candidates raw-data/external/top1000.dev --qrels raw-data/external/qrels.dev.tsv
python3 code/evaluate_rankers.py --output-dir ../lara-rerun-results/ranking
```

The scoring step uses the retained split of 1,032 tuning and 4,129 held-out
queries. The resulting scores are used to regenerate the ranking metrics and
statistical tests. Compare them with the [original ranking table](processed-results/test_aggregate_metrics.csv)
and [statistical results](processed-results/statistical_tests.csv). The reported
held-out MRR@10 is 0.4778 for LARA and 0.4773 for the standard cross-encoder.

Use fresh output directories to measure batching again. The benchmark resumes
by reusing completed repeats when the output directory already contains them.

```bash
python3 code/benchmark_batching.py --output-dir ../lara-rerun-results/ms-marco
python3 code/prepare_retail_workload.py
python3 code/benchmark_batching.py --scores raw-data/retail_workload.sqlite3 --config configs/retail_batching_benchmark.json --output-dir ../lara-rerun-results/retail
```

The manuscript's timing measurements are in the
[MS MARCO](processed-results/BATCHING_BENCHMARK_SUMMARY.json) and
[Retail](processed-results/retail/BATCHING_BENCHMARK_SUMMARY.json) summaries.
Fresh timing measurements depend on the GPU and runtime environment. See
[Experiment Code](code/README.md) for split regeneration and other options.
