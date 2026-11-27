# Public data acquisition

## MS MARCO passage reranking development set

The authoritative Microsoft MS MARCO dataset page is:

https://microsoft.github.io/msmarco/Datasets

Download the passage-ranking files named `top1000.dev.tar.gz` and
`qrels.dev.tsv`. The official page identifies `top1000.dev` as the 6,668,967-row
top-1,000 development candidate set and `qrels.dev.tsv` as the development
relevance judgments. The candidate archive is currently linked by Microsoft at:

https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/top1000.dev.tar.gz

The development judgments are currently linked by Microsoft at:

https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/qrels.dev.tsv

After extraction, verify the exact inputs used here:

```text
11074c610104831a472788b43f0babad4dcf6c3b512ffa35c5398182534531a4  top1000.dev
a1befe0a99974b166b9e09408ccccae471fda5df4953fd6dd86ce4caac691752  qrels.dev.tsv
```

Use `shasum -a 256` on macOS/Linux or `Get-FileHash -Algorithm SHA256` in
PowerShell. The public benchmark files are not redistributed in this package.
Use is subject to the terms stated on Microsoft's dataset page.

## Retail workload

`code/prepare_retail_workload.py` downloads the pinned public Bitext
retail-ecommerce source revision recorded in `configs/retail_workload.json`,
verifies its source hash and deterministically constructs the retained 100-query,
169-passage workload.
