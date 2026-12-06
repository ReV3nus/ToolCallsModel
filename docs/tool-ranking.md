# Tool ranking and filtering (Extension 1)

`rank_tools.py` ranks each request's candidate tools and can pass only the most relevant ones to the unchanged SFT generator. It uses only Python's standard library, and none of its rankers are trained. Ranking all 6,000 dev requests takes about 10 seconds (about 1 minute with 24 added tools per request).

## Method

**Tool text.** A tool is represented by the words of its name, description, parameter names and parameter descriptions. Names and parameter names count twice. Text is processed with `simple-baseline.py`'s tokenizer, which handles lower-casing, splitting snake_case and camelCase, stop words and light stemming.

**Rankers.** IDF statistics come from the 4,183 distinct training tools only.

| Ranker | Score for a tool |
|---|---|
| `original`, `random` | Dataset order, or a seeded shuffle (reference points only) |
| `overlap` | Sum of IDF weights of request words found in the tool text (the simple baseline's rule) |
| `bm25` | Okapi BM25 between the whole request and the tool text (k1 = 1.2, b = 0.75) |
| `clause` (**default**) | The request is split into clauses with the simple baseline's splitter, and BM25 is scored per clause. A tool's score is its best clause score divided by that clause's top score, plus 0.1 × its normalized whole-request score to break ties. The best tool for *every* sub-request therefore scores about 1. |

`clause` exists because of the M3 finding that fixed top-k filtering loses mainly requests needing several distinct tools. A whole-request score lets the tool for the main clause crowd out the tool for a secondary clause, such as "…and also find the distance".

**Filters** decide which ranked tools reach the generator. Kept tools stay in their original relative order, so ordering does not change between conditions.

| Filter | Keeps |
|---|---|
| `all` | Every candidate (no filtering) |
| `topk:K` | The K highest-ranked tools |
| `rel:T` | Tools scoring at least T × the top score (at least one) |
| `safe:T` (**recommended, T = 0.1**) | Like `rel:T`, but keeps *every* tool when some clause of the request shares no word with any candidate |

The `safe` rule targets the main lexical failure. When a clause has no word overlap with any tool, for example "how far is it" against `measure_distance`, the ranker has no evidence about that sub-request, so it does not filter.

**Crowded-pool stress test.** `--add-random N` inserts N random training tools at seeded random positions into every request. Tools whose names are already candidates are skipped. This mirrors the "+24 random training tools" setting from the M3 experiments. It is applied to every dev/test request, not a sample, and is deterministic for a given `--seed` (default 5300).

**No answer leakage.** Rankers and filters receive only `query` and `tools`. Gold `answers` are read only by the metric code. A unit test checks that changing the answers leaves the ranking unchanged.

## Usage

From the repository root, with `data/xlam_full_v1/` prepared:

```powershell
# Compare rankers (dev only for choices)
python rank_tools.py sweep --split dev
python rank_tools.py sweep --split dev --add-random 24

# Ranking and filter metrics for one ranker; optional JSON report
python rank_tools.py evaluate --split dev --ranker clause --keep all topk:3 topk:8 safe:0.1 --output analysis/ranking_dev.json

# Write filtered splits for the SFT generator
python rank_tools.py filter --split dev test --ranker clause --keep safe:0.1 --output data/filtered/clause_safe0.1
python rank_tools.py filter --split dev test --add-random 24 --keep all     --output data/filtered/plus24_all
python rank_tools.py filter --split dev test --add-random 24 --keep safe:0.1 --output data/filtered/plus24_safe0.1

# Tests
python -m unittest tests.test_rank_tools -v
```

`filter` writes `{split}.jsonl` (same format as the source, with exact numeric literals preserved), a copy of `metadata.jsonl`, `filter_summary.json`, and, if `configs/strong-baseline.json` exists (branch `baseline2`), a `strong-baseline.json` whose `data_dir` points at the filtered folder. The SFT model then runs unchanged:

```powershell
.venv/Scripts/python strong_baseline.py predict --config data/filtered/clause_safe0.1/strong-baseline.json --adapter runs/strong/full/adapter --split dev --output runs/filter/clause_safe0.1/dev.predictions.jsonl
python score.py --gold data/xlam_full_v1/dev.jsonl --predictions runs/filter/clause_safe0.1/dev.predictions.jsonl --metadata data/xlam_full_v1/metadata.jsonl
```

Score against the **original** gold file. Predictions align by ID and the answers are identical, and the task-category breakdowns are then computed from the original candidate lists. For requests where nothing was removed, the filtered prompt is byte-identical to the original (checked on all 2,943 such dev requests).

## Metrics

For request *i*, let *G<sub>i</sub>* be the set of distinct required tool names (from the reference calls) and *r<sub>i</sub>(g)* the rank at which name *g* first appears.

| Metric | Definition |
|---|---|
| Recall@k | Σ<sub>i</sub> \|{g ∈ G<sub>i</sub> : r<sub>i</sub>(g) ≤ k}\| / Σ<sub>i</sub> \|G<sub>i</sub>\|, micro-averaged over required tools |
| Completeness@k | Fraction of requests with **all** required tools in the top k (COLT, Qu et al. 2024; used by [ToolRet](https://aclanthology.org/2025.findings-acl.1258/)) |
| MRR | Mean of 1 / (best rank of any required tool) |
| nDCG | Binary-relevance nDCG over the full ranking |
| Filter completeness | Fraction of requests whose kept tools include every required tool. It is an **upper bound** on the generator's complete-request accuracy after filtering, because a dropped required tool is a guaranteed failure ("retrieval miss"). |
| Tools / chars removed | Share of candidate tools, and of serialized tool-JSON characters, removed. Characters stand in for prompt tokens; run `strong_baseline.py profile` on a filtered config for exact Qwen token counts. |

Results are reported on all requests and on the requests with two or more candidates, where ranking can matter. Choices were made on dev; test was run once afterwards.

## Results

**Rankers** on multi-candidate requests (dev 4,449 / test 4,507). Higher is better.

| Ranker | Dev MRR | Dev C@2 | Dev C@3 | Test MRR | Test C@3 | +24 tools: test MRR | +24: test C@8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| original order | 0.715 | 58.3% | 81.6% | 0.732 | 82.5% | 0.185 | 24.1% |
| random | 0.706 | 55.7% | 80.2% | 0.707 | 80.7% | 0.179 | 23.1% |
| overlap | 0.990 | 92.5% | 98.6% | 0.993 | 98.7% | 0.972 | 98.4% |
| bm25 | 0.994 | 93.1% | 98.9% | 0.994 | 99.0% | 0.978 | 98.8% |
| **clause** | **0.994** | **93.8%** | **99.0%** | **0.994** | **99.1%** | **0.978** | **98.9%** |

Dataset order is no better than random, so xLAM does not place reference tools in predictable positions. `clause` gains most at small k, where multi-tool requests are decided.

**Filters**, all 6,000 requests, `clause` ranker:

| Filter | Original pools: test completeness | Tools kept (of 2.82) | Tools removed | +24 tools: test completeness | Tools kept (of 26.8) | Tools removed |
|---|---:|---:|---:|---:|---:|---:|
| all | 100% | 2.82 | 0% | 100% | 26.82 | 0% |
| topk:2 | 94.50% | 1.75 | 37.9% | – | – | – |
| topk:3 | 99.35% | 2.29 | 18.9% | 96.90% | 3.00 | 88.8% |
| topk:8 | – | – | – | 98.87% | 8.00 | 70.2% |
| rel:0.1 | 99.20% | 1.71 | 39.4% | 98.32% | 3.83 | 85.7% |
| **safe:0.1** | **99.85%** | **1.75** | **37.8%** | **99.47%** | **5.15** | **80.8%** |
| safe:0.2 | – | – | – | 99.33% | 4.03 | 85.0% |

Dev gave the same ordering: safe:0.1 reaches 99.82% on original pools and 99.28% with +24 tools. Full reports are in `analysis/ranking_{dev,test}.json` and `analysis/ranking_{dev,test}_plus24.json`.

**Reading the results.**
- On original pools, `safe:0.1` removes twice as many tools as `topk:3` (37.8% vs 18.9%) while dropping a required tool on 9 test requests instead of 39.
- In crowded pools, it keeps more required tools than `topk:8` (99.47% vs 98.87%) while passing about 5 tools instead of 8.
- No fixed k achieves both, because the number of tools a request needs varies.

## Limits and next steps

- **Retrieval misses are vocabulary gaps.** Remaining misses look like "best-selling items" vs a *rankings* tool, "how far" vs `measure_distance`, or "recent papers" vs a CrossRef `search`. A pretrained embedding ranker is the natural next step for these and plugs in as another `Ranker` kind.
- **Completeness is a ceiling, not an accuracy.** Whether a shorter list improves the SFT model must be measured by running `strong_baseline.py predict` on the filtered folders. M3 results so far suggest filtering mainly saves tokens on original pools, while the generator's tool-name/count match dropped from 98.10% to 95.12% in crowded pools, so the crowded `safe:0.1` condition is the most promising one to run.
- **Crowded pools here are not the identical M3 sample.** The M3 Top-8 run used 2,048-request samples, while these numbers use every request with seed 5300. For a paired SFT comparison, generate both `plus24_all` and `plus24_safe0.1` with the same seed and run the generator on both.
