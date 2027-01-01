# SA-Mem · MemoryAgentBench

**MAB v2.1 · Conditional HTM Expansion** adds an optional entity-bridge gate to the v2.0 retriever. The gate evaluates the initial five blocks before deciding whether to traverse the graph once. It uses no extra LLM calls.

[Five-policy comparison 中文](experiments/memory_agent_bench/docs/results_comparison.md) · [Download results](experiments/memory_agent_bench/results/versions.csv) · [Why gate retrieval?](experiments/memory_agent_bench/docs/conditional_expansion.md) · [400 decisions](experiments/memory_agent_bench/results/actions.csv) · [v2.1 release snapshot](https://github.com/RichardWang11/SA-Mem-Research/tree/MAB-v2.1)

| Retrieval policy | Graph calls / 400 | Correct / 399 | Acc | Recall@5 | Complete@5 | Net gain retained |
|---|---:|---:|---:|---:|---:|---:|
| No graph | 0 | 217 | 54.39% | 69.58% | 54.91% | 0% |
| v1.0 rule-based | 400 | 229 | 57.39% | 73.64% | 61.82% | 48% |
| v2.0 always expand | 400 | 242 | **60.65%** | **78.55%** | **66.91%** | 100% |
| v2.1 offline batch budget | 184 | 238 | 59.65% | 76.03% | 64.36% | 84% |
| v2.1 cross-history threshold | 185 | 236 | 59.15% | 76.33% | 64.73% | 76% |

**For individual queries, use the threshold row.** It uses scores from the other histories to calibrate the gate. The batch policy needs all question scores up front. On the 399 paired answers, always expanding gained 25 correct answers over flat retrieval. The threshold policy retained 19 of those 25 net gains. Calls count attempts even when no edge is available. Fewer calls alone do not establish an end-to-end speedup.

Evidence columns use the same 275 audited questions across all policies, including a fresh evaluation of the archived v1.0 block IDs. The [comparison report](experiments/memory_agent_bench/docs/results_comparison.md) also covers Top-40, per-task coverage and reranking work. The [routing study](experiments/memory_agent_bench/docs/conditional_expansion.md) compares the local gate with a single optional tool call and independent LLM routers on common subsets.

## Entity-based retrieval

**MAB v2.0 · Entity-based HTM** uses entities shared across memory blocks and directed links to event subjects. It expands once, reranks event pairs and gives the Reader five original blocks. Graph construction runs locally on existing M1 memories.

[Method and results 中文](experiments/memory_agent_bench/README.md) · [Pipeline](experiments/memory_agent_bench/docs/methodology.md) · [Per-question answers](experiments/memory_agent_bench/results/answers.csv) · [Reproduction](experiments/memory_agent_bench/docs/reproduction.md) · [Changelog](CHANGELOG.md)

## What changed since v1.0

The [original MAB release](https://github.com/RichardWang11/SA-Mem-Research/tree/722b2680d9bc478aaa015f89aa159def83947088) used hand-written FactCon relation patterns and document title matching. These assumptions depend on the benchmark's wording and formatting. A history without usable titles could produce no edges. The old MH-Doc evidence audit covered only 14 verifiable questions.

v2.0 uses the same block-wide sentence alignment, spaCy entity extraction and graph algorithm across the four tasks. Input adapters still handle document and fact numbering differently. Frequency filters and path budgets are heuristics. These histories were used during development, so generalization remains open.

## Paired answer accuracy

| Task | Questions scored | No graph | v1.0 rule-based | v2.0 entity-based |
|---|---:|---:|---:|---:|
| SH-Doc | 100 | 90 | 90 | 90 |
| MH-Doc | 99 | 54 | 59 | 60 |
| FactCon-SH | 100 | 68 | 70 | 82 |
| FactCon-MH | 100 | 5 | 10 | 10 |
| **Total correct** | **399** | **217 (54.39%)** | **229 (57.39%)** | **242 (60.65%)** |

All 400 questions were retrieved. The provider filtered the v2.0 answer for MH-Doc #7, so all accuracy comparisons above use the same 399 questions. The official metric is substring exact match. The Reader is GPT-4o mini (2024-07-18), at temperature zero. No LLM judge is used.

The largest gain was on FactCon-SH. The flat Top-40 already contained the latest fact in all 97 audited cases. Path reranking raised final coverage from 80 to 89. [Case studies](experiments/memory_agent_bench/docs/case_studies.md) show where paths helped and where evidence still failed to produce a correct answer.

Run the following at the repository root to verify the saved results offline using Python 3.10+ and the standard library.

```bash
python -m experiments.memory_agent_bench.evaluation.verify
python -m experiments.memory_agent_bench.evaluation.conditional
python -m experiments.memory_agent_bench.evaluation.comparison
python -m unittest experiments.memory_agent_bench.tests.test_release experiments.memory_agent_bench.tests.test_comparison
```

The original SA-Mem-M1 instructions follow. For MemoryAgentBench, use the separate [experiment environment](experiments/memory_agent_bench/docs/reproduction.md).

# SA-Mem-M1

This release contains the frozen SA-Mem memory construction and retrieval experiments for LongMemEval-S and LoCoMo. M1 makes one GPT-4o-mini extraction request per MemBlock. It records event descriptions, verbatim temporal expressions, and source turns. Local resolution preserves the distinction between session time and event time.

## Setup

Use Python 3.10 on Linux with SQLite FTS5. The frozen retrieval settings use two pinned MiniLM model revisions. Model weights are obtained from Hugging Face on initial setup.

```bash
python -m pip install -r requirements.txt
python -m unittest experiments.test_rebuild_memblock
cp .env.example .env
```

Set `TSM_JUDGE_API_KEY` in the environment or in the ignored `.env` for the RelayRouter experiment runner. Set `OPENAI_API_KEY` for the standalone M1 builder when using its default OpenAI route. Input datasets are available from the [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and [LoCoMo](https://github.com/snap-research/locomo) repositories.

## LongMemEval-S frozen pipeline

The 512-token user threshold and 2,400-token serialized dialogue threshold preserve complete dialogue rounds. A single oversized round stays intact. H1 applies the local temporal filter, fuses the BM25 and dense event rankings using RRF with `k=60`, and reranks up to 40 candidates with a MiniLM cross-encoder. The structured Reader sees the five highest-ranked complete dialogue blocks. Both judges score only the final answer.

```bash
python -c 'from experiments.evaluate_locomo_htm import DenseEncoder; DenseEncoder(None, "cpu", download=True)'
python -m experiments.prepare_lme_buffer_expansion prepare \
  --data data/longmemeval_s_cleaned.json --shards 5 --dialogue-limit 2400
python -m experiments.prepare_lme_buffer_expansion freeze
python -m experiments.prepare_lme_buffer_expansion build --shards 5 --workers 9
python -m experiments.prepare_lme_buffer_expansion offline --shards 5
python -m experiments.prepare_lme_buffer_expansion qa --shards 5
python -m experiments.prepare_lme_buffer_expansion judge-tsm --shards 5
```

Repeat the same command to resume from checkpoints. The `prepare` stage reproduces the original five 100-question partitions from the benchmark and the frozen seeds. If a compatible smaller evaluation is present under the same run directory, the larger evaluation reuses its completed retrieval and exact-request API results.

Build and retrieval outputs appear under `out/first_round_20261219/lme_buffer_expansion`. The 500-question summary is under `evaluation_500`, with the GPT-4.1-mini evaluation under `evaluation_500/tsm_gpt41_mini`. The archived 100-question boundary and Reader ablations remain available in the `evaluate_lme100_*` modules and consume their corresponding earlier run artifacts.

## LoCoMo MiniLM reranking and lightweight HTM ablation

The package includes the 888 frozen LoCoMo block spans as numeric turn offsets and identifiers. Place the original `locomo10.json` at `data/locomo10.json`.

```bash
python -m experiments.prepare_locomo_m1 --data data/locomo10.json
python -m experiments.rebuild_memblock \
  --cohort out/locomo-all-user/cohort.json --dataset locomo \
  --api-route relayrouter --output-dir out/locomo-m1/locomo_m1 --resume

python -m experiments.evaluate_locomo_rerank \
  --cohort out/locomo-all-user/cohort.json --m1-root out/locomo-m1 --device cpu

python -m experiments.evaluate_locomo_htm --arm all --download-dense-model \
  --cohort out/locomo-all-user/cohort.json --m1-root out/locomo-m1
```

| Experiment | Module | Configurations |
| --- | --- | --- |
| MiniLM reranking | `experiments.evaluate_locomo_rerank` | A uses the fixed lexical candidates in retrieval order. B reranks the same candidates. |
| Lightweight HTM | `experiments.evaluate_locomo_htm` | BM25 Top-20 and C (BM25 Top-40), D (BM25 prefix plus dense event candidates), E (D plus one-hop graph expansion) |
| Paired HTM QA | `experiments.evaluate_locomo_htm_qa --run` | Scores the selected configurations after the offline comparisons complete. |

Lightweight HTM uses local SQLite and an event adjacency list. The LoCoMo ablation preserves its BM25 prefix and combines dense and graph additions in E. H1 on LongMemEval-S directly fuses lexical and dense rankings and does not traverse the graph. The historical LoCoMo comparison and paired Reader latency replay require the original archived A/B inputs.

The LoCoMo Mem0-style judging prompt is attributed to [Mem0 evaluation code](https://github.com/mem0ai/mem0/blob/393a4fd5/evaluation/metrics/llm_judge.py). The LME GPT-4.1-mini judge follows the LongMemEval templates documented in [TSM, Appendix A.4](https://aclanthology.org/2026.findings-acl.1496.pdf).
