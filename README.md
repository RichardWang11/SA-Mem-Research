# SA-Mem · MemoryAgentBench

This branch adds [MemoryAgentBench results, evidence analysis and reproduction instructions](experiments/htm_mab_01/README.md) to SA-Mem-M1. The comparison uses the same five-block budget and observation labels in both arms.

| Accuracy | No graph | HTM + path reranking |
|---|---:|---:|
| MH-Doc | 54% | 59% |
| FactCon-MH | 5% | 10% |
| SH-Doc | 90% | 90% |
| FactCon-SH | 68% | 70% |

Run `python -m experiments.htm_mab_01.verify_results` to recompute the paired statistics and evidence coverage offline. The original SA-Mem-M1 instructions follow.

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
