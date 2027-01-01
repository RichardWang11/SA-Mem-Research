# MemoryAgentBench release history

## MAB v2.1 · Conditional HTM Expansion

- Added [Entity Bridge Gating](experiments/memory_agent_bench/docs/conditional_expansion.md) and an optional fixed-threshold execution mode. The v2.0 graph, ranking and Reader remain unchanged.
- Published 400 gate decisions, all 552 scored candidates, paired answer comparisons, and separate offline-budget and held-out-history analyses. The two FactCon tasks share one calibration group.

## MAB v2.0 · Entity-based HTM

- Replaced the FactCon relation templates and document title index with shared entities, subject links and block-wide source enrichment.
- Added one-hop retrieval with event-pair ranking, including targets already retrieved by the lexical index.
- Published four-task paired outputs, evidence groups, ranked paths, offline verification and a separate runner for fresh experiments under [memory_agent_bench](experiments/memory_agent_bench/README.md).
- Moved the legacy experiment tree out of the active branch. The original code and its results remain available in the [v1.0 snapshot](https://github.com/RichardWang11/SA-Mem-Research/tree/722b2680d9bc478aaa015f89aa159def83947088/experiments/htm_mab_01).

## MAB v1.0 · Rule-based HTM

The [MAB-v1 branch](https://github.com/RichardWang11/SA-Mem-Research/tree/MAB-v1) contains the historical template-based comparison. Use the common-subset table in v2.0 for cross-version accuracy.
