# 同主体跨块 HTM 全量配对结果

**C 在两个任务上的准确率增益均为 0 个百分点。** MH-Doc 没有实际触发一跳扩展。FactCon 实际扩展了 76 题，最终 14 题原文改变，6 题回答文本改变，逐题正误都没变。按任务书的工程标准，停止继续优化这个版本。结论限于 C 的同主体规则、当前历史和冻结配置。B 组仍按输入不兼容处理。

| 任务 | A 无图 | C 同主体跨块 | 扩展有结果 | Top-40 集合变 | Top-5 集合变 | C 胜 / 负 / 平 |
|---|---:|---:|---:|---:|---:|---:|
| [MH-Doc QA 421K](ruler_qa2_421K/paired_results.csv) | 55/100 | 55/100 | 0 | 0 | 0 | 0 / 0 / 100 |
| [FactCon-MH 262K 修复版](factconsolidation_mh_262k/paired_results.csv) | 3/100 | 3/100 | 76 | 66 | 14 | 0 / 0 / 100 |

官方 substring_exact_match，Reader 为 gpt-4o-mini-2024-07-18。两组的双侧精确 McNemar p 值均为 1，准确率配对差的保守 95% 区间均为 [−4.29, +4.29] 个百分点。每任务只有一条共享历史，不能由此证明方法在其他历史上等效。[样本、区间与代价口径](method.md)。

## 哪里丢了证据

**MH-Doc** 共 6,591 条事件，39 条有出边，共 58 条有向边。把 BM25 前 20 的潜在种子全部检查一遍，仅 9 题存在可用路径。实际取 3 个种子后，没有题走到这些路径。候选、最终上下文和问答均与 A 一致。当前配置未获得可用扩展，缺少据此判断其他图策略的依据。

**FactCon** 共 17,940 条事件，14,868 条有出边，共 23,825 条有向边。76 题的候选顺序或成员有变化，其中 66 题替换了部分候选。跨题累计新增 143 个候选块次，只有 6 个进入最终原文，涉及 5 题。另 9 题因旧块在融合阶段被挤出，改由原候选池的其他块补位。[14 题逐项变化](factconsolidation_mh_262k/reader_changes.csv)。

| 证据检查范围 | A → C 候选平均召回 | A → C 候选完整覆盖 | A → C 最终完整覆盖 |
|---|---:|---:|---:|
| [MH-Doc 固定抽查中可核对的 14 题](ruler_qa2_421K/comparison.json) | 92.86% → 92.86% | 12 → 12 | 4 → 4 |
| [FactCon 回放与发布答案一致的 64 题](factconsolidation_mh_262k/comparison.json) | 54.69% → 54.17% | 11 → 11 | 3 → 3 |
| FactCon 固定抽查中回放一致的 7 题 | 45.24% → 45.24% | 0 → 0 | 0 → 0 |

这些来源可用于定位问题，不涵盖所有可能的证据路径。FactCon 的 64 题中，两组在候选和最终原文中分别都有 57/64 和 47/64 题出现相关旧值。其余 25 题回放答案不同，11 题回放缺边，均保留官方 QA 分数。

在这 64 题里，A 的候选池有 53 题没找齐回放链，共缺 74 条线索。遍历每题前 20 个潜在种子的可达并集，只能触达其中 6 条，最多 3 题有机会补齐，分别为 no1、no60、no94。实际选 3 个种子后 **扩展阶段就没有命中这 74 条缺失线索中的任何一条**。即使重排保留所有新增块，也补不回这些线索。

### 逐题复核

- **FactCon no22** 问 John Beilein 职业对应运动的起源国。回放需要块 475、457、425。A 已缺中间块 457，C 从块 9 沿 New Basket Brindisi 扩到 104，将含事实 14700 的块 425 挤出 Top-40。两组最终都只保留了链上的 475。该题解释了候选平均召回的小幅下降。
- **FactCon no62** 沿 Vladimir Lenin 增加的块 342 进入最终五块，但需要的 272 仍缺失。回答从 Satyajit Ray 变为 Terry Pratchett，均未命中发布答案。**no79** 的回答从 Academy of Fine Arts Vienna 变为 Vienna，按官方子串规则两者均正确。
- **MH-Doc no1** 的角色和演员资料在块 100，含 Chief of Protocol 的人物履历在块 875。图没有带回缺失的人物履历。跨文档问题常需要从一个主体提及的人物转向另一个主体，这种连接未被同主体规则直接表示。

[FactCon 路径](factconsolidation_mh_262k/retrieval_traces.jsonl) · [FactCon 证据](factconsolidation_mh_262k/evidence.jsonl) · [FactCon 回答](factconsolidation_mh_262k/predictions.jsonl) · [MH-Doc 路径](ruler_qa2_421K/retrieval_traces.jsonl) · [MH-Doc 证据](ruler_qa2_421K/evidence.jsonl)

## 时间与增量开销

| 任务 | C 构图 / 图文件 | C 去掉两段 MiniLM 均值 | 其中扩展与 RRF 均值 | C 完整检索均值 / P50 / P95 | A 检索 P95 |
|---|---:|---:|---:|---:|---:|
| [MH-Doc](ruler_qa2_421K/cost_report.json) | 0.270 s / 348,511 B | 35.89 ms | 0.21 ms | 11.35 / 10.99 / 15.38 s | 23.46 s |
| [FactCon](factconsolidation_mh_262k/cost_report.json) | 0.233 s / 2,724,709 B | 38.53 ms | 0.31 ms | 12.27 / 11.82 / 16.60 s | 15.81 s |

去掉两段 MiniLM 的计时仅含两路召回、图扩展及融合。实际运行需要 MiniLM 选种，已计入完整检索，Reader 耗时另记。A、C 机器负载不同，特别是 MH-Doc 的 A 同时运行了另一项任务，不能据此宣称图加速。两组预算均为 5 块、4,000 记忆 token。MH-Doc 实际总 prompt 均为 225,806 token，FactCon 为 272,163 → 272,171。

复用 M1 和向量，额外构图 API token 为 0。MH-Doc 全部沿用 A 的回答。FactCon 86 题沿用修复版回答，no32、no40 的请求逐字段匹配修复前的历史缓存。其余 12 题新调用 Reader，共 32,676 输入、32 输出 token。按仓库参考费率约 0.00492 美元，渠道实扣未知。

## 复核

在仓库根目录按[主说明](../../README.md)设置环境。第一条从原文和缓存复核检索，重测构图时间。只重算评分和诊断时从第二条开始。下列命令均不调用付费 API。两组评分与诊断已离线重放，18 份产物的 SHA-256 全部一致。

```bash
"$py" -m experiments.htm_mab_01.run_subject "$d" --full
"$py" -m experiments.htm_mab_01.score_subject "$d" --full
"$py" -m experiments.htm_mab_01.diagnose_subject "$d"
"$py" -m unittest experiments.htm_mab_01.test_{offline,full,repair,subject,subject_diagnostics}
```
