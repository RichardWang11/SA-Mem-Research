# E 组路径联合重排 · 200 题配对结果

**保留跨实体路径使更多完整证据进入最终五块。MH-Doc 多答对 4 题，FactCon 多答对 1 题。** 两项均未达到任务书要求的 +5 个百分点。最明确的信号是证据覆盖改善。单独增加 MiniLM 联合打分是否能提升 QA，现有对照仍无法确定。

本轮[预先固定 E 的选择规则](protocol.md)，D 的图、路径、候选 Top-40、单块排名和 Reader 全部沿用。保留 D 的前三块，另外两个位置优先选择与前三块相连的目标。E 用 MiniLM 联合评价两端的原文，G 只按图传播分选，G 仅做离线证据对照。A 是无图基线，C 是同主体图，D 是跨实体图加原有单块重排。复用先前看过的两条历史和问题，属于探索性结果。

## 官方问答

| 任务 | A / C / D | E | E 对 D 胜 / 负 / 平 | E−D 保守配对 95% 区间 | 精确 McNemar p |
|---|---:|---:|---:|---:|---:|
| [MH-Doc 421K](full/ruler_qa2_421K/paired_results.csv) | 均 55/100 | 59/100 | 4 / 0 / 96 | −3.40 至 +10.87 个百分点 | 0.125 |
| [FactCon 262K 修复版](full/factconsolidation_mh_262k/paired_results.csv) | 均 3/100 | 4/100 | 2 / 1 / 97 | −6.04 至 +7.86 个百分点 | 1.000 |

Acc 为官方 substring_exact_match，使用原始发布答案，全部问题计分。每个任务各一条共享历史，逐题统计只反映当前历史。FactCon 对 A 为 1 胜 0 负，变化题只有 no61。D 与 A 的总分相同，具体答对的题不同。[A、D 和 E 的逐题答案](full/factconsolidation_mh_262k/predictions.jsonl)

- **MH-Doc** 的 33 题改变了 Reader 输入，13 题回答变化。no1、no16、no76、no96 由错转对。四题都只有一个合格路径目标，G 与 E 给出的五块与顺序完全一样。no1 补回演员履历，Reader 答案包含 Chief of Protocol。no96 补回公司介绍后，回答命中 IT products and services。原 D 将这两块分别排在 27、26 位。本任务每题最多两个合格目标，G 和 E 在全部 100 题的块集合一致，仅 3 题顺序不同。[路径和决策](full/ruler_qa2_421K/retrieval_traces.jsonl)
- **FactCon** 的 92 题改变了 Reader 输入，55 题回答变化。no61 新找回 Walter Scott 出生地的事实 15538，Reader 答对 Mexico City。no79 从 Brooklyn 改为 Vienna，符合发布答案，但依据事实 7232 的最新值应为 Brooklyn，新增的事实 2322 提供了旧值 Vienna。no23 退分，保留了 Carl Sagan 最新雇主事实 3648，又加进旧事实 819。Reader 回答 Cornell University，与旧值相同。no79 和 no23 均与 G 选择相同，no61 的 G 与 E 只有末两块顺序不同。保留官方评分和这三项差异。[路径和决策](full/factconsolidation_mh_262k/retrieval_traces.jsonl)

## 证据完整覆盖

| 诊断子集 | D 的 Top-40 | A 最终五块 | D 最终五块 | G 最终五块 | E 最终五块 |
|---|---:|---:|---:|---:|---:|
| [MH-Doc 固定抽查可核对的 14 题](full/ruler_qa2_421K/comparison.json) | 14 | 4 | 4 | 6 | 6 |
| [FactCon 回放与发布答案一致的 64 题](full/factconsolidation_mh_262k/comparison.json) | 33 | 3 | 5 | 13 | 17 |
| FactCon 固定抽查中回放一致的 7 题 | 0 | 0 | 0 | 0 | 0 |

沿用[原抽查清单与回放口径](../subject_c_v1/full/method.md)，覆盖针对已知路径，不能当作全任务逐跳金标。7 题包含在 64 题内。FactCon 的 25 道回放答案不同题与 11 道回放缺边题均保留在官方 Acc 中。

- 64 题内，E 相比 D 的最终完整覆盖从 7.81% 升到 26.56%，新增 12 题，无整链丢失。配对区间为 +2.53 至 +32.16 个百分点，双侧精确 p=0.00049。逐题平均证据召回从 37.24% 升至 50%。新增 22 条线索，丢失 3 条，分别在 no50、no52、no78。
- D 相对 A 在 Top-40 找回的 31 条线索，D 的单块重排只留住 2 条。固定前三块后，27 条可通过路径选入。G 留住 16 条，E 留住 21 条。E 对 G 的完整覆盖为 6 胜 2 负，净增 4 题，精确 p=0.289。该比较只能评估证据选择，未为 G 单独运行问答。
- 完整覆盖不保证答对。D 的 5 题整链齐全题中答对 2 题，E 的 17 题中也只答对 2 题。回放一致的 64 题按官方规则打分，D 和 E 各答对 3 题。全量净增的 1 分来自回放与发布答案分歧的子集。

## 冲突事实与选择限制

在 E 的 17 道整链齐全题中，16 题在同一主体和关系上还包含编号更小、取值不同的旧事实，12 题在最后一跳包含旧值。15 道答错题里有 6 题的回答能命中最后一跳旧值。这里以官方子串规则比对文本，不能由此认定所有错误都由旧值导致。[逐题新旧事实对](full/factconsolidation_mh_262k/conflicts.csv) · [统计](full/factconsolidation_mh_262k/conflicts.json)

事后枚举只用于定位限制，没有将回放信息送给检索器或 Reader。保持前三块不动，从符合路径条件的目标和原第 4、5 块中任选两个，沿用完整块与 token 上限。64 题中有 22 题存在找齐已知链的组合，只有 5 题存在找齐链且不含对应旧值的组合。前述 16 题冲突中，12 题旧值就在固定前三块，其中 1 题的旧值与必要事实同在一个块中。仅 4 题可只换后两块去掉冲突。该枚举只用于说明选择空间的限制。[逐题可行性](full/factconsolidation_mh_262k/slot_feasibility.json)

建议保留 D 的跨实体召回，下一轮单独检验冲突处理。先固定同样五个原文块、问题模板和 Reader，检查按观察顺序呈现是否减少旧值回答，再决定是否松动前三块约束。无需先扩大图深度。

## 代价与复核

两项各 100 题，前 10 题流程测试计入各自的 100 题。保持最多 5 个原文块和 4,000 记忆 token。无重新建库或构图，Reader 仍为 gpt-4o-mini-2024-07-18。MH-Doc 的全部提示输入从 225,806 变为 225,570 token，FactCon 从 272,213 变为 272,323。共新增 125 次请求，合计 324,773 输入和 446 输出 token。按仓库参考价格约 0.049 美元，未获得渠道账单。

| 任务 | E 额外耗时均值 / P95 | D 加 E 增量的估算检索均值 / P95 |
|---|---:|---:|
| [MH-Doc](full/ruler_qa2_421K/metrics.json) | 40.78 / 190.42 ms | 11.26 / 15.44 s |
| [FactCon](full/factconsolidation_mh_262k/metrics.json) | 109.74 / 229.52 ms | 12.94 / 17.51 s |

额外耗时覆盖路径取文、联合打分和重新打包，包含没有路径的题。总检索耗时由两次运行的逐题时间相加估算，不含 Reader。沿用 D 的单块排序，未优化省去无竞争路径的打分。

从仓库根目录按[上级环境说明](../README.md)设置环境。第一条命令复用已有选块断点，后续评分默认只读缓存。完整请求与回执保存在忽略目录 `out/htm_mab_01/<source>/joint_e_v1/`。两组流程验证和全量问答、诊断共 23 份产物已离线复算，文件摘要一致。

```bash
"$py" -m experiments.htm_mab_01.run_joint "$d" --full
"$py" -m experiments.htm_mab_01.score_joint "$d" --full
"$py" -m experiments.htm_mab_01.diagnose_joint "$d"
"$py" -m experiments.htm_mab_01.audit_joint_conflicts "$d"
"$py" -m unittest experiments.htm_mab_01.test_{joint,bridge,offline,full,repair,subject,subject_diagnostics}
```
