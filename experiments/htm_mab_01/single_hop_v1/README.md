# 单跳对照实验 · SH-Doc 与 FactCon-SH

**FactCon 单跳的官方 Acc 从 68% 升至 70%，可核对的最新事实覆盖没有增加。SH-Doc 的 100 题两组输入逐字一致，答对 90 题。** 在此次条件下，没有证据支持对所有单跳问题固定预留两个路径位置。多跳任务观察到的增益更大，但这些数据不足以证明增益仅发生在多跳问题上。

[实验约定](protocol.md) · [数据与抽查证据](audit.md) · [FactCon-SH 逐题分析](factcon.md) · [先前两项多跳对照](../control_f12_v1/README.md)

## 相同 F12 呈现下的四项结果

每项各 100 题。A 使用无图混合检索与单块重排，E 加上跨实体一跳、候选融合和路径联合重排。两组给各自的五块原文标注观察序号，并按输入顺序排列。保持 4,000 记忆 token 上限、官方提示、gpt-4o-mini-2024-07-18、温度 0 与官方 substring_exact_match。每项的胜负均在同一题上比较 E 和 A。

| 任务 | A＋F12 | E＋F12 | 差值 | 胜 / 负 | 双侧精确 McNemar p |
|---|---:|---:|---:|---:|---:|
| [SH-Doc 197K](full/ruler_qa1_197K/metrics.json) | 90% | 90%（相同请求） | 0 | 0 / 0 | 无有效图对照 |
| [MH-Doc 421K](../control_f12_v1/full/ruler_qa2_421K/metrics.json) | 54% | 59% | +5 个百分点 | 5 / 0 | 0.0625 |
| [FactCon-SH 262K](full/factconsolidation_sh_262k/metrics.json) | 68% | 70% | +2 个百分点 | 6 / 4 | 0.754 |
| [FactCon-MH 262K](../control_f12_v1/full/factconsolidation_mh_262k/metrics.json) | 5% | 10% | +5 个百分点 | 5 / 0 | 0.0625 |

FactCon 两种任务的历史完全相同，问题不同，各自只用了一条历史。SH-Doc 与 MH-Doc 的语料、长度和文档结构都不同。不能直接将不同任务间的分差解释为跳数的因果作用，也不能把两项单跳的胜负合并计算。

## 证据与结论

**FactCon-SH** 使用来源修复后的 531 个记忆块和 17,940 个事件，重建的 46,128 条边与多跳版摘要一致。回放与发布答案一致的 97 道题中，两组 Top-40 都已覆盖全部目标事实。最终覆盖由 80/97 降至 78/97，准确题数从 68 变为 69。两组都保留最新事实的 78 道题中，均答对 67 题。官方净增的两分中，一分来自回放有分歧的 no8，另一分来自两组均未选中最新事实的 no71。没有一道改对的题可以归因为 E 新补回必要的最新事实。相比之下，[FactCon-MH 可核对的 64 题](../control_f12_v1/README.md)最终完整证据覆盖由 3 升至 17，其中 3 道新增完整题由错转对。单跳任务未达到准确率和覆盖率的工程门槛。

**SH-Doc** 的 1,204 篇文档以正文为主，没有独立标题。冻结的“正文提及另一篇文档标题”规则在 3,054 个真实 M1 事件上产生 0 条边。100 题的候选、选块和最终请求均相同，故只调用一次 Reader。两列分数来自同一批响应，不能据此判断图机制有无收益。固定 15 题抽查的支持文档全部进入最终五块，14 题答对。no33 的文档 624 将 Dyrrachium 描述为亚得里亚海的重要海军基地，模型回答 Albania，未命中官方答案 Adriatic。 [逐题答案](full/ruler_qa1_197K/paired_results.csv) · [检索记录](full/ruler_qa1_197K/retrieval_traces.jsonl) · [来源核对](full/ruler_qa1_197K/audit.json)

## 代价与复核

- SH-Doc 新建 485 块，含 4 次重试共 489 次 M1 请求。两个原始回复的相对时间表达触发日期范围异常。修复后用已保存的响应离线完成建库，详见[异常记录](audit.md)。FactCon-SH 无新建库调用。
- 单跳问答累计 292 次，SH-Doc 100 次、FactCon-SH 192 次。相同请求复用回执，前 10 题计入全量。约 0.1870 美元建库、0.1380 美元问答，合计约 0.3250 美元，依据[仓库参考价](../cost_report.json)，未取得渠道实际账单。
- SH-Doc 记忆长度最高 2,635 token。FactCon-SH 无图和有图最高为 3,505、3,499。FactCon-SH 的 no15、39、46 在两组均触及 10 token 输出上限，未改变组间胜负。无输入截断。
- 两组共享 CPU 上的单块重排分数，检索记录的 paired_seconds 是一次联合处理的墙钟时间，包含并发竞争，未测两组独立延迟。SH-Doc 与 FactCon-SH 分别抽取 no0、no5，以旧版无图实现重算选块，结果一致。FactCon-SH no5 另以原 D、E 流程重算路径和选块，结果一致。
- 共 400 份请求已独立去除标签、对照原文和官方模板，核验每题编号、响应摘要与得分，前 10 题记录与全量一致。抽查文档清单和回放记录仅用于离线诊断。44 项测试通过。

按[环境说明](../README.md)设置变量。缓存目录为 `out/htm_mab_01/<source>/single_hop_v1/`。下列命令默认使用本地模型和缓存。首次运行需先为 SH-Doc 执行 baseline 的 build 阶段，FactCon-SH 需已有修复版 MH 历史及 D 图摘要。建库和问答缺少回执时才需要指定 memory-agent 并加 `--live`。run_single 的分片参数只影响计算调度。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m experiments.htm_mab_01.baseline "$d" --source ruler_qa1_197K --stage build
for source in factconsolidation_sh_262k ruler_qa1_197K; do
  "$py" -m experiments.htm_mab_01.run_single "$d" "$source" --full
  "$py" -m experiments.htm_mab_01.score_single "$d" "$source"
  "$py" -m experiments.htm_mab_01.score_single "$d" "$source" --full
  "$py" -m experiments.htm_mab_01.diagnose_single "$d" "$source"
  "$py" -m experiments.htm_mab_01.verify_single "$d" "$source"
done
"$py" -m unittest experiments.htm_mab_01.test_{single,time,joint,bridge,offline,full,repair,subject,subject_diagnostics}
```
