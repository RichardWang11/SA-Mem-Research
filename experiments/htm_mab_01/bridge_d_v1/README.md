# D 组跨实体一跳扩展 · 200 题全量对照

**结论为 PARTIAL PASS。** FactCon 的候选证据覆盖明显改善，大多数新证据未进入最终五块。两项任务的官方 Acc 都没有净提升。建议在相同 5 块、4,000 记忆 token 预算下，优先诊断如何一起保留相互支持的证据，无需先增加跳数。MH-Doc 的证据分析只有 14 题，仅作机制观察。

D 在同一份历史中从一个事实的客体走向下一条事实的主体，或从文档正文提及的名字走向对应标题。仅改变连边，保留一跳传播、Top-5 出边、候选和问答配置。所有问题的初始两路召回均与 A 一致，实际选出的 3 个种子都与 C 一致。[方法、约束和复核范围](method.md) · [C 组结果](../subject_c_v1/full/README.md)

## 官方评分

| 数据集 | A 无图 | C 同主体 | D 跨实体 | D 相对 A 胜 / 负 / 平 | D−A 保守配对 95% 区间 |
|---|---:|---:|---:|---:|---:|
| [MH-Doc QA 421K](full/ruler_qa2_421K/paired_results.csv) | 55/100 | 55/100 | 55/100 | 0 / 0 / 100 | −4.29 至 +4.29 个百分点 |
| [FactCon-MH 262K 修复版](full/factconsolidation_mh_262k/paired_results.csv) | 3/100 | 3/100 | 3/100 | 1 / 1 / 98 | −6.20 至 +6.20 个百分点 |

沿用官方 substring_exact_match。两个任务准确率的双侧精确 McNemar p 均为 1。每任务只有一条共享历史，统计仅作探索。D 是观察 A/C 结果后在同样本上设计的方案，未进行独立验证。这里的结果适用于本版 D，原版 B 的兼容性结论不变。

- **FactCon no23 由错转对**。问题询问 Lynn Margulis 配偶的雇主。块 143 的事实 4991 将配偶指向 Carl Sagan，D 沿此实体找回块 104 中的事实 3648，Reader 的回答由 Johns Hopkins University 变为正确的 British Broadcasting Corporation。
- **FactCon no79 由对转错**。问题询问 Tom Selleck 所读院校的总部所在地。A 输出校名 Academy of Fine Arts Vienna，包含发布答案 Vienna，因此按官方规则得分。D 从事实 15922 找到块 209 中的事实 7232，给出 Brooklyn，与官方最新事实回放一致，按发布答案计错。保留原始分数。该题不能简单归为检索失败。
- 全部 100 题均计入 Acc。按回放状态分层，64 题一致子集为 2 → 3，25 题答案分歧子集为 1 → 0，11 题回放缺边子集为 0 → 0。分层不替代主指标。[逐题回答](full/factconsolidation_mh_262k/predictions.jsonl) · [分层与来源复核](full/factconsolidation_mh_262k/verification.json)

## 证据进入了哪一层

| 范围 | A / C / D 候选平均召回 | A / C / D 候选完整覆盖 | A / C / D 最终完整覆盖 |
|---|---:|---:|---:|
| [MH-Doc 固定审计中可核对的 14 题](full/ruler_qa2_421K/comparison.json) | 92.86 / 92.86 / 100% | 12 / 12 / 14 | 4 / 4 / 4 |
| [FactCon 回放与发布答案一致的 64 题](full/factconsolidation_mh_262k/comparison.json) | 54.69 / 54.17 / 75.13% | 11 / 11 / 33 | 3 / 3 / 5 |
| FactCon 固定审计中回放一致的 7 题 | 45.24 / 45.24 / 58.33% | 0 / 0 / 0 | 0 / 0 / 0 |

证据依据[事先固定的问题清单和后续来源核对](../subject_c_v1/full/method.md)，没有完备逐跳金标。64 题是回放可核对子集，7 题包含在其中。FactCon 候选完整覆盖 17.19% → 51.56%，增加 34.38 个百分点，22 胜 0 负，保守配对区间 +14.94 至 +49.07 个百分点，精确 p 约 4.77×10⁻⁷。最终完整覆盖 4.69% → 7.81%，增加 3.13 个百分点，2 胜 0 负，精确 p=0.5。含相关旧值的题数在候选阶段从 57 增至 61，最终仍为 47。旧值出现不等于读者采纳旧值。

- **MH-Doc** 共 2,991 条有向边。100 题中 33 题实际扩展，28 题的候选集合发生变化，新增 32 个候选块次，最终全部未入选。no1 沿电影名找到 Shirley Temple，块 875 从融合第 9 位降到重排第 27 位。no96 沿人物找到 Viglen，块 671 从第 7 位降到第 26 位。[重排名次](full/ruler_qa2_421K/recovered_ranks.jsonl)
- **FactCon** 共 46,128 条有向边。96 题实际扩展，94 题改变候选集合，跨题新增 607 个候选块次。其中 20 个进入最终五块，涉及 16 题。另有 20 题的原有入选块被挤出，由其他旧候选补位。共 36 题的最终输入变化，14 题回答文本改变。[逐题变化](full/factconsolidation_mh_262k/reader_changes.csv)
- 64 题的 A 候选共缺 74 条链上线索。把前 20 块全部作为潜在种子可触达 39 条，实际 3 个种子触达 31 条，全部进入 Top-40，其中 28 条直接命中目标事实，27 条连接了回放链中相邻的两条事实，3 条只与目标事实同块。no22 补回中间块 457，却在融合时挤出末端块 425。新找回的 31 条中只有 no15 和 no23 的两条进入了最终五块。no15 原来就答对，no23 新得分。[检索路径](full/factconsolidation_mh_262k/retrieval_traces.jsonl) · [逐题证据](full/factconsolidation_mh_262k/evidence.jsonl)

### 重排复查

[31 条新找回线索的逐题排名](full/factconsolidation_mh_262k/recovered_ranks.jsonl)由同一 MiniLM 快照和同一候选顺序重放。每题核对种子、最终块、记忆 token 和 Reader 完整请求摘要。对应块的排名中位数从融合第 12 位降到重排第 29 位，21 条落在第 20 位以后。只有 no15 的第 4 位和 no23 的第 2 位进入 Top-5。其余 29 条在重排后都位于前五之外，未发现这些新增证据因超出 4,000 token 被跳过。融合名次只用来定位变化，未测试直接按融合排序作答。

## 构图、延迟与费用

| 任务 | 建图时间 / 图文件 | D 两路召回、扩展与 RRF 均值 | 其中扩展与 RRF | D 完整检索均值 / P50 / P95 | A 检索 P95 |
|---|---:|---:|---:|---:|---:|
| [MH-Doc](full/ruler_qa2_421K/cost_report.json) | 1.19 s / 1,130,183 B | 38.22 ms | 0.23 ms | 11.22 / 10.85 / 15.43 s | 23.46 s |
| [FactCon](full/factconsolidation_mh_262k/cost_report.json) | 0.77 s / 5,940,392 B | 44.81 ms | 0.36 ms | 12.83 / 12.36 / 17.30 s | 15.81 s |

毫秒数据剔除两段 MiniLM 计时，不能直接作为完整查询耗时。实际需要 MiniLM 选种，后续复用其分数。完整检索包括这两段计算与打包，不含索引预热、预生成窗口和 Reader。D 的 P95 均低于所记录 A 的 2 倍。计时来自不同批次，MH-Doc 的 A 曾与另一项任务竞争 CPU，不能据此宣称加速。

两组每题都保留 5 个原文块，配置上限均为 4,000 记忆 token。MH-Doc 的全部提示词总计 225,806 token，与 A 相同。FactCon 从 272,163 变为 272,213。复用 M1 和向量，没有建图 API 用量。MH-Doc 全部复用 A 的回答。FactCon 复用修复版 A 的 64 题、修复前 2 题、C 的 4 题。D 新请求 30 次，其中前 10 题阶段 3 次、后续 27 次，共 81,680 输入 token（含缓存 1,408）及 74 输出 token。按仓库参考单价约 0.01219 美元，渠道实扣未知。

## 离线复核

按[上级说明](../README.md)设置环境。在仓库根目录执行以下命令，均无需新的模型 API 请求。第一条重新构图、计时，校验签名后复用检索断点。第二至第四条可独立复核已有缓存和打分。最后一条用原始批次和候选排序重新计算每个新找回证据块的 MiniLM 排名，不写回图、提示或预测。

```bash
"$py" -m experiments.htm_mab_01.run_bridge "$d" --full
"$py" -m experiments.htm_mab_01.score_subject "$d" --arm D --full
"$py" -m experiments.htm_mab_01.diagnose_subject "$d" --arm D
"$py" -m experiments.htm_mab_01.verify_bridge
"$py" -m experiments.htm_mab_01.inspect_bridge_ranks "$d"
```

两组共 20 个评分、诊断与校验产物已离线复算，文件摘要一致。原始请求、图和模型回执保存在忽略目录 `out/htm_mab_01/<source>/bridge_d_v1/`。29 项相关测试通过。

```bash
"$py" -m unittest experiments.htm_mab_01.test_{bridge,offline,full,repair,subject,subject_diagnostics}
```
