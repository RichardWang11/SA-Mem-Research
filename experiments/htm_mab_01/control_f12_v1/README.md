# 相同 F12 呈现下，跨实体 HTM 和路径重排的配对收益

**两个任务各 100 题，E＋F12 均比 A＋F12 多答对 5 题，均无退分。** 两组都达到任务书的准确率增益门槛。各自的双侧精确 McNemar p 为 0.0625，保守配对 95% 区间为 −2.92 至 +12.28 个百分点。每项只有一条共享历史，方案曾在相同问题上迭代，结果适合筛选方案，仍需独立验证。

[补测前固定的规则](protocol.md) · [MH-Doc 逐题答案](full/ruler_qa2_421K/paired_results.csv) · [FactCon 逐题答案](full/factconsolidation_mh_262k/paired_results.csv)

## 如何读这组对照

A 为无图混合检索及单块重排。E 在同一份记忆上使用跨实体一跳扩展、融合和路径联合重排。F12 将每种检索各自选出的五块按原始输入顺序排列并标注观察序号。FactCon 使用修复来源的 A，MH-Doc 使用原始 A。两者的 Reader、官方 RAG 模板和每题 4,000 记忆 token 上限相同。F12 保留原有五块，未自行判断冲突。

| 官方 substring_exact_match | 原始 A | 原始 E | A＋F12 | E＋F12 | E 相对 A 原始 / F12 |
|---|---:|---:|---:|---:|---:|
| [MH-Doc QA 421K](full/ruler_qa2_421K/metrics.json) | 55 | 59 | 54 | 59 | +4 / +5 个百分点 |
| [FactCon-MH 262K](full/factconsolidation_mh_262k/metrics.json) | 3 | 4 | 5 | 10 | +1 / +5 个百分点 |

MH-Doc 上 A 加 F12 后 2 胜 3 负，E 加 F12 后 3 胜 3 负。E 的总分保持 59。FactCon 上 A 加 F12 后 2 胜 0 负，E 加 F12 后 6 胜 0 负。直接比较原始 A 与 E＋F12 会混合两种变更。表中的 +5 均比较相同 F12 下的检索方案，无法单独归因于连边、路径打分或预留位置。

## 哪些题贡献了 5 分

### MH-Doc

有 33 题的五块不同，15 题的回答文本发生变化。新增答对 no1、16、76、91、96。前四道原始 E 相对 A 的得分题 no1、16、76、96 均保留。额外的 no91 在五块里没有出现发布答案 John Waters 的字面文本，不能把它当作找回直接证据的例子。

| 题号 | A＋F12 的问题 | E＋F12 补充的线索 |
|---|---|---|
| no1 | 缺少 Shirley Temple 的履历 | 文档 2891 提供 Chief of Protocol |
| no16 | 缺少联盟名称沿革 | 文档 1752 给出 1988 至 1996 年的旧称 North Atlantic Conference |
| no76 | 中间名回答 Elizabeth | 文档 2792 包含 Sela Ann Ward |
| no96 | 未答出产品类型 | 文档 2228 给出 Viglen 的 IT products and services |

固定抽查中可核对的 14 题，最终完整覆盖从 4 提至 6，新增齐全的 no1 和 no96 都由错转对。其余例子为事后检查，不并入该子集。

### FactCon-MH

有 93 题的五块不同，58 题回答文本发生变化。回放与发布答案一致的 64 题从 4 题正确提高至 8 题。回放答案不同的 25 题两组都答对 1 题。缺少自动回放边的 11 题从 0 提到 1 题。五题收益按证据分为三类。

- **新增完整证据链后改对 3 题。** no13 新增事实 12951，回答 Gundam。no23 新增事实 3648，回答 British Broadcasting Corporation。no61 新增事实 15538，回答 Mexico City。上述三题中无图 A 都有第一跳，缺少第二跳。64 题中最终完整覆盖从 3 提至 17，新增完整的 14 题里 A＋F12 答对 1 题，E＋F12 答对 4 题。
- **no4 仅手动核对。** A 有 Valmiki 指向 Ramayana 的事实 11280。E 还包含 6086 的 Sanskrit 和 12454 的 English，答对 English。该题未纳入 64 题。
- **no86 两组都已有完整证据。** 两组均有事实 13598、6060 和 12137。A 回答旧值 Catholic Church，E 回答 Methodism。上下文的其他内容发生变化，无法把该题归因于补回缺失的必要事实。

## 任务书门槛与局限

F12 未改变候选或最终五块集合，沿用[候选审计](../bridge_d_v1/README.md)与[最终选块审计](../joint_e_v1/README.md)。MH-Doc 在 14 题中 Top-40 完整覆盖由 12 提至 14，最终由 4 提至 6，均增加 14.29 个百分点。FactCon 在 64 题中 Top-40 由 11 提至 33，最终由 3 提至 17，分别增加 34.38 和 21.88 个百分点。固定小样本和回放一致子集都不是全量金标。

两组复用同一份 M1 和向量，新增建库模型 token 为 0。此前估算 E 与 A 的检索 P95 比值约为 MH-Doc 0.66、FactCon 1.11，低于 2 倍。本次复用检索记录，没有实测包含 F12 格式化的完整检索延迟。MH-Doc 的 A 曾有 CPU 竞争，不能据此声称加速。建议将组合方案保留到独立历史验证，原版跨会话图 B 的零边结论不变。

## 请求、费用与复核

| 任务 | 相同请求复用 | 新增调用 | A＋F12 / E＋F12 全量提示 token | A＋F12 / E＋F12 最大记忆 token |
|---|---:|---:|---:|---:|
| [MH-Doc 请求摘要及块序](full/ruler_qa2_421K/requests.jsonl) | 67 | 33 | 239,862 / 239,738 | 2,673 / 2,673 |
| [FactCon 请求摘要及块序](full/factconsolidation_mh_262k/requests.jsonl) | 7 | 93 | 359,895 / 360,059 | 3,477 / 3,501 |

本轮共 126 次新请求，413,568 输入和 560 输出 token，按仓库参考价约 0.062 美元，未获得渠道账单。FactCon 中 A 的 no71 和 E 的 no59、MH-Doc 中 E 的 no30 触及输出上限，均保留官方评分，未造成两组正误差异。400 份 F12 输入均按原始请求核对，前 10 题计入全量。两阶段 12 份结果离线复算摘要一致。

按[上级环境说明](../README.md)设置变量。下列命令从仓库根目录运行，默认只读模型缓存。原始请求与回执存放在忽略目录 `out/htm_mab_01/<source>/{control_f12_v1,time_f_v1}/`。首次运行用 memory-agent 和 run_control 的 `--live`，前 10 题 4 并发，全量补跑 10 并发。日志在 `out/htm_mab_01/control_f12_{smoke,full}.log`。

```bash
"$py" -m experiments.htm_mab_01.run_control "$d" --full
"$py" -m experiments.htm_mab_01.score_control "$d"
"$py" -m experiments.htm_mab_01.score_control "$d" --full
```
