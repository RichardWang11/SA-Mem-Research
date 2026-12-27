# FactCon-MH 262K 的时间标注与排序实验

**同样五块，显式观察时间加升序排列将官方 Acc 从 4/100 提到 10/100。** 只标时间为 7/100，只排序为 5/100。新增答对的 6 题中有 5 题可在回放一致子集中核实完整路径和末跳冲突。单独加标签没有纠正 E 最初答成末跳旧值的 6 题中的任何一道。

[预先固定的实验规则](protocol.md) · [逐题答案](full/paired_results.csv) · [完整指标和配对区间](full/metrics.json) · [块顺序、请求摘要和 token 数](full/requests.jsonl) · [原始 E 对照](../joint_e_v1/README.md)

## 结果

冻结 E 的选块、五块上限、4,000 记忆 token、官方问题模板、gpt-4o-mini-2024-07-18、温度 0 与 10 token 输出上限。F2 将行首编号如 `819.` 改写为 `[Observation Time: T00819]`，数值沿用原始事实序号。F1 按每块首条事实序号升序排列。块内事实原本有序。F12 同时使用两者。没有提供冲突标签、实际日期或额外答案信息。

| 组 | 全量正确 / 100 | 回放一致 / 64 | 证据齐全 / 17 | 齐全且末跳冲突 / 12 | 这 12 题中命中旧值 | 相对 E 胜 / 负 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|---:|
| E 原始呈现 | 4 | 3 | 2 | 1 | 6 | — | — |
| F1 排序 | 5 | 4 | 3 | 2 | 4 | 2 / 1 | 1.000 |
| F2 时间标注 | 7 | 5 | 4 | 2 | 8 | 3 / 0 | 0.250 |
| F12 标注并排序 | 10 | 8 | 7 | 6 | 3 | 6 / 0 | 0.03125 |

官方 substring_exact_match 包含全部 100 题。子集逐层嵌套，沿用 E 的回放诊断。旧值命中仅表示输出包含对应文本。F12 相对 F1 为 5 胜 0 负（p=0.0625），相对 F2 为 4 胜 1 负（p=0.375）。F12 相对 E 改变了 44 题的输出，双侧精确 McNemar p=0.03125，未做多重校正，按两个主比较做 Bonferroni 校正后为 0.0625。与此前各轮共用一条历史，结果属于探索性分析。

## 哪些答案变了

F12 相对 E 新答对 no4、no6、no13、no23、no26、no86，原来答对的 4 题全部保留。no4 缺少完整的自动回放映射，已从 64 题诊断子集排除。人工检查该题的输入可见 11280 指向 Ramayana，6086 为 Sanskrit，12454 更新为 English。其余 5 道新增正确题均在 12 题末跳冲突子集。

| 题号 | E | F1 | F2 | F12 | 发布答案 |
|---|---|---|---|---|---|
| no6 | English | English | English | Italian | Italian |
| no23 | Cornell University | Apple Inc. | Cornell University | British Broadcasting Corporation | British Broadcasting Corporation |
| no86 | Catholic Church | Zoroastrianism | Catholic Church | Methodism | Methodism |
| no3 | New York City | New York City | New York City | New York City | Paris |
| no66 | North America | North America | North America | North America | South America |

E 原有 6 道命中末跳旧值的错题中，F12 改对了表格的前三题，后两题仍答旧值。剩余 no59 从 Detroit 变为 `Higashiyamanashi District, Yaman`，输出触及上限，缺少完整答案结尾，仍按错计。F12 另在 no37 新答成旧值 Jesus Christ。E 的 no26 和 F1 的 no59 也触及输出上限，均保留原始判分。F2 单独答对的 no29 在 F12 中退回 Dublin。F1 相对 E 唯一退分题 no79 存在发布答案和回放分歧。

## 结论边界和下一步

F12 相对 E 的 6 个百分点来自呈现方式变更。标注还改变了格式、补零和实际输入长度，无法单独识别时间词的影响。实验没有更换检索方案，不能把这一差值算作 HTM 相对无图的增益，也未证明两个因素存在统计显著的交互作用。

后续已用修复版无图 A 的五块做相同的 F12 处理。离线重建请求得到 7 题与本轮 F12 完全相同（no6、16、26、32、45、46、48），其中包括本轮新增正确的 no6 和 no26。其余 93 题已补测，[无图 A＋F12 为 5/100，有图 E＋F12 为 10/100](../control_f12_v1/README.md)。

## 代价与复核

四组 400 份输入均已逐题校验事实序号、原句、顺序和问题。E 和 F1 的平均记忆长度为 2,524.55 token，F2 和 F12 为 3,401.91，最高 3,501，未删减事实。每组 100 题的实际提示输入从 272,323 增至 360,059 token（+32.2%）。2 题的原始顺序已为升序。复用 E 和完全相同的请求后，memory-agent 累计新增 296 次问答，输入 979,808、输出 747 token，按仓库参考价约 0.147 美元，未获取实际账单。前 10 题已计入全量。两阶段共 6 份产物离线复算摘要一致。

从仓库根按[环境说明](../README.md)设置变量。下列命令只使用本地缓存。原始请求与回执在忽略目录 `out/htm_mab_01/factconsolidation_mh_262k/time_f_v1/`，日志为 `out/htm_mab_01/time_f_{smoke,full}.log`。首次联网运行需为 run_time 加上 `--live` 并使用 memory-agent。流程验证使用 4 并发，全量补跑使用 10 并发。

```bash
"$py" -m experiments.htm_mab_01.run_time "$d" --full --check
"$py" -m experiments.htm_mab_01.score_time "$d"
"$py" -m experiments.htm_mab_01.score_time "$d" --full
"$py" -m unittest experiments.htm_mab_01.test_{time,joint,bridge,offline,full,repair,subject,subject_diagnostics}
```
