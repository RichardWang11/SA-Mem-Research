# MH-Doc 421K 的观察顺序与标注实验

**F12 与 E 都答对 59/100。** 在同一组文档上加观察时间标签后，按输入顺序排列的 F12 比沿用 E 顺序的 F2 多答对 1 题，3 胜 2 负。没有足够证据说明重新排序能稳定改善或损害跨文档问答。建议 MH-Doc 保留 E 的呈现方式，节省标注开销。

[实验约定](protocol.md) · [逐题答案](full/paired_results.csv) · [配对统计](full/metrics.json) · [请求摘要、块序及长度](full/requests.jsonl) · [E 组结果](../../joint_e_v1/README.md)

## 全量官方 Acc

沿用 E 的 100 道题和每题五块原文。F1 按文档输入顺序升序排列。F2 保持 E 的顺序并在每篇文档标题行追加观察序号，如 `Document 819: [Observation Time: T00819]`。F12 同时采用两者。3,307 篇文档的编号与输入位置一致。观察序号不表示文档内容发生的时间。原始文档标题、编号、正文和问题全部保留。

| 方案 | 正确 / 100 | 相对 E 胜 / 负 | 相对 E 输出文本变化 | 平均记忆 token | 提示总 token |
|---|---:|---:|---:|---:|---:|
| E | 59 | — | — | 2,178.04 | 225,570 |
| F1 输入顺序 | 58 | 1 / 2 | 29 | 2,178.03 | 225,570 |
| F2 观察时间标注 | 58 | 2 / 3 | 24 | 2,319.72 | 239,738 |
| F12 标注并排序 | 59 | 3 / 3 | 31 | 2,319.71 | 239,738 |

F12 对 F2 的逐题正误有 5 题变化，35 题回答文本变化。净增 1 个百分点，保守配对 95% 区间为 −7.40 至 +9.25 个百分点。F12 对 F1 为 2 胜 1 负。五组预先约定的比较双侧精确 McNemar p 均为 1。结果来自同一条共享历史，不能由总分持平推断两种顺序等效。

E 相对 D 的四道新增正确题 no1、no16、no76、no96 在三种变体中全部保留。沿用 E 可复核的 14 道题，四组都答对 6 题，其中证据齐全的 6 题都答对 4 题。

## 哪些题的得分发生变化

| 比较 | 改对题号 | 退分题号 |
|---|---|---|
| F1 相对 E | 41 | 21、31 |
| F2 相对 E | 28、41 | 8、12、31 |
| F12 相对 E | 28、41、91 | 21、31、52 |
| F12 相对 F2 | 8、12、91 | 21、52 |

- no8 需要比较两人的年龄。文档 2526 记载 Annie Morton 生于 1970 年，文档 2564 记载 Terry Richardson 生于 1965 年。F2 回答 Annie Morton，重新排序后 F12 恢复正确答案 Terry Richardson。
- no52 询问五月举行 500 英里比赛的赛道。文档 3176 有 Indianapolis Motor Speedway，文档 831 提到另一条赛道 Darlington Raceway。E 和 F2 都答对，F12 选择了后者。仅凭该例无法判断是哪个位置引发了错误。
- no31 的文档 214 给出了乐队组建地点 Fujioka, Gunma，E 答对，其余三组只答 Japan。no21 的四组都提到 Miles “Tails” Prower，只有 E 和 F2 还写了含官方答案 Sonic 的系列名。官方子串匹配会受输出详略影响。
- no28 的 F12 答案 Henry J. Kaiser 可直接从文档 284 找到。no41 和 no91 的五块中分别找不到发布答案 Mumbai 和 John Waters 的字面文本。两题均按官方规则得分，但没有证据表明它们验证了更好的跨文档推理。

## 与 FactCon-MH 对照

[FactCon-MH](../README.md) 的 F12 相对 E 提高 6 个百分点，MH-Doc 为 0。两项任务均固定了检索结果。前者的序号决定冲突事实的新旧，后者的序号只表示文档输入次序。两项任务的标签呈现也略有差别，FactCon 替换事实编号前缀，MH-Doc 保留原文档编号并追加标签。这些结果不能直接用于估计图检索的独立增益。

## 复核与成本

采用 memory-agent 和 gpt-4o-mini-2024-07-18，温度 0，官方 RAG 模板和 substring_exact_match。每题最多 4,000 记忆 token，实测最高 2,673。标签增加约 6.3% 的提示输入。E 的 no58 和 F12 的 no30 触及 50 token 输出上限，按原始响应计分，两题跨组正误均未改变。

前 10 题流程验证计入全量。1 题的 E 顺序已是输入顺序，F1 复用 E，F12 复用 F2。共新增 298 次问答，700,076 输入 token 和 2,177 输出 token，按仓库参考价格合计约 0.106 美元，未取得实际账单。400 份输入均已与 E 的原始请求核对。两阶段 6 份产物离线复算摘要一致，FactCon 旧产物复算无差异。

从仓库根按[环境说明](../../README.md)设置变量。以下命令只读本地模型缓存。原始回执和新增请求在 `out/htm_mab_01/ruler_qa2_421K/time_f_v1/`，日志在 `out/htm_mab_01/time_doc_{smoke,full}.log`。首次实跑使用 run_time 加 `--live`，流程验证 4 并发，全量补跑 10 并发。

```bash
"$py" -m experiments.htm_mab_01.run_time "$d" --source ruler_qa2_421K --full --check
"$py" -m experiments.htm_mab_01.score_time "$d" --source ruler_qa2_421K
"$py" -m experiments.htm_mab_01.score_time "$d" --source ruler_qa2_421K --full
"$py" -m unittest experiments.htm_mab_01.test_{time,joint,bridge,offline,full,repair,subject,subject_diagnostics}
```
