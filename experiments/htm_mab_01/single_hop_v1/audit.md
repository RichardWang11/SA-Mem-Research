# 单跳数据与证据核查

沿用 [MAB 快照和适配器](../README.md) 及 SHA-256 校验。官方配置文件是 `Accurate_Retrieval/Ruler/QA/Ruler_qa1_197k.yaml` 和 `Conflict_Resolution/Factconsolidation_sh_262k.yaml`，原始分块均为 4,096，输出上限分别为 50、10。使用 `utils.templates.get_template` 和 `utils.eval_other_utils.post_process`。两份实际数据各一条历史，100 道题。SH-Doc 的原文摘要为 `d6d85ecc896724ed1bca17db169dfb947808adcdc0362598c79194acfbd2faa8`，FactCon-SH 的历史与 262K 多跳版逐字核对。官方步长与 M1 Buffer 边界分别处理。

## SH-Doc

以既有的 `SHA256("HTM-MAB-01/"+qa_pair_id)` 从小到大固定 15 题。问题与答案用于事后定位支持文档，未用来选块。文档编号沿用原文。以下为人工核对的直接支持段落，允许多个支持来源，不保证穷尽。文档匹配率仅描述这个子集。题目高度集中于同一主题，不能将 15 题视作独立历史。

| 题号 | 文档 | 核查线索 |
|---|---|---|
| 0 | 568、1192 | 诺曼底位于法国 |
| 29 | 213 | Robert 的儿子 Bohemond |
| 33 | 624 | Dyrrachium 是亚得里亚海的海军基地 |
| 34 | 946 | Emma 与 King Ethelred II 的婚姻 |
| 52 | 83 | 人质为儿子 Duncan |
| 54 | 1169 | 诺曼文化与 Davidian Revolution |
| 57 | 460、927 | Edward 任命 Ralph 为伯爵 |
| 62 | 955 | Bohemond 的侄子 Tancred |
| 69 | 451 | Guy 与 Conrad of Montferrat 的竞争 |
| 72 | 258 | 非洲海岸 |
| 73 | 1022 | Bethencourt 取得国王头衔 |
| 76 | 966 | Jersey 和 Guernsey 位于海峡群岛 |
| 83 | 1193 | 11 世纪初的教会改革 |
| 91 | 455 | William of Volpiano 和 John of Ravenna |
| 95 | 881 | 修道院的歌唱传统 |

## FactCon-SH

沿用官方 `utils/audit_factconsolidation.py` 和同一批 MQuAKE 原始文件复盘 100 道单跳问题。逐题校验发布答案与题号。最新事实和发布答案一致的 97 题单列证据诊断，另外 3 题照常计入全量官方分数。回放数据不参与建库、选块或问答。固定 15 题为 7、8、22、30、33、35、36、40、48、49、53、57、71、80、86。

## 建库异常

原时间解析器对“过去 6000 年”会算出无法用 Python 日期表示的年份。第 290、481 块各自动重试两次，四份历史回执已计费。修复方式是在过去 N 年的起点早于公元 1 年时返回未匹配，保留原始时间表达式。离线重放所有已缓存的 485 个最终响应，未补发请求。原始输入时间未知，未把相对日期强制转换为日历时间。
