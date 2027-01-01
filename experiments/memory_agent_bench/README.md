# MemoryAgentBench · 选择性图扩展 v2.1

v2.1 先取无图检索的五块记忆，根据问题与记忆间的桥接实体判断是否启用一次 v2.0 图扩展。原图、重排与回答模板不变。

[五种策略横向对照与六张结果表](docs/results_comparison.md) · [下载汇总 CSV](results/versions.csv) · [为什么采用检索门控](docs/conditional_expansion.md) · [早期路由对照](results/routing.csv)

|策略|扩图 / 400|答对 / 399|Acc|Recall@5|完整覆盖率@5|净收益保留|
|---|---:|---:|---:|---:|---:|---:|
|无图|0|217|54.39%|69.58%|54.91%|0%|
|v1.0 规则图|400|229|57.39%|73.64%|61.82%|48%|
|v2.0 全量扩图|400|242|**60.65%**|**78.55%**|**66.91%**|100%|
|v2.1 固定预算|184|238|59.65%|76.03%|64.36%|84%|
|v2.1 阈值校准|185|236|59.15%|76.33%|64.73%|76%|

本表证据按 275 道有配对回答的核验题复算，旧版采用相同的来源组。扩图计进入扩展流程的次数，包括没有可用邻居的情况。下方 v2.0 原检索表保留 MH-Doc #7，共 276 道核验题。

固定预算依赖整批分数。逐题策略只用其他历史校准阈值。扩图次数、选择准确率和端到端延迟是不同的指标。

[门控流程、证据与案例](docs/conditional_expansion.md) · [400 题选择](results/actions.csv) · [候选及分数](results/bridge_scores.jsonl) · [版本记录](../../CHANGELOG.md)

## 实体图扩展 v2.0

在相同的五块记忆预算下，全量扩图答对 242/399 题，无图检索答对 217/399 题。30 题转对、5 题转错，净增 **25 题，即 6.27 个百分点**。最明显的变化来自单跳事实更新。多跳任务的证据覆盖提升，回答仍有较大改进空间。

[算法与参数](docs/methodology.md) · [指标与模型](docs/experimental_setup.md) · [逐题分析](docs/case_studies.md) · [复现步骤](docs/reproduction.md) · [四项答案](results/answers.csv) · [路径和证据](results/paired.jsonl)

## 为什么修改建图

[v1.0 的关系解析](https://github.com/RichardWang11/SA-Mem-Research/blob/722b2680d9bc478aaa015f89aa159def83947088/experiments/htm_mab_01/bridge_graph.py)按 FactCon 句式枚举关系，例如将 “is married to” 两侧的文本作为主体和客体。Doc 则依据文档标题及别名建立引用，缺少独立标题的 SH-Doc 没有产生可用边。这种实现对数据集格式和句式依赖过强。旧版 MH-Doc 的证据核验也只有 14 题。

v2.0 用事件描述和所在记忆块的原文确定候选实体。各任务共享同一套建图和检索逻辑，保留原始输入的分隔符与来源编号适配。没有专门的事实关系正则、版本管理、额外模型关系抽取或自定义回答指令。主体识别、频率和路径数量仍有启发式约束。

## 回答准确率

表中为答对数。逐题对照 v2.0 与无图基线，胜负分别为由错转对、由对转错。

|任务|配对题数|无图|v1.0|v2.0|胜 / 负|双侧精确 McNemar p|
|---|---:|---:|---:|---:|---:|---:|
|SH-Doc 197K|100|90|90|90|1 / 1|1.0000|
|MH-Doc 421K|99|54|59|60|7 / 1|0.0703|
|FactCon-SH 262K|100|68|70|82|15 / 1|0.00052|
|FactCon-MH 262K|100|5|10|10|7 / 2|0.1797|
|合计|399|217|229|242|30 / 5|0.0000224|
|Acc| |54.39%|57.39%|60.65%| | |

MH-Doc #7 的全量扩图请求被过滤，统一从准确率对照中排除。v1.0 的历史报告使用 400 题。每个任务只有一条历史，FactCon 两项还共享同一条。已在这些题上迭代，逐题检验没有校正共享历史和多重比较，不能据此断言跨历史显著性。

## 证据召回与完整覆盖

箭头表示无图 → v2.0。召回按题平均，完整覆盖列给出命中全部必要来源组的题数，分母为本行核验题数。MH-Doc #7 保留检索记录。来源组由项目核验，四项任务没有统一的 MAB 官方证据链指标。

|任务|核验题|Recall@40|完整@40|Recall@5|完整@5|
|---|---:|---:|---:|---:|---:|
|SH-Doc|15|100% → 100%|15 → 15|100% → 100%|15 → 15|
|MH-Doc|100|95.50% → 97.50%|91 → 95|74.50% → 78.00%|54 → 61|
|FactCon-SH|97|100% → 100%|97 → 97|82.47% → 91.75%|80 → 89|
|FactCon-MH|64|54.69% → 68.75%|11 → 27|35.68% → 54.69%|3 → 20|
|合计|276|87.86% → 91.85%|214 → 234|69.69% → 78.62%|152 → 185|

FactCon-MH 的完整覆盖从 4.69% 提高到 31.25%，但 20 道完整题中只有 7 道答对。SH-Doc 的证据结果来自小规模抽查。上述变化包含候选融合和路径联合重排的共同作用。

## 离线复核

在仓库根目录运行，结果从本分支的逐题记录重算，无需模型、API 或原始历史。

```bash
python -m experiments.memory_agent_bench.evaluation.verify
python -m experiments.memory_agent_bench.evaluation.conditional
python -m experiments.memory_agent_bench.evaluation.comparison
python -m unittest experiments.memory_agent_bench.tests.test_release experiments.memory_agent_bench.tests.test_conditional experiments.memory_agent_bench.tests.test_comparison
```
