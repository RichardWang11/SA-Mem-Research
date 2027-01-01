# 数据、模型与统计口径

[算法](methodology.md) · [汇总表](../README.md) · [指标 JSON](../results/metrics.json) · [历史规模与校验值](../results/histories.json)

## 四项任务，三条历史

|任务|官方 source|题数|输入批次|记忆块|事件|有向边|
|---|---|---:|---:|---:|---:|---:|
|SH-Doc|ruler_qa1_197K|100|50|485|3,054|11,684|
|MH-Doc|ruler_qa2_421K|100|106|1,002|6,591|22,959|
|FactCon-SH|factconsolidation_sh_262k|100|67|531|17,940|72,893|
|FactCon-MH|factconsolidation_mh_262k|100|同上|同上|同上|同上|

每项只覆盖表中一条指定历史。数据版本、模型修订和检索预算见[固定配置](../configs/benchmark.json)。输入、评测和模型授权以各上游项目为准。

|组件|配置|
|---|---|
|记忆抽取|SA-Mem-M1 的 gpt-4o-mini 模型别名，温度 0，按块生成 JSON|
|语法与实体|spaCy 3.8.16，en_core_web_sm 3.8.0，英文|
|稠密检索|sentence-transformers/all-MiniLM-L6-v2，384 维，归一化点积|
|块与路径重排|cross-encoder/ms-marco-MiniLM-L6-v2|
|Reader|gpt-4o-mini-2024-07-18，温度 0，Doc 上限 50 个输出 token，FactCon 上限 10|
|提示|官方 get_template 的 system / query，均选择 rag。user 输入为记忆正文、两个换行和填入问题的 query|
|判分|MAB 官方 post_process 的 substring_exact_match，无评分模型或评分提示词|

## 两套评价单位

**Acc** 按官方输出逐题计 0 或 1 分。规则匹配可能给包含正确子串但解释错误的回答计分。原始正确数、输出、缺答状态及旧版正确性见 [answers.csv](../results/answers.csv)。无图与全开共有 800 个回答位置，其中 MH-Doc #7 全开请求被过滤。比较时只用双方都有回答的 399 题。v1.0 正确性来自[原始发布](https://github.com/RichardWang11/SA-Mem-Research/tree/722b2680d9bc478aaa015f89aa159def83947088/experiments/htm_mab_01)同题记录。置信判断采用双侧精确 McNemar 检验，只比较正误不同的配对题。

**证据** 采用项目核验的必要来源组。SH-Doc 使用固定抽查的 15 题，MH-Doc 对齐 100 题 HotpotQA 支撑文档。FactCon 使用 MAB 脚本与 MQuAKE 回放，只统计答案一致的 97 道单跳和 64 道多跳。排除的题仍参与回答评价。组号是各历史内从 1 开始的 MemBlock 编号。空数组代表未核验。原问题 ID 的 no 后缀从 0 开始。

每个来源组至少命中一个替代块就计为命中。每题的 Recall@k 为命中组数除以必要组数，再对可核验题取平均。完整覆盖率为所有组均命中的题数除以可核验题数。若两组为 [[10,11],[24]]，只取回 11 时召回为 1/2，取回 11 和 24 时才完整。Top-40 使用融合候选，Top-5 使用最终 Reader 块。这些指标不能直接证明模型使用了证据。

## 工作量与耗时边界

三条历史合计 2,018 块、27,585 个事件、107,536 条有向边。图在已有 M1 上本地构建，不额外调用生成模型。下表为全量扩图的历史 CPU 记录。时间只含热索引的一跳邻居访问和融合，详见[计时记录](../results/graph_work.json)。单块增量按已算无图 40 块后，词法前 20 与扩图候选并集中尚未打分的不同块计。

|任务|额外单块打分|事件对打分|图访问与融合 P50 / P95（ms）|
|---|---:|---:|---:|
|SH-Doc|529|750|0.154 / 0.339|
|MH-Doc|436|756|0.147 / 0.352|
|FactCon-SH|613|765|0.153 / 0.266|
|FactCon-MH|787|767|0.209 / 0.387|

单块增量和事件对均按 100 题累计。计时不含问题编码、基础检索、种子选择、重排、上下文组装或网络请求。没有测量在线端到端加速。
