# 复现与核验

所有命令均在仓库根目录执行。运行产物只写入忽略的 `out/memory_agent_bench/`。发布结果位于 [results](../results)，原始数据、模型、完整提示、模型回执和密钥不随仓库分发。

## 1　离线核对发布数字

Python 3.10+ 标准库即可。检查两路与三路 RRF、路径次序、最终五块、配对胜负、证据命中及汇总。不要使用 Python 的优化模式，核验依赖断言。

```bash
m=experiments.memory_agent_bench
python -m "$m.evaluation.verify"
python -m unittest "$m.tests.test_release"
```

[paired.jsonl](../results/paired.jsonl) 每行一题，flat 为无图，entity 为全量扩图。head 是单块重排前五，selected 是实际阅读顺序，key 是请求摘要。paths 按事件对重排分数排列。旧版只保留同题正确性，可到 [v1.0](https://github.com/RichardWang11/SA-Mem-Research/tree/722b2680d9bc478aaa015f89aa159def83947088/experiments/htm_mab_01) 核对。原始事实回放与人工核验未随验证脚本重新生成，分组结果在 required 字段。

## 2　官方评分器与模型环境

使用 Linux、SQLite FTS5。主环境使用 Python 3.13，spaCy 单独使用 Python 3.12。下列示例假定已激活干净的主环境。使用同一 Bash 会话并在仓库外准备数据目录。

```bash
set -e
d="$HOME/mab-data"
mkdir -p "$d"
m=experiments.memory_agent_bench
folder=experiments/memory_agent_bench
python -m pip install -r "$folder/requirements.txt"
python3.12 -m venv "$d/nlp"
nlp="$d/nlp/bin/python"
"$nlp" -m pip install -r "$folder/requirements-nlp.txt"
git clone https://github.com/HUST-AI-HYZ/MemoryAgentBench.git "$d/official"
git -C "$d/official" checkout 477003a471ba343a0ca54058c5dff2545656aae0
export PYTHONPATH="$d/official${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$d/nltk"
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python -m "$m.evaluation.verify" --official
python -m unittest "$m.tests.test_graph"
```

官方验证用已保存的回答重算 799 条有效输出，不调用 API。模型模板及输出上限见[配置说明](experimental_setup.md)。

## 3　准备数据与权重

从[固定 MAB 快照](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf/data)下载 Accurate_Retrieval.parquet 和 Conflict_Resolution.parquet 并放在 `$d`。适配器会校验文件摘要。

```bash
python - "$d" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from experiments.memory_agent_bench.common import CONFIG
for k,repo in [('dense','sentence-transformers/all-MiniLM-L6-v2'),
               ('rerank','cross-encoder/ms-marco-MiniLM-L6-v2')]:
    snapshot_download(repo,revision=CONFIG[k],local_dir=Path(sys.argv[1])/'models'/CONFIG[k],
                      allow_patterns=['*.json','vocab.txt','model.safetensors'])
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

## 4　新建记忆和检索

带 `--live` 的命令会在缓存缺失时发起计费 API 调用。通过环境变量 OPENAI_API_KEY 和可选的 OPENAI_BASE_URL 配置服务。已有同一请求的 M1 回执可去掉 `--live`，以 `--cache` 指定按请求摘要命名的 JSON 目录。抽取、英文解析和向量建图按三个独立历史各跑一次。

```bash
python -m "$m.memory.build" "$d" --live
"$nlp" -m "$m.graph.entities"
python -m "$m.graph.build" "$d"
python -m "$m.run" "$d" --limit 1
```

最后一步仅执行每项第一题的检索并生成请求摘要。完整运行后可从各 source 下的 run-flat-entity.jsonl 查看逐题结果。以下命令会生成回答并调用官方评分器。只读已缓存的 Reader 回执时，将 `--live` 换成 `--cached`。

```bash
python -m "$m.run" "$d" --mode flat entity --live
```

从头运行不读取打分标签来建图或排序。换用新模型回执、重新编码向量或改变硬件可能导致不同结果。原始 M1 模型为别名，发布版本的事件数量和排序不保证在重新抽取时完全复现。

## 5　冻结输入的回归验证

以下检查要求本地 M1 输出、历史文本和向量与发布实验相同。程序检查图摘要，重新编码查询、做 BM25、稠密检索和一跳遍历，复用记录中的种子、块排名和路径分数，核对所有 400 题路径及两路 Reader 请求摘要。追加 `--rerank 1` 可对每项首题独立重算单块与路径重排，100 为全部重算。检查遇到差异会停止。独立新跑使用上一节的 run 命令。

```bash
python -m "$m.evaluation.replay" "$d" --rerank 1
```

发布前使用既有 M1 回执、同一批文本的缓存向量和新解析的实体重建三张图，核对全部路径与请求。独立重算了每项首题的完整重排，另对两项 Doc 的全部 1,506 条候选路径完成来源范围对照。

## 6　v2.1 选择性图扩展

第一组命令只依赖标准库。读取冻结的桥接候选和两条检索分支，复算各预算下的动作、留出阈值、答对数、证据和随机对照。字段定义及比较口径见[门控说明](conditional_expansion.md)。

```bash
python -m experiments.memory_agent_bench.evaluation.conditional
python -m unittest experiments.memory_agent_bench.tests.test_conditional
```

第二组命令沿用第 2 至 4 节的环境和本地索引。额外建立主语短语索引。新运行先完成基础检索，只在门控得分严格高于指定阈值时访问图邻居。此例用 0.5 展示接口，默认 0。均不等于整批 184 次预算。命令默认不生成模型回答，追加 `--live` 会发起计费请求。

```bash
"$nlp" -m "$m.graph.nominal"
python -m "$m.run" "$d" --mode conditional --nlp-python "$nlp" --threshold 0.5 --limit 2
```

第三组命令要求与发布实验相同的 M1 和向量。固定无图选块，从每条问题及主语索引重算门控分数，逐字节比较候选和分数文件。模型环境不同时，浮点误差可能引起差异。

```bash
python -m "$m.evaluation.score_gate" "$d" "$nlp"
cmp out/memory_agent_bench/scores.jsonl "$folder/results/bridge_scores.jsonl"
```

门控复用了双分支已经固定的回答，不重新采样。温度为零也不保证未来重新运行 API 得到相同输出。选择率和答对率以冻结结果为准。
