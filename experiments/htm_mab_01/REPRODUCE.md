# 复现与核验

仅复算[主表](README.md)时，在仓库根目录运行 `python -m experiments.htm_mab_01.verify_results` 即可。以下流程将官方答案复评和模型重跑分开。示例使用 Bash。

## 用官方评分器复评 800 条答案

实验使用 Python 3.13、Linux、SQLite FTS5 和 CPU 推理。请在独立环境中使用[实验依赖](requirements.txt)。将 `d` 指向仓库外的工作目录。官方代码与数据版本记录在[冻结配置](frozen_config.yaml)。

```bash
set -e
d="$HOME/mab-data"
mkdir -p "$d"
py=python
"$py" -m pip install -r experiments/htm_mab_01/requirements.txt
git clone https://github.com/HUST-AI-HYZ/MemoryAgentBench.git "$d/official"
git -C "$d/official" checkout 477003a471ba343a0ca54058c5dff2545656aae0
export PYTHONPATH="$d/official${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$d/nltk"
"$py" -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
"$py" -m experiments.htm_mab_01.verify_results --official
"$py" -m unittest experiments.htm_mab_01.test_{single,time,joint,bridge,offline,full,repair,subject,subject_diagnostics} experiments.test_rebuild_memblock
```

复评从 CSV 读取发布答案与模型输出，逐条核对官方得分。此步骤无需调用 Reader，也不需要重新抽取记忆。

## 准备历史和模型

1. 从[固定数据快照](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf/data)下载两份文件，分别放在 `$d/Accurate_Retrieval.parquet` 和 `$d/Conflict_Resolution.parquet`。[适配器](adapter.py)会校验 SHA-256。
2. 下载 MQuAKE 数据并用 MAB 的事实回放脚本生成审计记录。回放只用于核查。
3. 下载两个固定版本的 MiniLM。模型目录以版本号命名。

```bash
git clone https://github.com/princeton-nlp/MQuAKE.git "$d/mquake"
git -C "$d/mquake" checkout fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd
"$py" "$d/official/utils/audit_factconsolidation.py" \
  "$d/Conflict_Resolution.parquet" "$d/mquake/datasets" > "$d/audit.jsonl"
"$py" - "$d" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path("experiments/htm_mab_01/frozen_config.yaml").read_text())
for key, repo in [("dense", "sentence-transformers/all-MiniLM-L6-v2"),
                  ("rerank", "cross-encoder/ms-marco-MiniLM-L6-v2")]:
    rev = config[key]
    snapshot_download(repo, revision=rev, local_dir=Path(sys.argv[1]) / "models" / rev,
                      allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
```

## 从头重跑

以下流程会写入 `out/htm_mab_01/` 并更新本目录的结果文件，建议用新的工作树。带 `--live` 的命令在缺少缓存时会调用计费 API。先在环境中配置 `OPENAI_API_KEY`，按需配置 `OPENAI_BASE_URL`。已有完整本地缓存时可去掉 `--live`。不要提交密钥或缓存。

实验将每条历史作为一个会话，按 4,096 token 增量输入，继续应用 SA-Mem 的 512 / 2,400 token 缓冲阈值。每个 MemBlock 独立抽取。FactCon 先核对事实号与源消息的映射，再使用修复后的记忆重做检索。图实验共享抽取结果。

```bash
export OPENAI_API_KEY_PROFILE=memory-agent
mab=experiments.htm_mab_01
for source in ruler_qa2_421K factconsolidation_mh_262k; do
  "$py" -m "$mab.baseline" "$d" --source "$source" --stage qa --full --live
done
"$py" -m "$mab.summarize_full" "$d"
"$py" -m "$mab.repair_sources" "$d/models"
"$py" -m "$mab.search_repaired" "$d"
"$py" -m "$mab.compare_repaired" "$d"
"$py" -m "$mab.score_repaired" "$d" --live

"$py" -m "$mab.run_subject" "$d" --full
"$py" -m "$mab.score_subject" "$d" --arm C --full --live
"$py" -m "$mab.diagnose_subject" "$d" --arm C
"$py" -m "$mab.run_bridge" "$d" --full
"$py" -m "$mab.score_subject" "$d" --arm D --full --live
"$py" -m "$mab.diagnose_subject" "$d" --arm D
"$py" -m "$mab.run_joint" "$d" --full
"$py" -m "$mab.score_joint" "$d" --full --live
"$py" -m "$mab.diagnose_joint" "$d"
"$py" -m "$mab.audit_joint_conflicts" "$d"

for source in ruler_qa2_421K factconsolidation_mh_262k; do
  "$py" -m "$mab.run_time" "$d" --source "$source" --full --live
  "$py" -m "$mab.score_time" "$d" --source "$source" --full
done
"$py" -m "$mab.run_control" "$d" --full --live
"$py" -m "$mab.score_control" "$d" --full

"$py" -m "$mab.baseline" "$d" --source ruler_qa1_197K --stage build --live
for source in ruler_qa1_197K factconsolidation_sh_262k; do
  "$py" -m "$mab.run_single" "$d" "$source" --full
  "$py" -m "$mab.score_single" "$d" "$source" --full --live
  "$py" -m "$mab.diagnose_single" "$d" "$source"
  "$py" -m "$mab.verify_single" "$d" "$source"
done
"$py" -m "$mab.verify_results" --official
```

抽取和回答依赖外部模型，重新调用可能产生不同文本。[人工复核清单](reviewed_sources.json)只适用于内容指纹相同的事实和事件。如果来源修复遇到新的歧义，需对照原文核实后更新清单。修复脚本会拒绝覆盖已有修复目录。
