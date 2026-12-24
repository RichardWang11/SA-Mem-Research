# SA-Mem-M1

M1 rebuilds frozen SA-Mem MemBlocks with one model request per block. The request extracts the topic, keywords, event types, source turns, and verbatim temporal expressions. Local rules resolve each expression against its source turn and preserve the distinction between event time and session time. The output retains the original block boundaries and source coverage.

## Run

Use Python 3.12 on Linux and install the dependencies from this directory.

```bash
python -m pip install -r requirements.txt
python -m unittest experiments.test_rebuild_memblock
```

Supply the raw benchmark files and the corresponding frozen `final_boxes_content.jsonl` files. Place each frozen file under `out/<archive>/` within this directory. The cohort JSON selects the raw file and histories. The build reads only the histories selected by the cohort.

- LoCoMo uses `LoCoMo.path` and `LoCoMo.conversations`. Each conversation entry includes `user_id` (the zero-based raw record index) and `sample_id`. The archive is `locomo-all-user`.
- HaluMem uses `HaluMem.path` and either a single `uuid` with a `cases` list or a `users` list with per-user `uuid`, `cases`, and `archive` fields. Each case includes a zero-based `session_index`. The single-user archive defaults to `halu-2e36c193`.
- LongMemEval-S uses `LongMemEval_S.path`, `LongMemEval_S.cases` with `question_id` entries, and optionally `LongMemEval_S.archive`. An explicit archive selects one frozen input; the original experiment's archive names are recorded in the build script.

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in the environment, then run the build. The experiment default is `gpt-4o-mini`.

```bash
python -m experiments.rebuild_memblock \
  --cohort /path/to/cohort.json \
  --dataset locomo \
  --output-dir out/locomo-m1
```

Use `--dataset halumem`, `--dataset longmemeval`, or `--dataset all` for the other inputs. Use `--resume` with the same settings to continue from completed session checkpoints. The output includes `final_boxes_content.jsonl`, `build_stats.json`, and per-request token usage. The existing tests use simulated API responses.
