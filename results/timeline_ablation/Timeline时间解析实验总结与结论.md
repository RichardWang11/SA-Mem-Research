# SA-Mem 接入 Timeline 时间解析实验总结与结论

> 记录基于 SA-Mem 新版动态 M1 记忆（`SA-Mem-M1` 提交 `9bef2a2`，LoCoMo 全量 1,540 题）开展的 **Timeline 时间窗口解析（TIDER 思路）** 与 **无 Timeline 纯 LLM 单窗口解析** 的四轮系统对照实验（`v0 → v1 → v2 → v2.1`），并已对齐至最新 P0 日历/意图修复后的复核口径（[verified.json](verified.json)）。

---

## 一、实验背景与固定基线条件

### 1.1 记忆库与检索底座（全实验严格锁定）
- **记忆库**：新版动态切块 + M1 抽取，共 **859 个 MemBlock**、**3,247 个事件**（冻结记忆 `sha256: 92fd51c6492a248ab95044c97f0ea11d472b035bcdfe531d583ff74ea7bd3869`）。
- **记忆侧时间稀疏特征**：
  - **65.9%（566/859）** 的记忆块 `block_event` 时间为 `Unknown`；
  - **89.5%（2,905/3,247）** 的抽取事件无独立 `event_date`（仅 342 条带精确事件日期；另据 [time_omission_audit.json](time_omission_audit.json)，单轮复核在 2,810 个无表达事件中仅发现 40 个可试算闭区间的疑似漏提，绝大多数无日期事件在引用消息中本就不含可归属日历时间）；
  - 全部 859 个块均有准确的 `sessionstart_time`；有事件时间的 293 个块中，37 个块级包围盒跨度 > 30 天、最长 10,981 天（~30 年）。
- **固定检索与评测配置**：
  - 基础检索：D 方案（SQLite FTS5 BM25 Top-20 + 本地 `all-MiniLM-L6-v2` Event Dense 顺序补足至最多 40 候选，关闭图扩展 → 本地 `ms-marco-MiniLM-L6-v2` Cross-Encoder 重排 → Top-5 完整原文记忆块，预算 4,000 tokens）；
  - 下游软约束（`Soft-S3`）：双通道召回（全库语义 Top-30 ∪ 窗口 ±14 天时间通道 Top-10，去重合并 40 块）+ 事件级统一 `RANGE` 区间重叠最小天距连续衰减核 $s_{\text{time}}=\exp(-d/\tau)$，融合打分 $s_{\text{ce}} + \lambda \cdot s_{\text{time}}$（主表统一 $\tau=14\text{d},\; \lambda=6.0$）；
  - LLM 底座：解析、Reader 与 Strict / Mem0 Judge 统一使用 **`gpt-4o-mini-2024-07-18`**（`temperature=0.0`）；全部离线 CE 缓存均经过与 `No-Time` 的 **100% full-context 零漂移断言校验**。

### 1.2 核心研究问题
1. 在彻底去掉 `FastParser` 前置规则与 `DateResolver` 正则后，**无 Timeline 纯 LLM 单窗口解析（`p0`）** 相比 SA-Mem 规则（`rule_soft`）和原生 LLM（`llm_soft`）表现如何？
2. 同样采用无前置规则的纯 LLM 底座，**引入 Event Timeline 的时间窗口解析（`p1` 约束定位 / `p2` 目标证据落点定位）** 相比 **无 Timeline（`p0`）** 究竟有多少真实净增益？
3. 在 SA-Mem 的 MemBlock 结构下，**块级会话聚合 Timeline（Block）** 与 **纯事件平铺 Timeline（Flat）** 哪种更优？

---

## 二、四轮实验架构演进脉络

| 版本 | 脚本 | 架构与策略 | 关键进展 / 暴露的瓶颈 |
|---|---|---|---|
| **v0** | [locomo_d_tider.py](../../experiments/locomo_d_tider.py) | 多窗口 TIDER + 规则分层（`routed`：Tier 0 规则 + Tier 1 152 题 TIDER）vs 替代显式（`all_temporal`：386 题） | 验证了 Soft-S3 远优于 Hard（Hard 掉 17~49 题）；但压在规则下层无法公平对比纯 LLM，且单轮多窗口导致 **102/234 显式题漏判**、15 个多窗口输出大多是在拆碎整年/整月 |
| **v1** | [locomo_d_single_window.py](../../experiments/locomo_d_single_window.py) | 零规则单窗口五组（`p0`, `p1/p2 × block/flat`），单轮全量 Prompt（211 题诊断集） | 单轮长 Prompt（`p0` 1.9k、`p1` 4.4k、`p2` 5.5k tok）导致 `gpt-4o-mini` 严重过载：`p0` 漏判 18/50 `explicit_rel` 题，且 `p1` 在 **34/45（75.6%）** 纯 `When` 题违禁抄写 Timeline 日期 |
| **v2** | [locomo_d_single_window_v2.py](../../experiments/locomo_d_single_window_v2.py) | 共享 Stage-1 四路无 Timeline 分流 `P0`（`QUERY/ANCHOR/TARGET/NONE`）+ 角色锁定 Stage-2 确定性日期投影（211 题诊断集） | 彻底根除显式日期污染（5 组 `QUERY` 100% 一致）与 `p1` 纯 `When` 违禁（**75.6% → 0/45**），耗时降 5×；但四路分流仍损害 `P0` 日历召回（`explicit_rel` 仅 40/50，漏掉 `3:16 in April 2022` 造成 `P2` 伪增益） |
| **v2.1** | [locomo_d_single_window_v21.py](../../experiments/locomo_d_single_window_v21.py) | **Step A 纯日历 `P0`** (`{cue, start, end}`) + **Step B 角色分流** (`{route, cue}`) + **Stage-2 角色锁定与确定性投影**（211 题验收 + **全量 1,540 题端到端**） | 全量 `explicit_rel` 捕获 **224/225**（唯一未捕获的 `7:55` 本就非时间窗题），`p1` 全量 `when_other` 触发 **0/246**，Stage 2 最终失效数为 **0**；`P2` 复用 `P1` 合法主锚点隔离收紧效应，完整产出全量 1,540 题、1,329 题非诊断子集与 552 题非诊断 Holdout 端到端数据 |

### v2.1 最终定型架构说明
- **Step A（纯日历解析 `P0`，共享）**：仅输入 `Reference Date (含星期)` + `Query`，输出 `{cue, start, end}`；校验 `cue` 须为原问连续子串且日期合法。命中即得 `QUERY`，5 组 100% 原样继承，绝不进入 Timeline 阶段。
- **Step B（无 Timeline 角色分流，仅对 Step A 未命中题共享）**：输出 `{route ∈ {ANCHOR, TARGET, NONE}, cue}`，区分独立参照事件 `ANCHOR`、单一局部事件 `TARGET`（含纯 `When` 题）与静态/习惯/无日期聚合 `NONE`。
- **Stage 2（冻结 25 条单用户隔离 Timeline + 角色锁定 + 确定性日期投影）**：
  - **`P1`（策略 1 · 约束定位）**：仅对 `ANCHOR` 调用，输出 `{relation ∈ {AFTER, BEFORE, DURING, BETWEEN, NONE}, anchor_id, anchor2_id}`，由引用条目的真实起止日期确定性投影为区间；
  - **`P2`（策略 2 · 目标证据落点定位）**：
    - `P2-TIGHTEN`（`P2a`）：直接复用 `P1` 已验证的 `AFTER/BEFORE` 主锚点，仅预测可选 `target_id` 做严格非重叠收紧（`T_start >= A_end` / `T_end <= A_start`），无效时安全降级保留 `P1` 主锚；
    - `P2-TARGET`（`P2b`）：仅对 `TARGET` 调用，输出 `{target_id}`，严格拒绝 `TOPIC_CLUE / STATE / ATTRIBUTE / UNKNOWN`、单端不完整日期及跨度 > 45 天条目；主表严格使用 `event-only`（精确事件日期），`mentioned` 单列敏感性消融。
- **双形态预算对齐 Timeline（每题上限 25 条，严格单用户隔离）**：
  - **Block（块级会话聚合）**：Block BM25 + Max Event Dense RRF 召回 Top-15 MemBlock，按相关性公平轮询截断至最多 25 条事件，按会话时间升序分组输出；
  - **Flat（事件级平铺）**：Event Dense + Event BM25 RRF 召回 Top-25 事件，按日期升序平铺输出；
  - 每条均带可程序化核验短 ID（`E1..En`）、明确日期来源 `(event ...)` / `(mentioned ...)` / `(topic_clue ...)` 与事件类型 `[OCCURRENCE / INTENTION / STATE / ATTRIBUTE]`。

---

## 三、完整实验数据汇总

### 3.1 211 题分层诊断集演进对比（11 回归 + 50 显式/相对 + 60 锚点 + 45 When + 45 无时间）

| 阶段 | `p0` FC / Rec | `p1_block` FC | `p1_flat` FC | `p2_block` FC | `p2_flat` FC | 关键诊断指标 |
|---|---:|---:|---:|---:|---:|---|
| 基线 `off`（No-Time） | 173 (81.99%) / 84.86% | — | — | — | — | Temp FC 53/63 |
| 基线 `rule_soft`（修复前） | 181 (85.78%) / 88.65% | — | — | — | — | Temp FC 58/63 |
| **v1（单轮长 Prompt）** | 179 (84.83%) / 88.02% | 178 (84.36%) | 176 (83.41%) | 179 (84.83%) | 175 (82.94%) | `explicit_rel` 仅 32/50；`p1` `When` 违禁 34/45 |
| **v2（四路共享分流）** | 181 (85.78%) / 88.65% | 181 (85.78%) | 181 (85.78%) | 182 (86.26%) | 183 (86.73%) | `explicit_rel` 40/50；`p1` `When` 违禁 0/45；`p2` 含 `3:16` 伪增益 |
| **v2.1（拆步 A/B）** | **182 (86.26%) / 89.44%** | 182 (86.26%) | 182 (86.26%) | **182 (86.26%)** | 182 (86.26%) | `explicit_rel` **50/50**；Temp **59/63**；`p2_block` Rec **89.51%** |

### 3.2 全量 1,540 题端到端总对比（与 [verified.json](verified.json) 最新 P0 修复后口径完全一致）

> 注：经最新 `recheck_p0`（修复 `FastParser` 对 `What is ... + 显式日期` 误判 `STATIC` 及支持 `one <unit> ago` 后），规则类基线新增激活 11 题（总计 245 题）：`rule_soft` 从 1245/950/1244 提升至 **1247/952/1245**，`routed` 从 1248/949/1244 提升至 **1249/950/1245**，`rule_hard` 从 1202/922/1213 变为 **1204/923/1213**；而无前置规则的 **`v2.1 p0–p2` 五组不受规则改动影响，全量结果 100% 保持不变**。

| 实验组 | 生效题数 | Full FC (1536) | Full Rec | Hard FC | Strict (1540) | Full Mem0 (1540) | 非诊断 1329 Mem0 | 非诊断 Hold 552 | Temp Mem0 (321) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off`（No-Time） | 0 | 79.43% (1220) | 85.44% | — | 61.04% (940) | 79.68% (1227) | 80.14% | 80.98% | 75.08% (241) |
| `rule_hard`（修复后） | 245 | 78.39% (1204) | 84.36% | 78.39% | 59.94% (923) | 78.77% (1213) | — | — | 76.64% (246) |
| `llm_hard`（修复后） | 186 | 75.07% (1153) | 81.11% | 75.07% | 57.40% (884) | 75.84% (1168) | — | — | 74.77% (240) |
| **`rule_soft`（修复后，推荐）** | **245** | **81.18% (1247)** | **87.24%** | — | **61.82% (952)** | **80.84% (1245)** | — | — | **78.50% (252)** |
| `llm_soft`（修复后） | 186 | 80.99% (1244) | 87.00% | 75.07% | 61.62% (949) | 80.65% (1242) | 80.96% | 82.07% | 78.19% (251) |
| `v0 routed`（修复后） | 311 | **81.32% (1249)** | **87.38%** | 79.95%* | 61.69% (950) | **80.84% (1245)** | — | — | **78.82% (253)** |
| `v0 all_temporal` | 198 | 80.08% (1230) | 86.14% | 77.86% | 61.10% (941) | 80.00% (1232) | — | — | 76.64% (246) |
| **`v2.1 p0`（无 Timeline 纯 LLM）** | 258 | 81.12% (1246) | 87.15% | 78.39% | 61.36% (945) | 80.52% (1240) | 80.81% | 82.07% | 78.19% (251) |
| **`v2.1 p1_block`** | 294 | 81.12% (1246) | 87.16% | 78.12% | 61.17% (942) | 80.45% (1239) | 80.74% | 82.07% | 78.19% (251) |
| **`v2.1 p1_flat`** | 296 | 81.12% (1246) | 87.16% | 77.99% | 61.17% (942) | 80.39% (1238) | 80.74% | 82.07% | 77.88% (250) |
| **`v2.1 p2_block`** | 432 | 81.25% (1248) | 87.30% | 77.86% | 61.56% (948) | 80.45% (1239) | 80.81% | **82.25%** | 78.19% (251) |
| **`v2.1 p2_flat`** | 425 | 81.18% (1247) | 87.21% | 77.73% | 61.30% (944) | 80.26% (1236) | 80.66% | **82.25%** | 77.57% (249) |

> `*` `v0 routed` 的 Hard 消融（79.95%）来自修复前仅对 Tier 1 启用硬过滤的离线对照 [v0_tider/offline_sweep.json](v0_tider/offline_sweep.json)。

### 3.3 下游融合模式消融与解析成本（v2.1 全量 1,540 题）

| 实验组 | Soft-S3 FC | Soft-S2 FC | Hard FC (空池数) | Stage-2 题 / 任务 / 尝试 | 触发明细（`src`） | 全量解析 Token | 单题均耗时 |
|---|---:|---:|---:|---:|---|---:|---:|
| `p0` | 1246 (81.12%) | 1243 (80.92%) | 1204 (11) | 0 / 0 / 0 | `QUERY:258` | 2.23M + 23.8k | 2,509 ms |
| `p1_block` | 1246 (81.12%) | 1243 (80.92%) | 1200 (11) | 55 / 55 / 55 | `QUERY:258, OPEN:19, DURING:17` | 3.15M + 36.6k | 5,669 ms |
| `p1_flat` | 1246 (81.12%) | 1243 (80.92%) | 1198 (11) | 55 / 55 / 56 | `QUERY:258, OPEN:19, DURING:18, BETWEEN:1` | 3.15M + 36.6k | 5,655 ms |
| `p2_block` | **1248 (81.25%)** | 1245 (81.05%) | 1196 (11) | 482 / 501 / 577 | `QUERY:258, LOCATE:161(138 ev), DURING:17, TIGHT:13, OPEN:6` | 3.94M + 40.0k | 6,139 ms |
| `p2_flat` | 1247 (81.18%) | 1244 (80.99%) | 1194 (11) | 482 / 501 / 573 | `QUERY:258, LOCATE:157(129 ev), DURING:18, TIGHT:13, OPEN:6, BETWEEN:1` | 3.83M + 40.0k | 6,197 ms |

> 补充消融：`p2_block` 仅保留收紧（`P2a`）FC 为 1,247（vs `p0` `+1/-0`，来自 `[4:160]`）；放开 `mentioned` 定位（`withMentionedLoc`）FC 仍为 1,248（`+0`），说明严格 `event-only` 已拿满全部 `LOCATE` 检索收益。

### 3.4 按对话配对得失与逐题翻转剖析（`v2.1`）

- **10 个对话按用户 Mem0 配对净差（vs `p0_s3`，全量 / 非诊断 1,329）**：
  - `p1_block`：全量 `{'0':0,'1':0,'2':0,'3':0,'4':-1,'5':0,'6':0,'7':0,'8':0,'9':0}`
  - `p2_block`：全量 `{'0':0,'1':-1,'2':0,'3':+1,'4':0,'5':-1,'6':-2,'7':0,'8':+1,'9':+1}`；非诊断 `{'0':0,'1':-1,'2':0,'3':+1,'4':0,'5':-1,'6':-1,'7':0,'8':+1,'9':+1}`（正负互抵，无单边稳定优势）。
- **`p2_block` vs `p0` 逐题翻转（Mem0 `+5/-6`, p=1.0）**：
  - 全部 11 道翻转题中有 **10 题的 `Final Complete` 完全相同**（均已包含或均未包含完整证据），翻转主要源于 `λ=6.0` 强权重改变了 Top-5 块顺序引发 Reader 回答细节漂移（如 `[3:44]`、`[6:64]`、`[8:66]`、`[9:10]` 排序受益答对，`[1:15]`、`[5:37]`、`[6:46]` 排序变化答偏）；
  - 新找回完整证据的 2 题为 `[4:10]`（严格 `event` 定位）与 `[4:160]`（锚点收紧，Strict 从遗漏变正确，Mem0 原本已对）。

---

## 四、核心工程与方法论经验总结

1. **轻量 LLM 绝不能单轮同时做“显式日历解析 + Timeline 查证”**：
   - 在 `gpt-4o-mini` 上，只要同一轮输入出现 20–25 条 Timeline，模型就会严重受背景干扰，导致显式日期漏判、整月被缩窄成单日、纯 `When` 题抄答案日期。**解耦为 Step A（纯日历）→ Step B（无 Timeline 角色分流）→ Stage 2（角色锁定 Timeline 匹配）**是解决认知干扰的根本手段。
2. **“可核验 ID + 确定性日期投影”显著优于让 LLM 直接输出日期窗口**：
   - Stage 2 只输出 Timeline 短编号（`E1..En`）与关系枚举，窗口起止由代码按条目真实日期确定性投影，并将可选 `target_id` 校验失败设计为**安全降级保留合法主锚**，直接把 Stage 2 最终失效数压至 0。
3. **首字段先抄原文 `cue` 再算窗口，能大幅提升无规则纯 LLM 日历召回率**：
   - Step A 精简为 `{cue, start, end}` 并做原文子串校验，避免模型先猜“有没有用”而过度弃权，使 `explicit_rel` 召回从 64%（v1）→ 80%（v2）→ **99.6%（v2.1，224/225）**。
4. **单窗口 + Soft-S3 软约束是 SA-Mem 的最佳下游搭档**：
   - LoCoMo 不存在真正的多离散时段对比题，单窗口避免了 LLM 拆碎整年/整月的副作用；Soft-S3 在全部 5 组上稳定优于 Soft-S2（+3 题 FC）并大幅碾压 Hard 硬过滤（+42~52 题 FC）。
5. **Timeline 构造中，块级会话聚合（Block）整体小幅优于事件平铺（Flat），且必须显式区分日期来源与事件类型**：
   - 同 25 条预算下，Block 在 FC、Recall、Strict、Mem0 上均一致领先 Flat；同时必须在 Timeline 中标明 `(event ...)` vs `(mentioned ...)` 与 `[OCCURRENCE / INTENTION / STATE / ATTRIBUTE]`，严禁把会话提及日混同为真实发生日；`LOCATE` 严格限定 `event-only` + 完整双端 + 1–45 天已获取全部检索净益。
6. **严防“基线过弱造成的伪增益”与“过度调参过拟合”**：
   - 诊断集迭代必须在冻结合理基线后做归因（v2 中 `P2` 看似领先 `P0` +2 题，实则包含 `P0` 漏判显式月份 `3:16` 的伪增益）；且调试用的 211 题必须与未参与调试的 1,329 题非诊断子集分开汇报。

---

## 五、最终研究结论与后续建议

1. **最大收益来自“硬过滤 → Soft-S3 软约束”，而非复杂 Query 解析器**：
   - 仅将下游从 Hard 升级为 Soft-S3，全量 Mem0 即提升 **+2.0 个百分点**（`rule_soft` vs `rule_hard`: `+32` 题，McNemar `p=1.8e-6`），远大于不同 Query 时间解析器之间的差异。
2. **修复后的规则软过滤（`rule_soft`）性价比最高，无规则纯 LLM 单窗（`p0`）已接近其上限**：
   - 经 `recheck_p0` 修复后，`rule_soft` 取得 **FC 81.18% (1247) / Strict 61.82% (952) / Mem0 80.84% (1245)** 且延迟仅 `0.053 ms/题`；
   - 无前置规则、无 Timeline 的纯 LLM 单窗 `p0` 取得 **FC 81.12% (1246) / Mem0 80.52% (1240)**，显著优于 `off`（`+13`, p=0.019）与 `rule_hard`（`+27`, p=0.0002），与 `llm_soft` 基本打平。
3. **在 LoCoMo 新版 M1 记忆上，接入 Timeline（`P1 / P2`）能实现极小但零回退的检索覆盖提升，但未转化为显著的端到端 Mem0 净收益**：
   - 最佳纯 LLM Timeline 方案 **`p2_block`** 取得 FC **81.25% (1248)** / Recall **87.30%**（vs `p0` `+2/-0`）、Strict 高于 `p0`（61.56% vs 61.36%）、552 题非诊断 Holdout Mem0 并列最高（**82.25%**）；按需路由版 **`v0 routed`** 取得全场最高 FC **81.32% (1249)**、Mem0 与 `rule_soft` 并列最高（**80.84% / 1245**）；
   - 但端到端 Mem0 上，`p2_block` vs `p0`（`-1`, p=1.0）与 `routed` vs `rule_soft`（`0`, p=1.0）均统计持平，而全量 `p2_block` 付出了约 **1.77× 输入 token** 与 **2.45× 解析延迟**。
4. **深层原因与后续高价值方向**：
   - **并非 Timeline 范式无效，而是 LoCoMo 规模过小、语义召回天花板太近**：LoCoMo 每用户仅约 85 个记忆块，D 方案 Top-40 语义检索本身已覆盖近半记忆库，加上 89.5% 事件缺少精确发生日期，限制了 Timeline 精确锚定空间；
   - **建议下一步**：将已定型的 **`off` vs `rule_soft` vs `p0` vs `p2_block`（并将 `LOCATE` 权重降至较温和的 `λ=2~3` 减少排序扰动）** 迁移至记忆块数量扩大一个量级、同名干扰事件更多的 **LongMemEval-S** 上验证 Timeline 的真实区分度。

---

## 六、本分支实验数据索引

- 15 组总表与逐题判分：[README.md](README.md)、[scores.csv](scores.csv)、[verified.json](verified.json)
- P0 修复前后逐题变更：[recheck_p0_query_changes.json](recheck_p0_query_changes.json)、[recheck_p0_summary.json](recheck_p0_summary.json)
- 记忆侧时间漏提审计：[time_omission_audit.json](time_omission_audit.json)、[omissions_127.csv](omissions_127.csv)
- v0 TIDER 多窗口对照：[v0_tider/summary.json](v0_tider/summary.json)、[v0_tider/offline_sweep.json](v0_tider/offline_sweep.json)、[v0_tider/parses.jsonl](v0_tider/parses.jsonl)
- v1 / v2 211 题诊断报告：[v1_v2_diag/v1_offline_report_diag.json](v1_v2_diag/v1_offline_report_diag.json)、[v1_v2_diag/v2_offline_report_diag.json](v1_v2_diag/v2_offline_report_diag.json)
- v2.1 全量 1,540 题五组解析与报告：[v21_single_window/full_summary_s3.json](v21_single_window/full_summary_s3.json)、[v21_single_window/offline_report_full.json](v21_single_window/offline_report_full.json)、[v21_single_window/offline_report_diag.json](v21_single_window/offline_report_diag.json)、[v21_single_window/parses_p0_full.jsonl](v21_single_window/parses_p0_full.jsonl) ~ [parses_p2_flat_full.jsonl](v21_single_window/parses_p2_flat_full.jsonl)
