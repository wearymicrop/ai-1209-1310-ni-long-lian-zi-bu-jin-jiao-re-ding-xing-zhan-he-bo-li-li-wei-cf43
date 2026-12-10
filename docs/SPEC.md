# 数据契约与状态流转规范（corddip_sync）

## 1. 核心数据契约

### 1.1 浸胶采样记录（`DipSampleRecord`）

| 字段 | 类型 | 约束与说明 |
|---|---|---|
| `sample_id` | `str` | 单条采样唯一标识，与 `oven_id`、`roll_id` 构成规范排序键 |
| `roll_id` | `str` | 帘布卷号，`ROLL-SPLICE` 前缀视为换卷填充占位 |
| `oven_id` | `str` | 热定型烘箱编号（如 `OVEN-1`、`OVEN-2`） |
| `cord_grade` | `str` | 帘布规格型号（如 `NY66-1400D2`、`NY66-1890D2`、`NY6-1260D2`） |
| `event_ts` | `int` | Unix 秒级时间戳；须落在 `[watermark_ts - lookback_window_sec, watermark_ts]` |
| `rfl_solids_pct` | `float` | RFL 胶液固含量（%），须有限值 |
| `stretch_tension_n` | `float` | 热定型牵伸张力（N），须有限值 |
| `oven_zone_temp_c` | `float` | 烘箱温区温度（°C），须有限值 |
| `dwell_time_sec` | `float` | 烘箱停留时长（s），须有限值 |
| `peel_force_n` | `float` | 实测粘合剥离力（N），须有限值 |
| `slot_mask` | `int` | `1` 表示有效采样，`0` 表示填充空槽位（零贡献剔除） |

### 1.2 规则版本配置（`DipRuleRevision`）

存储在 `dip_rule_revisions` 表中，字段包括 `rule_version`、`policy_id`、`watermark_ts`、`lookback_window_sec`、`feature_anchors`、`gradient_clip_l2`、`learning_rate`、`min_safe_peel_n`、`delam_z_threshold` 与 `high_tenacity_codes`。

### 1.3 参数检查点快照（`RollCheckpoint`）

存储在 `roll_checkpoints` 表中，包含 `checkpoint_id`、`rule_version`、`lock_rev`（乐观锁单调递增版本号）、`step_count`、`weights`（4 维回归权重）、`bias`、`sample_total`、`batch_digest` 与 `active` 标志位。

## 2. 状态机与事务流转

### 2.1 批次提交与幂等重放

1. 计算 `(rule_version, canonical_records)` 的 `payload_hash`。
2. 查询 `replay_tokens` 表：若 `batch_id` 已提交且 `payload_hash` 一致，直接返回原检查点，设置 `replayed_from_receipt=True`，不重复累加梯度。
3. 新批次经 `fabric_intake -> latex_norm -> oven_reduce -> delam_guard -> peel_accum` 处理，使用 `expected_lock_rev` 发起原子写入。
4. 若账本当前 `lock_rev` 与期望值不符，抛出 `LedgerConflictError` 并立即清空内存中的待提交梯度缓冲区，保证无脏状态残留。

### 2.2 脱层风控分级裁决

- `KEEP`（权重 `1.0`）：常规合格卷或高于中位剥离力且满足安全阈的高强帘布卷。
- `DOWNWEIGHT`（权重 `[0.15, 1.0)`）：接近安全阈下沿或轻度偏低的边界卷，降权参与梯度更新并记录至 `quarantined_rolls`。
- `QUARANTINE`（权重 `0.0`）：剥离力显著跌破安全阈或严重脱层离群卷，完全剥离梯度贡献并阻断批次自动放行。

### 2.3 迟到脱层卷批撤回

调用 `retract_roll` 后，系统在 `quarantined_rolls` 标记 `retracted=1, penalty_weight=0.0`，将该 `rule_version` 下受影响的旧检查点置为 `active=0`，并写入 `ROLL_RETRACT` 审计事件；后续重算或新批次接入时自动剔除该卷所有记录。

## 3. 班次分段上报会话（shift_session）

### 3.1 分段提交契约

沿用 `POST /v1/dip/ingest` 接入接口，请求体新增可选字段即进入分段会话模式：

| 字段 | 类型 | 说明 |
|---|---|---|
| `segment_id` | `str` | 分段标识（必填，触发分段模式）；同 `(batch_id, segment_id)` 重放须携带相同载荷，否则返回 `409 SEGMENT_CONFLICT` |
| `expected_segments` | `int` | 生产端声明的班次分段总数（结算完备度口径之一） |
| `expected_samples` | `int` | 声明的班次样本总数（唯一有效读数 + 终结坏读数达到即完备） |
| `final_segment` | `bool` | 生产端宣告末段；计划未齐时结算并标记 `provisional` |
| `force_settle` | `bool` | 人工强制立即结算，标记 `provisional` 并记录误判风险依据 |

### 3.2 同号复测去重规则

同一 `sample_id` 的多条有效读数只计一次，胜出规则与上报顺序、切分方式无关：
`event_ts` 较新者优先，并列时取内容规范键（`content_key`）较小者。精确重复上报、
段内重复与跨段重复统一适用；整批提交与分段会话共用同一规则，结果逐位一致。

### 3.3 坏读数终结标记

非有限值、超时间窗、已撤回卷的读数不参与训练，登记为 `batch_invalid_marks`
终结标记并计入结算完备度（`unique_valid + invalid_terminal >= expected_samples`
即视为样本齐备）；同号有效读数到达时标记被替换为训练记录。换卷接缝空位
（`slot_mask=0` / `ROLL-SPLICE`）既不入训也不计入完备度。

### 3.4 会话状态机

```
        首个新段到达                系统裁决齐备 / 末段 / 强制
OPEN ──────────────────────> OPEN ────────────────────────────> SETTLED
(累计进度、去重落账)              (执行训练核心、提交检查点)
```

- `OPEN`：段回执、有效读数、坏读数标记与进度计数在单事务内落盘（WAL），
  进程中断后重开自动接上已收进度；段级重放与批次级 replay token 保证
  重试不重复结算。
- `SETTLED`：结算后迟到新段忽略（`late_ignored=True`），检查点不可变。

### 3.5 系统结算裁决（`evaluate_settlement`）

| 条件 | 裁决 | 依据（reason） |
|---|---|---|
| 声明计划（段数/样本数）全部满足 | 立即结算 | `declared plan complete ...; outstanding retests are duplicates and cannot alter weights` |
| `final_segment` 且计划未声明或未齐 | 结算（未齐时 `provisional`） | `producer declared final segment` / `producer closed stream with incomplete plan` |
| `force_settle` | 立即结算，`provisional` | `operator_forced_settlement ...; premature settlement may misjudge release` |
| 其余 | 不结算，放行裁决 `deferred` | 依据列明缺口（`awaiting completion: segments x/y; samples x/y`） |

系统不为复测重复读数等待：声明样本数齐备即结算，复测段到达时按幂等回执处理。
结算时从账本按规范键重放有效读数集，走与整批完全相同的训练核心
（`run_training_core`），并吸收会话期间登记的迟到卷撤回。
