# 接口与数据契约规范（argon_col_purity）

## 1. 样本接入与时间窗契约

每条粗氩塔板遥测记录包含：
- `sample_id`：样本唯一标识
- `tray_index`：粗氩塔板序号（整数）
- `shard_id`：采集分片标识
- `event_ts_ms`：采样事件毫秒时间戳
- `tray_dp_kpa`：粗氩塔板压差（kPa）
- `argon_purity_pct`：氩馏分纯度（百分比，合法范围 `[0.0, 100.0]`）
- `vapor_load_ratio`：气相负荷比（非负）
- `choke_label`：氮塞预警回归/风险目标值
- `sample_weight`：样本权重（填充槽位强制为 `0.0`）
- `is_padding`：微批尾部填充标记

时间窗 `[window_start_ms - late_grace_ms, window_end_ms]` 约束：
- `event_ts_ms > window_end_ms`：视为未来时间窗泄漏，立即抛出 `WindowBoundaryError`。
- `event_ts_ms < window_start_ms - late_grace_ms`：视为超期迟到样本，予以拒绝并计入 `rejected_late`。
- 宽限期内迟到样本标记 `is_late=True` 并纳入当前窗口处理。

## 2. 哨兵隔离与极端尺度约定

- 分析仪断线或越界哨兵（非有限浮点、`tray_dp_kpa <= -500.0`、`argon_purity_pct < 0.0` 或 `> 100.0`、`vapor_load_ratio < 0.0`、`sample_weight < 0.0`）全部隔离，不进入统计矩计算或二叉树叶子集合。
- 当有效样本方差接近零时，标准差下限钳位至 `min_scale_floor`。

## 3. HTTP 接口契约

- `GET /healthz` -> `200`：返回服务状态、`revision`、`rule_version`。
- `GET /routes` -> `200`：返回已注册路由清单。
- `GET /api/v1/argon/state` -> `200`：返回当前激活规则参数、模型权重、`bias`、`step_count` 与 `frozen_batches`。
- `POST /api/v1/argon/batches` -> `200` / `409` / `422`：提交批次计算与对账；版本冲突或冻结批次返回 `409`，时间窗违规或全量异常隔离返回 `422`。
- `POST /api/v1/argon/policies/rollback` -> `200` / `404`：执行版本回滚或指定批次撤回，并冻结后续滞留批次。
- `GET /api/v1/argon/audit` -> `200`：返回近期批前/批后对账流水。
- 未定义路由 -> `404`。

## 4. 事故恢复契约（argon_recovery）

### 4.1 恢复请求

`POST /api/v1/argon/recovery/plan` 与 `POST /api/v1/argon/recovery/execute` 共用同一请求体：

- `incident_id`：事故唯一标识；同一 `incident_id` 的规范请求摘要（SHA-256，覆盖策略、拓扑、阈值与全部段记录）必须一致，否则执行端点返回 `409 idempotency_mismatch`。
- `segments[]`：时间轴分段，每段含 `segment_id`、`records[]`（字段同第 1 节遥测契约）、`role`（`auto|trusted|healthy|drift`）、可选 `source_batch_id` / `source_idempotency_key`、`window_start_ms` / `window_end_ms` / `late_grace_ms`。
- `strategy`：`auto`（默认）/ `segment_stream` / `tower_replay`。
- 可选 `reference_segment_id`、`policy`（新口径规则版本；与账本激活版本不同时，execute 会先经既有 `publish_policy` 入口发布）、`config`（阈值）、`base_weights/base_bias/base_step_count`（默认取账本当前干净检查点）。

`plan` 为纯评估：返回每段 `health`（`TRUSTED_BASELINE/HEALTHY/REGIME_SHIFT_HEALTHY/DRIFT_CONTAMINATED/MARKED_WRONG_BATCH/UNHEALTHY`）、`decision`（`USE_AS_REFERENCE/ADMIT_RECOVERY/ISOLATE_WRONG_BATCH`）、条件调整残差、漂移总幅度、工况距离与理由，以及最终 `strategy` 和 `rationale`，不产生任何写入。

### 4.2 恢复执行与账本不变量

- 漂移/错批段一律 `ISOLATE_WRONG_BATCH`：其记录不进入矩估计与梯度核算，其原 `batch_id` 在主账本中保持 `frozen_batches` 状态。
- 恢复核算对全部 `ADMIT` 段的并集只做一次权重最终化；`tower_replay` 为单棵规范平衡树整塔核算，`segment_stream` 按段/微批归约后在同一 Decimal 累加器汇总。报告必须给出 `equivalence_delta`（所选拓扑 vs 整塔一次核算）与 `cross_topology_delta`（分段流 vs 整塔），二者均须 ≤ `parity_tolerance`。
- 主账本提交 `batch_id=recovery-ledger:<incident_id>`、`idempotency_key=recovery:<incident_id>:canonical`、`status=RECOVERY_COMMITTED`；恢复账本 `recovery_incidents/recovery_segments/recovery_vouchers/recovery_warnings/recovery_audit` 与主账本共用同一 WAL 连接和 `BEGIN IMMEDIATE` 事务纪律。
- 重复 execute（或 CLI 同参重跑）命中 `recovery_incidents` 缓存，返回 `deduplicated=true` 与原 `revision`，不得新增 `batch_commits`、检查点或预警行。
- 旧凭证（事故中 7 个班次凭证）仅通过 `batch_commits` 幂等登记表回读，对账证据动作为 `CACHED_NO_REPOST`；恢复流程绝不以旧 `batch_id` 重新提交（冻结批次再提交仍由主账本抛 `FrozenBatchError` -> `409`）。
- 全部段被隔离时 execute 返回 `422 no_healthy_segment`；时间窗未来泄漏/接入校验失败返回 `422 intake_validation_error`；乐观锁/冻结/幂等冲突返回 `409`。

### 4.3 新预警契约

`GET /api/v1/argon/warnings?incident_id=&segment_id=&level=&limit=` 返回恢复后逐条预警：`warning_id`（`rw:<incident>:<sample_id>`，确定性）、`risk_score`（恢复模型在共享整塔矩下的 sigmoid 风险）、`level`（`NORMAL/WATCH/WARNING/ALARM/SENSOR_FAULT`，阈值来自 `RecoveryConfig`）、`basis`、`features`、`reasons`（门控隔离/长尾降权、纯度/压差物理阈值、z 尾）。`GET /api/v1/argon/recovery/ledger` 返回段判定、班次级 `ShiftWarningSummary`（各级计数、最大/均值风险、班状态、摘要摘要）与审计。

### 4.4 性能预算

内置千级（≥1000 条）演练对照现网 `ArgonColumnPipeline.process_batch` 入口测量：恢复端到端耗时与 `tracemalloc` 峰值内存相对基线的比值均不得超过 `2.0`（见 `PerformanceBudget.within_two_x` 与 `tests/test_argon_recovery.py`）。
