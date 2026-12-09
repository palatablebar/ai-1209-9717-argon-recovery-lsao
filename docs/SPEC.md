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
