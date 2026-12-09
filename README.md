> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# argon_col_purity

大型深冷空分精馏塔粗氩塔板压差与氩馏分纯度微批梯度累积与重排等价服务。

## 运行环境

- Python 3.11+（仅使用标准库，无第三方依赖）
- SQLite WAL 持久化账本（默认 `/data/argon_col_purity.sqlite3`）

## 目录结构

- `src/argon_col_purity/cryo_tray_intake/`：塔板压差与氩馏分纯度批次接入、窗口检查与微批切分
- `src/argon_col_purity/distill_mask_norm/`：极端尺度压差归一化、断线分析仪哨兵隔离与填充零掩码
- `src/argon_col_purity/column_tree_red/`：跨塔板与分片的规范键平衡二叉树确定性归约
- `src/argon_col_purity/argon_grad_step/`：氮塞预警模型梯度微批累积、范数裁剪与版本化衰减步进
- `src/argon_col_purity/nitrogen_choke_gate/`：氮塞异常离群隔离、高负荷长尾降权与一致性阈值裁决
- `src/argon_col_purity/asu_ckpt_wal/`：SQLite WAL 精馏规则版本账本、检查点快照、幂等提交与回滚冻结
- `src/argon_col_purity/tray_audit_view/`：批前/批后数值对账摘要、端到端流水线编排与审计查询
- `src/argon_col_purity/argon_recovery/`：分析仪漂移事故的健康段/工况可比性评估、恢复账本（幂等）、整塔等价分段核算与新预警扇出
- `src/argon_col_purity/argon_replay_bench/`：五态重排等价验证器与 `tracemalloc` 线性性能基准
- `src/argon_col_purity/cli.py` 与 `src/argon_col_purity/http_api.py`：CLI 子命令与标准库 HTTP 服务

## 常用命令

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m argon_col_purity.cli demo
PYTHONPATH=src python3 -m argon_col_purity.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m argon_col_purity.cli fault-replay
PYTHONPATH=src python3 -m argon_col_purity.cli recover --demo
PYTHONPATH=src python3 -m argon_col_purity.cli recover --scenario path/to/recovery_scenario.json --out-dir recovery_out
PYTHONPATH=src python3 -m argon_col_purity.cli serve --host 0.0.0.0 --port 8000
```

## 事故恢复：恢复账本与新预警（argon_recovery）

当氩分析仪漂移把错批写入 WAL 账本、撤回（rollback + retract）又把其后数班健康塔板批次一并冻结时，`argon_recovery` 子包从既有 CLI/HTTP 入口交付两套产物：

- **恢复账本**：`recovery_incidents / recovery_segments / recovery_vouchers / recovery_warnings / recovery_audit` 表（与主账本共用同一 SQLite WAL 连接），记录每个班次段的健康判定、工况可比性距离、隔离/采纳决策、规范请求摘要、恢复凭证与重跑证据；主账本额外写入一条 `RECOVERY_COMMITTED` 检查点（批次号 `recovery-ledger:<incident_id>`，幂等键 `recovery:<incident_id>:canonical`）。
- **新预警**：用恢复后的模型与新口径共享塔段矩，对全部健康段逐条重算风险分与等级（`NORMAL/WATCH/WARNING/ALARM/SENSOR_FAULT`），并给出班次级汇总与新旧口径对账。

内置确定性事故演练（7 个班次、1280 条读数：可信锚点 1 班、漂移错批 2 班、撤回后健康班 4 班，其中 c2 为高负荷工况偏移班）：

```bash
PYTHONPATH=src python3 -m argon_col_purity.cli recover --demo --out-dir recovery_out
# 产物：recovery_out/recovery_ledger.json（完整恢复报告+对账+性能预算）
#       recovery_out/recovery_warnings.json（新预警 + 旧口径预警 + 对账）
#       recovery_out/argon_recovery.sqlite3（主账本 + 恢复账本）
# 同参数再次运行：命中恢复账本幂等缓存，返回 ok_cached/deduplicated，不新增修订与预警
```

取舍逻辑（`RecoveryConfig` 阈值可调）：

1. 以可信锚点拟合 `纯度 ~ 1 + 压差 + 负荷` 条件模型，用**条件调整后纯度残差**与跨段总漂移幅度识别分析仪漂移（区分真实工况变化）；再用矩空间标准化距离度量**工况可比性**。
2. 漂移/显式标记错批 → `ISOLATE_WRONG_BATCH`，不进入核算，其原凭证保持冻结；其余断裂序列按时间序组织。
3. `auto` 策略：存在被隔离错批、或健康段工况不可比/出现漂移残差时选 `tower_replay`（整塔一次核算，最稳）；全部健康且可比时选 `segment_stream`（逐段流式累积 + 分段凭证，内存有界、保留工况演进轨迹）。也可用 `--strategy segment_stream|tower_replay` 强制。
4. 两种拓扑都在**单次最终化**边界内共享同一套整塔矩与规范键平衡树归约；分段/分批/重排结果与字面整塔一次核算的最大权重差 ≤ `parity_tolerance`（演练中为 `0.0`），报告同时给出 `equivalence_delta` 与 `cross_topology_delta`。
5. 旧凭证只通过幂等登记表回读（`CACHED_NO_REPOST`），绝不用原 batch_id 重提；同一 incident 的恢复重跑只返回缓存回执。
6. 千级读数性能预算对照现网 `process_batch` 入口实测：耗时与峰值内存比值均 ≤ 2.0（1280 条演练约 1.7× / 1.3×），结果写入报告 `performance` 字段并由 `tests/test_argon_recovery.py` 强制。

外部场景 JSON 契约见 `tests/fixtures/recovery_small_scenario.json`（顶层 `incident_id/strategy/reference_segment_id/policy/config/segments[]`，每段含 `segment_id/role/source_batch_id/source_idempotency_key/window_start_ms/window_end_ms/records`）。

## HTTP API 端点

- `GET /healthz`：健康检查与当前账本版本摘要
- `GET /routes`：列出可用 HTTP 路由
- `GET /api/v1/argon/state`：查询激活精馏规则版本、氮塞预警权重与冻结批次列表
- `POST /api/v1/argon/batches`：接入塔板压差与纯度批次并执行对账提交
- `POST /api/v1/argon/policies/rollback`：回滚至目标检查点版本或撤回异常批次并冻结滞留批次
- `POST /api/v1/argon/policies/publish`：发布新精馏规则版本（新校准口径）
- `POST /api/v1/argon/recovery/plan`：漂移事故恢复的健康/可比性计划（dry-run，不写账）
- `POST /api/v1/argon/recovery/execute`：隔离错批、写入恢复账本、提交恢复模型并生成新预警（幂等）
- `GET /api/v1/argon/recovery/ledger?incident_id=`：恢复事故、段判定、凭证与审计
- `GET /api/v1/argon/warnings?incident_id=&segment_id=&level=&limit=`：查询恢复后的新预警
- `GET /api/v1/argon/audit`：获取批前/批后一致性对账与审计日志
