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
- `src/argon_col_purity/argon_replay_bench/`：五态重排等价验证器与 `tracemalloc` 线性性能基准
- `src/argon_col_purity/cli.py` 与 `src/argon_col_purity/http_api.py`：CLI 子命令与标准库 HTTP 服务

## 常用命令

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m argon_col_purity.cli demo
PYTHONPATH=src python3 -m argon_col_purity.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m argon_col_purity.cli fault-replay
PYTHONPATH=src python3 -m argon_col_purity.cli serve --host 0.0.0.0 --port 8000
```

## HTTP API 端点

- `GET /healthz`：健康检查与当前账本版本摘要
- `GET /routes`：列出可用 HTTP 路由
- `GET /api/v1/argon/state`：查询激活精馏规则版本、氮塞预警权重与冻结批次列表
- `POST /api/v1/argon/batches`：接入塔板压差与纯度批次并执行对账提交
- `POST /api/v1/argon/policies/rollback`：回滚至目标检查点版本或撤回异常批次并冻结滞留批次
- `GET /api/v1/argon/audit`：获取批前/批后一致性对账与审计日志
