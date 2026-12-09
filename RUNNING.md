# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；事故恢复与新预警演练使用 `PYTHONPATH=src python3 -m argon_col_purity.cli recover --demo`（产物写入 `recovery_out/`，可用 `--scenario` 接入外部 JSON、`--strategy` 强制拓扑、`--no-perf` 跳过性能预算）。启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。
