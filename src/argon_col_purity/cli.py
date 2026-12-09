from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .argon_replay_bench import (
    generate_synthetic_argon_records,
    run_fault_replay_suite,
    run_linear_benchmark,
    verify_five_way_parity,
)
from .cryo_tray_intake import WindowBounds
from .http_api import create_http_server
from .tray_audit_view import ArgonColumnPipeline


def _default_config_path() -> Path | None:
    env_cfg = os.environ.get("ARGON_CONFIG_PATH")
    if env_cfg and Path(env_cfg).is_file():
        return Path(env_cfg)
    repo_cfg = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return repo_cfg if repo_cfg.is_file() else None


def _default_db_path() -> str:
    return os.environ.get("ARGON_DB_PATH", ":memory:")


def run_demo_command(db_path: str = ":memory:") -> dict[str, object]:
    """Run an end-to-end cryogenic argon column batch demo and parity check."""
    cfg = _default_config_path()
    pipeline = ArgonColumnPipeline(db_path=db_path, config_path=cfg)
    try:
        window = WindowBounds(window_start_ms=1_000_000, window_end_ms=1_100_000, late_grace_ms=5000)
        records = generate_synthetic_argon_records(24, window=window, seed=101)
        # Inject an offline analyzer sentinel and a downweighted high-load precursor
        records.append(
            {
                "sample_id": "sentinel-offline",
                "tray_index": 29,
                "shard_id": "tower-seg-0",
                "event_ts_ms": 1_050_000,
                "tray_dp_kpa": -999.0,
                "argon_purity_pct": -1.0,
                "vapor_load_ratio": 1.0,
                "choke_label": 0.0,
            }
        )
        state_before = pipeline.get_state()
        parity = verify_five_way_parity(
            records,
            window=window,
            policy=state_before.active_policy,
            initial_weights=state_before.weights,
            initial_bias=state_before.bias,
            micro_batch_size=5,
        )
        summary = pipeline.process_batch(
            batch_id="demo-argon-batch-01",
            raw_records=records,
            window=window,
            micro_batch_size=5,
            pad_to_batch_size=True,
        )
        audit = pipeline.get_audit_view(limit=10)
        return {
            "demo_status": "ok",
            "summary": summary.to_dict(),
            "five_way_parity": parity.to_dict(),
            "audit_revision": audit.revision,
            "audit_entries": len(audit.recent_audits),
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="argon_col_purity",
        description="Cryogenic ASU crude argon column tray ΔP and purity micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end cryogenic argon batch pipeline and 5-way parity check")

    bench_p = sub.add_parser("bench", help="Run O(N) linear benchmark with tracemalloc")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of telemetry records")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Run adversarial numerical & WAL fault replay")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_p.add_argument("--db-path", default=_default_db_path(), help="SQLite WAL database path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        result = run_demo_command()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["five_way_parity"]["passed"] else 1

    if args.command == "bench":
        report = run_linear_benchmark(items=args.items, batch_size=args.batch_size)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.is_linear_ok else 1

    if args.command in ("fault-replay", "fuzz"):
        report = run_fault_replay_suite()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "serve":
        server, _, pipeline = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
            config_path=_default_config_path(),
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
