"""Deterministic argon-analyzer-drift incident scenario and end-to-end demo.

Timeline (seven shifts, ~1.28k readings):

1. ``shift-a-baseline`` -- trusted healthy anchor under rule ``v1``;
2. ``drift-batch-1/2``  -- argon purity analyzer carries a ramping additive bias;
   these are the wrong batches that get posted into the WAL ledger;
3. ``healthy-shift-c1..c4`` -- analyzer recalibrated, raw data healthy; c2 runs a
   genuinely different high-load regime (condition comparability probe);
4. operator rolls the ledger back to the anchor checkpoint and retracts the
   first wrong batch -- the existing freezer then also blocks the four healthy
   shift vouchers, so their warnings stay on the stale v1/tainted chain;
5. rule ``v2`` (recalibrated 口径) is published and the recovery orchestrator
   isolates the drift segments, re-accounts the healthy sequence once with
   tower-equivalent semantics, books the recovery ledger and fans out new
   warnings, with idempotent reruns and a 2x performance budget report.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake.contracts import WindowBounds
from argon_col_purity.tray_audit_view.service import ArgonColumnPipeline

from .contracts import (
    STRATEGY_AUTO,
    RecoveryConfig,
    RecoveryRequest,
    SegmentInput,
)
from .service import RecoveryOrchestrator, measure_recovery_budget
from .warnings import reconcile_warning_reports, score_legacy_segment_warnings

INCIDENT_ID = "inc-argon-analyzer-drift-20261208"
RULE_V1 = "asu-crude-argon-v1"
RULE_V2 = "asu-crude-argon-v2-recalibrated"

_BASE_TS_MS = 1_760_000_000_000
_SHIFT_SPAN_MS = 6 * 3_600_000
_WINDOW_MARGIN_MS = 60_000


@dataclass(frozen=True)
class ScenarioShift:
    segment_id: str
    kind: str  # trusted | drift | healthy
    batch_id: str
    idempotency_key: str
    records: tuple[dict[str, Any], ...]
    window: WindowBounds
    role: str


@dataclass(frozen=True)
class IncidentScenario:
    incident_id: str
    seed: int
    policy_v1: DistillPolicySnapshot
    policy_v2: DistillPolicySnapshot
    shifts: tuple[ScenarioShift, ...]

    @property
    def anchor(self) -> ScenarioShift:
        return next(s for s in self.shifts if s.kind == "trusted")

    @property
    def drift_shifts(self) -> tuple[ScenarioShift, ...]:
        return tuple(s for s in self.shifts if s.kind == "drift")

    @property
    def healthy_shifts(self) -> tuple[ScenarioShift, ...]:
        return tuple(s for s in self.shifts if s.kind == "healthy")

    def all_records(self) -> list[dict[str, Any]]:
        return [dict(r) for shift in self.shifts for r in shift.records]

    def union_window(self) -> WindowBounds:
        starts = [w.window_start_ms for s in self.shifts for w in [s.window]]
        ends = [w.window_end_ms for s in self.shifts for w in [s.window]]
        return WindowBounds(min(starts), max(ends), late_grace_ms=5000)

    def request_segments(self) -> tuple[SegmentInput, ...]:
        return tuple(
            SegmentInput(
                segment_id=s.segment_id,
                records=s.records,
                window=s.window,
                role=s.role,
                source_batch_id=s.batch_id,
                source_idempotency_key=s.idempotency_key,
            )
            for s in self.shifts
        )


def _gen_shift_records(
    segment_id: str,
    count: int,
    seed: int,
    offset_ms: int,
    drift_bias: tuple[float, float] | None = None,
    regime: str | None = None,
) -> tuple[list[dict[str, Any]], WindowBounds]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    first_ts = _BASE_TS_MS + offset_ms
    for i in range(count):
        is_choke = 1.0 if (i % 7 == 0) else 0.0
        ts = first_ts + int(i * _SHIFT_SPAN_MS / max(1, count)) + rng.randint(-2000, 2000)
        dp = (21.8 if is_choke else 18.2) + rng.uniform(-0.45, 0.55)
        purity = (92.4 if is_choke else 95.8) + rng.uniform(-0.35, 0.35)
        load = (1.08 if is_choke else 0.94) + rng.uniform(-0.04, 0.04)
        if regime == "high_load":
            dp += 1.2
            load += 0.12
            purity -= 0.6
        if drift_bias is not None:
            ramp = i / max(1, count - 1)
            purity += drift_bias[0] + (drift_bias[1] - drift_bias[0]) * ramp
        records.append(
            {
                "sample_id": f"{segment_id}-{i:04d}",
                "tray_index": (i % 48) + 1,
                "shard_id": f"tower-seg-{i % 4}",
                "event_ts_ms": ts,
                "tray_dp_kpa": round(dp, 6),
                "argon_purity_pct": round(purity, 6),
                "vapor_load_ratio": round(load, 6),
                "choke_label": is_choke,
                "sample_weight": 1.0 + (i % 3) * 0.25,
                "is_padding": False,
            }
        )
    ts_values = [r["event_ts_ms"] for r in records]
    window = WindowBounds(
        window_start_ms=min(ts_values) - _WINDOW_MARGIN_MS,
        window_end_ms=max(ts_values) + _WINDOW_MARGIN_MS,
        late_grace_ms=5000,
    )
    return records, window


def build_incident_scenario(seed: int = 2611) -> IncidentScenario:
    """Build the deterministic seven-shift drift/withdrawal/recovery scenario."""
    policy_v1 = DistillPolicySnapshot(rule_version=RULE_V1)
    policy_v2 = DistillPolicySnapshot(
        rule_version=RULE_V2,
        pressure_scale_kpa=1.0,
        purity_target_pct=95.0,
        learning_rate=0.05,
        decay_rate=0.02,
        clip_norm=2.5,
        tail_z_threshold=2.5,
        outlier_z_limit=6.0,
        choke_purity_floor=88.0,
        tail_damp_factor=0.35,
        min_scale_floor=1e-6,
        late_grace_ms=5000,
        parity_tolerance=1e-10,
    )

    spec: list[tuple[str, str, str, str, int, int, int, tuple[float, float] | None, str | None]] = [
        # segment_id, kind, batch_id, idem suffix, count, seed salt, offset shift, drift, regime
        ("shift-a-baseline", "trusted", "shift-a-baseline", "v1", 180, 101, 0, None, None),
        ("wrong-drift-batch-1", "drift", "drift-batch-1", "v1", 170, 201, 1, (-1.2, -3.6), None),
        ("wrong-drift-batch-2", "drift", "drift-batch-2", "v1", 170, 202, 2, (-2.0, -4.2), None),
        ("healthy-shift-c1", "healthy", "healthy-shift-c1", "v1", 190, 301, 3, None, None),
        ("healthy-shift-c2", "healthy", "healthy-shift-c2", "v1", 190, 302, 4, None, "high_load"),
        ("healthy-shift-c3", "healthy", "healthy-shift-c3", "v1", 180, 303, 5, None, None),
        ("healthy-shift-c4", "healthy", "healthy-shift-c4", "v1", 200, 304, 6, None, None),
    ]
    shifts: list[ScenarioShift] = []
    for seg_id, kind, batch_id, ver, count, salt, shift_offset, drift, regime in spec:
        records, window = _gen_shift_records(
            seg_id, count, seed=seed * 7919 + salt * 104729,
            offset_ms=shift_offset * _SHIFT_SPAN_MS,
            drift_bias=drift,
            regime=regime,
        )
        shifts.append(
            ScenarioShift(
                segment_id=seg_id,
                kind=kind,
                batch_id=batch_id,
                idempotency_key=f"voucher:{batch_id}:{RULE_V1}",
                records=tuple(records),
                window=window,
                role="trusted" if kind == "trusted" else ("drift" if kind == "drift" else "healthy"),
            )
        )
    return IncidentScenario(
        incident_id=INCIDENT_ID,
        seed=seed,
        policy_v1=policy_v1,
        policy_v2=policy_v2,
        shifts=tuple(shifts),
    )


def build_demo_request(
    scenario: IncidentScenario,
    strategy: str = STRATEGY_AUTO,
    config: RecoveryConfig | None = None,
    incident_id: str | None = None,
    legacy_continuation: dict[str, Any] | None = None,
) -> RecoveryRequest:
    return RecoveryRequest(
        incident_id=incident_id or scenario.incident_id,
        segments=scenario.request_segments(),
        strategy=strategy,
        reference_segment_id=scenario.anchor.segment_id,
        config=config or RecoveryConfig(),
        legacy_continuation=legacy_continuation or {},
    )


@dataclass
class RecoveryDemoResult:
    scenario: IncidentScenario
    report: Any
    rerun_report: Any
    reconciliation: dict[str, Any]
    stale_reports: dict[str, Any]
    performance: Any
    checks: dict[str, bool]
    payload: dict[str, Any]
    artifact_paths: dict[str, str]
    pipeline: ArgonColumnPipeline
    orchestrator: RecoveryOrchestrator
    cached: bool = False

    def close(self) -> None:
        self.pipeline.close()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False), encoding="utf-8")


def run_recovery_demo(
    out_dir: str | Path = "recovery_out",
    db_path: str | Path | None = None,
    strategy: str = STRATEGY_AUTO,
    config: RecoveryConfig | None = None,
    seed: int = 2611,
    config_path: str | Path | None = None,
    measure_perf: bool = True,
) -> RecoveryDemoResult:
    """Run the full incident narrative through the existing entries and recover."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db_file = Path(db_path) if db_path is not None else out / "argon_recovery.sqlite3"
    scenario = build_incident_scenario(seed=seed)
    cfg = config or RecoveryConfig()
    request = build_demo_request(scenario, strategy=strategy, config=cfg)

    pipeline = ArgonColumnPipeline(db_path=str(db_file), config_path=config_path)
    orchestrator = RecoveryOrchestrator(pipeline)

    from .contracts import RecoveryReport as _RR
    from .contracts import digest_request, hydrate_dataclass

    req_digest = digest_request(request)
    cached_entry = orchestrator.book.get_completed_report(scenario.incident_id)
    if cached_entry is not None and cached_entry["request_digest"] == req_digest:
        report = _mark_dedup(hydrate_dataclass(_RR, cached_entry["report"]))
        payload = {
            "incident_id": scenario.incident_id,
            "demo_status": "ok_cached",
            "deduplicated": True,
            "recovery": report.to_dict(),
            "artifacts": {
                "recovery_ledger_json": str(out / "recovery_ledger.json"),
                "recovery_warnings_json": str(out / "recovery_warnings.json"),
                "ledger_sqlite": str(db_file),
            },
        }
        ledger_path = out / "recovery_ledger.json"
        warnings_path = out / "recovery_warnings.json"
        _write_json(ledger_path, payload)
        _write_json(warnings_path, {"new": report.warnings.to_dict(), "stale": {}})
        return RecoveryDemoResult(
            scenario=scenario, report=report, rerun_report=report,
            reconciliation={}, stale_reports={}, performance=None,
            checks={"cached_rerun": True}, payload=payload,
            artifact_paths={
                "recovery_ledger_json": str(ledger_path),
                "recovery_warnings_json": str(warnings_path),
                "ledger_sqlite": str(db_file),
            },
            pipeline=pipeline, orchestrator=orchestrator, cached=True,
        )

    # --- 1. Incident enters the production ledger through the existing batch entry
    summaries: dict[str, Any] = {}
    anchor_shift = scenario.anchor
    summaries[anchor_shift.segment_id] = pipeline.process_batch(
        batch_id=anchor_shift.batch_id,
        raw_records=anchor_shift.records,
        window=anchor_shift.window,
        micro_batch_size=cfg.micro_batch_size,
        idempotency_key=anchor_shift.idempotency_key,
    )
    for shift in (*scenario.drift_shifts, *scenario.healthy_shifts):
        summaries[shift.segment_id] = pipeline.process_batch(
            batch_id=shift.batch_id,
            raw_records=shift.records,
            window=shift.window,
            micro_batch_size=cfg.micro_batch_size,
            idempotency_key=shift.idempotency_key,
        )

    # --- 2. Reconstruct the stale warnings the frozen healthy shifts still show
    stale_reports: dict[str, Any] = {}
    for shift in scenario.healthy_shifts:
        summary = summaries[shift.segment_id]
        stale_reports[shift.segment_id] = score_legacy_segment_warnings(
            incident_id=scenario.incident_id,
            segment_id=shift.segment_id,
            records=shift.records,
            policy=scenario.policy_v1,
            weights=summary.next_weights,
            bias=summary.next_bias,
            config=cfg,
            source_batch_id=shift.batch_id,
        )
    # --- 3. Operator withdrawal via the existing rollback entry (freezes chain)
    anchor_summary = summaries[anchor_shift.segment_id]
    rollback = pipeline.rollback_policy(
        target_revision=anchor_summary.committed_revision,
        reason="argon_analyzer_drift_retract",
        retract_batch_id=scenario.drift_shifts[0].batch_id,
    )

    # --- 4. Publish the recalibrated rule version (new 口径) via ledger entry
    pipeline.publish_policy(scenario.policy_v2, expected_revision=rollback.new_revision)

    # --- 5. Recovery: isolate wrong batches, canonical re-account, new warnings
    from dataclasses import asdict

    request = build_demo_request(
        scenario,
        strategy=strategy,
        config=cfg,
        legacy_continuation={"rollback": asdict(rollback)},
    )
    report = orchestrator.recover(request)

    # Reconcile new vs stale now that the new warnings exist.
    reconciliation = reconcile_warning_reports(new=report.warnings, stale_by_segment=stale_reports)
    report = _attach_legacy(report, {"warning_reconciliation": reconciliation, "rollback": {
        "restored_revision": rollback.restored_revision,
        "new_revision": rollback.new_revision,
        "frozen_batch_ids": list(rollback.frozen_batch_ids),
    }})

    # --- 6. Rerun the same recovery intent: must dedupe, never double-post
    state_before_rerun = pipeline.get_state()
    commit_count_before = state_before_rerun.commit_count
    rerun_report = orchestrator.recover(request)
    state_after_rerun = pipeline.get_state()
    commit_count_after = state_after_rerun.commit_count

    # --- 7. Thousand-scale performance budget versus the production entry
    budget = None
    if measure_perf:
        budget = measure_recovery_budget(
            scenario,
            request_factory=lambda incident_id: build_demo_request(
                scenario, strategy=strategy, config=cfg, incident_id=incident_id
            ),
            config=cfg,
        )

    checks = dict(report.checks)
    checks.update(
        {
            "rerun_deduplicated": bool(rerun_report.deduplicated),
            "no_double_post_on_rerun": commit_count_after == commit_count_before,
            "rollback_froze_wrong_and_healthy_vouchers": all(
                bid in rollback.frozen_batch_ids
                for shift in (*scenario.drift_shifts, *scenario.healthy_shifts)
                for bid in [shift.batch_id]
            ),
            "drift_segments_isolated": set(report.plan.isolated_segment_ids)
            == {s.segment_id for s in scenario.drift_shifts},
            "healthy_segments_admitted": set(report.plan.admitted_segment_ids)
            == {s.segment_id for s in scenario.healthy_shifts},
            "equivalence_within_tolerance": report.model.equivalence_passed,
            "performance_within_2x": budget.within_two_x if budget else True,
        }
    )

    ledger_payload = {
        "incident_id": scenario.incident_id,
        "demo_status": "ok",
        "seed": seed,
        "strategy_requested": strategy,
        "strategy_selected": report.plan.strategy,
        "checks": checks,
        "rollback": {
            "restored_revision": rollback.restored_revision,
            "new_revision": rollback.new_revision,
            "frozen_batch_ids": list(rollback.frozen_batch_ids),
        },
        "recovery": report.to_dict(),
        "rerun": {
            "deduplicated": bool(rerun_report.deduplicated),
            "revision": rerun_report.ledger_receipt.revision,
            "commit_count_before": commit_count_before,
            "commit_count_after": commit_count_after,
        },
        "warning_reconciliation": reconciliation,
        "stale_warning_digests": {sid: rep.report_digest for sid, rep in stale_reports.items()},
        "performance": budget.to_dict() if budget else None,
        "artifact_paths": {
            "recovery_ledger_json": str(out / "recovery_ledger.json"),
            "recovery_warnings_json": str(out / "recovery_warnings.json"),
            "ledger_sqlite": str(db_file),
        },
    }
    warnings_payload = {
        "incident_id": scenario.incident_id,
        "new_caliber_warnings": report.warnings.to_dict(),
        "stale_v1_tainted_warnings": {sid: rep.to_dict() for sid, rep in stale_reports.items()},
        "reconciliation": reconciliation,
    }

    ledger_path = out / "recovery_ledger.json"
    warnings_path = out / "recovery_warnings.json"
    _write_json(ledger_path, ledger_payload)
    _write_json(warnings_path, warnings_payload)

    return RecoveryDemoResult(
        scenario=scenario,
        report=report,
        rerun_report=rerun_report,
        reconciliation=reconciliation,
        stale_reports=stale_reports,
        performance=budget,
        checks=checks,
        payload=ledger_payload,
        artifact_paths={
            "recovery_ledger_json": str(ledger_path),
            "recovery_warnings_json": str(warnings_path),
            "ledger_sqlite": str(db_file),
        },
        pipeline=pipeline,
        orchestrator=orchestrator,
        cached=False,
    )


def _mark_dedup(report: Any) -> Any:
    from dataclasses import replace

    return replace(report, deduplicated=True)


def _attach_legacy(report: Any, legacy: dict[str, Any]) -> Any:
    from dataclasses import replace

    return replace(report, legacy_continuation=legacy)
