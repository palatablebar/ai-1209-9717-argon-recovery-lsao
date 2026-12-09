"""Recovery orchestrator: plan, isolate, canonical-account, book, warn.

The orchestrator is the single application entry point for incident recovery
and is reusable from the CLI, the HTTP dispatcher and tests::

    orch = RecoveryOrchestrator(pipeline)
    plan = orch.plan(request)          # dry-run health/comparability verdict
    report = orch.recover(request)     # idempotent recovery + new warnings

Rerunning the same ``incident_id`` (same canonical request digest) returns the
stored report with ``deduplicated=True`` and never advances the WAL ledger or
inserts warning rows twice.  Old voucher keys are only read back through the
idempotency registry; they are never re-committed.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import replace
from typing import Any, Sequence

from argon_col_purity.asu_ckpt_wal.contracts import (
    CommitBatchRequest,
    DistillPolicySnapshot,
    LedgerStateView,
)
from argon_col_purity.tray_audit_view.service import ArgonColumnPipeline

from .accounting import run_recovery_accounting
from .book import RecoveryBook
from .contracts import (
    RecoveryConfig,
    RecoveryIdempotencyMismatchError,
    RecoveryLedgerReceipt,
    RecoveryNoHealthySegmentError,
    RecoveryReport,
    RecoveryRequest,
    RecoveredModel,
    SegmentAssessment,
    VoucherReplayEvidence,
    digest_request,
    hydrate_dataclass,
)
from .health import build_recovery_plan, classify_segment, fit_condition_model, fingerprint
from .accounting import prepare_segment
from .warnings import build_warning_report


class RecoveryOrchestrator:
    """Coordinates the recovery book, the WAL ledger and the tower accounting."""

    def __init__(self, pipeline: ArgonColumnPipeline) -> None:
        self.pipeline = pipeline
        self.ledger = pipeline.ledger
        self.book = RecoveryBook(self.ledger)

    # -- planning (no mutations) ----------------------------------------------

    def _resolve_policy(self, request: RecoveryRequest, state: LedgerStateView, *, publish: bool) -> DistillPolicySnapshot:
        if request.policy is not None and request.policy.rule_version != state.active_policy.rule_version:
            if publish:
                self.pipeline.publish_policy(request.policy, expected_revision=state.revision)
                state = self.ledger.get_state()
            else:
                return request.policy
        return state.active_policy

    def _assess(
        self, request: RecoveryRequest, policy: DistillPolicySnapshot, config: RecoveryConfig
    ) -> tuple[Any, list[Any], dict[str, Any], tuple[float, float, float], dict[str, float]]:
        state = self.ledger.get_state()
        frozen = set(state.frozen_batches)

        prepared = [prepare_segment(seg, default_grace_ms=int(policy.late_grace_ms)) for seg in request.segments]
        by_id = {p.segment.segment_id: p for p in prepared}

        reference_id = request.reference_segment_id
        if reference_id not in by_id:
            trusted = next((s.segment_id for s in request.segments if (s.role or "auto").lower() == "trusted"), None)
            reference_id = trusted or request.segments[0].segment_id
        ref_prep = by_id[reference_id]
        ref_coef = fit_condition_model(
            [s for s in ref_prep.samples if not s.is_padding],
            min_samples=config.min_reference_samples,
        )
        ref_fp = fingerprint(ref_prep.samples, policy)

        assessments: list[SegmentAssessment] = []
        for ordinal, prep in enumerate(prepared):
            assessments.append(
                classify_segment(
                    seg=prep.segment,
                    ordinal=ordinal,
                    samples=prep.samples,
                    rejected_late=prep.rejected_late,
                    window=prep.window,
                    policy=policy,
                    config=config,
                    ref_coef=ref_coef,
                    ref_fp=ref_fp,
                    frozen_batch_ids=frozen,
                )
            )
        request_digest = digest_request(request)
        plan = build_recovery_plan(request, assessments, config, request_digest)
        return plan, prepared, by_id, ref_coef, ref_fp

    def plan(self, request: RecoveryRequest) -> Any:
        """Compute the health/comparability plan without writing anything."""
        config = request.config or RecoveryConfig()
        state = self.ledger.get_state()
        policy = self._resolve_policy(request, state, publish=False)
        plan, _, _, _, _ = self._assess(request, policy, config)
        return plan

    # -- execution -------------------------------------------------------------

    def recover(self, request: RecoveryRequest) -> RecoveryReport:
        config = request.config or RecoveryConfig()
        request_digest = digest_request(request)

        cached = self.book.get_completed_report(request.incident_id)
        if cached is not None:
            if cached["request_digest"] != request_digest:
                raise RecoveryIdempotencyMismatchError(
                    f"Recovery incident {request.incident_id!r} already completed with a different request digest"
                )
            report = hydrate_dataclass(RecoveryReport, cached["report"])
            return replace(report, deduplicated=True)

        state = self.ledger.get_state()
        policy = self._resolve_policy(request, state, publish=True)
        state = self.ledger.get_state()

        plan, prepared, _, _, _ = self._assess(request, policy, config)
        if not plan.admitted_segment_ids:
            raise RecoveryNoHealthySegmentError(
                f"Incident {request.incident_id}: every segment is isolated; no healthy sequence to recover"
            )

        base_weights = tuple(request.base_weights) if request.base_weights is not None else state.weights
        base_bias = float(request.base_bias) if request.base_bias is not None else float(state.bias)
        base_step = int(request.base_step_count) if request.base_step_count is not None else int(state.step_count)
        base_revision = int(state.revision)

        outcome = run_recovery_accounting(
            plan=plan,
            prepared=prepared,
            policy=policy,
            base_weights=base_weights,
            base_bias=base_bias,
            base_step_count=base_step,
            base_revision=base_revision,
            config=config,
        )

        assessment_by_id = {a.segment_id: a for a in plan.assessments}
        segment_batch_ids = {sid: assessment_by_id[sid].source_batch_id for sid in plan.admitted_segment_ids}
        segment_record_counts = {sid: assessment_by_id[sid].record_count for sid in plan.admitted_segment_ids}
        warning_report = build_warning_report(
            incident_id=request.incident_id,
            basis_label="recovered_new_caliber",
            policy=policy,
            step=outcome.step,
            tagged_vectors=outcome.tagged_vectors,
            gate_status=outcome.gate_status,
            segment_order=list(plan.admitted_segment_ids),
            segment_batch_ids=segment_batch_ids,
            segment_record_counts=segment_record_counts,
            config=config,
        )

        voucher_evidence = self._collect_old_voucher_evidence(plan.assessments)
        self.book.add_voucher_replay_evidence(voucher_evidence)

        idem_key = f"recovery:{request.incident_id}:canonical"
        recovery_batch_id = f"recovery-ledger:{request.incident_id}"
        summary_obj = {
            "strategy": plan.strategy,
            "admitted_segments": list(plan.admitted_segment_ids),
            "isolated_segments": list(plan.isolated_segment_ids),
            "equivalence_delta": outcome.equivalence_delta,
            "tree_topology": outcome.topology,
            "tree_depth": outcome.tree_depth,
            "grad_l2_norm": outcome.step.grad_l2_norm,
            "clipped": bool(outcome.step.clipped),
            "warning_count": len(warning_report.warnings),
            "level_counts": warning_report.level_counts,
        }
        receipt = self.ledger.commit_checkpoint(
            CommitBatchRequest(
                batch_id=recovery_batch_id,
                idempotency_key=idem_key,
                expected_revision=base_revision,
                rule_version=policy.rule_version,
                payload_digest=request_digest,
                new_weights=outcome.step.next_weights,
                new_bias=outcome.step.next_bias,
                new_step_count=outcome.step.next_step_count,
                summary_json=json.dumps(summary_obj, sort_keys=True),
                status="RECOVERY_COMMITTED",
            )
        )

        model = RecoveredModel(
            rule_version=policy.rule_version,
            base_revision=base_revision,
            base_weights=base_weights,
            base_bias=base_bias,
            base_step_count=base_step,
            weights=tuple(outcome.step.next_weights),
            bias=float(outcome.step.next_bias),
            step_count=int(outcome.step.next_step_count),
            grad_l2_norm=float(outcome.step.grad_l2_norm),
            clipped=bool(outcome.step.clipped),
            equivalence_delta=outcome.equivalence_delta,
            cross_topology_delta=outcome.cross_topology_delta,
            equivalence_passed=(
                outcome.equivalence_delta <= config.parity_tolerance
                and outcome.cross_topology_delta <= config.parity_tolerance
            ),
            topology=outcome.topology,
            tree_depth=outcome.tree_depth,
            tree_digest=outcome.tree_digest,
            accounting_elapsed_ms=outcome.elapsed_ms,
        )
        ledger_receipt = RecoveryLedgerReceipt(
            committed=bool(receipt.committed),
            deduplicated=bool(receipt.deduplicated),
            revision=int(receipt.revision),
            recovery_batch_id=recovery_batch_id,
            idempotency_key=idem_key,
            rule_version=receipt.rule_version,
            weights=tuple(receipt.weights),
            bias=float(receipt.bias),
            step_count=int(receipt.step_count),
        )

        marked_wrong = [a for a in plan.assessments if a.role_hint == "drift"]
        checks = {
            "equivalence_within_tolerance": model.equivalence_passed,
            "marked_wrong_batches_isolated": all(a.decision == "ISOLATE_WRONG_BATCH" for a in marked_wrong) if marked_wrong else True,
            "no_isolated_segment_accounted": all(
                seg_id in set(plan.admitted_segment_ids)
                for seg_id, _ in outcome.tagged_vectors
            ),
            "recovery_ledger_posted": bool(receipt.committed or receipt.deduplicated),
            "warnings_delivered": len(warning_report.warnings) > 0,
            "old_vouchers_not_reposted": all(
                ev.action in ("CACHED_NO_REPOST", "NOT_FOUND_IN_LEDGER") for ev in voucher_evidence
            ),
        }

        report = RecoveryReport(
            incident_id=request.incident_id,
            deduplicated=bool(receipt.deduplicated),
            request_digest=request_digest,
            created_at_ms=int(time.time() * 1000),
            plan=plan,
            model=model,
            ledger_receipt=ledger_receipt,
            warnings=warning_report,
            old_voucher_replays=tuple(voucher_evidence),
            legacy_continuation=dict(request.legacy_continuation or {}),
            performance=None,
            checks=checks,
        )
        self.book.save_completed(
            report,
            assessments=list(plan.assessments),
            receipt_dict=ledger_receipt.to_dict(),
            idempotency_key=idem_key,
        )
        return report

    def _collect_old_voucher_evidence(
        self, assessments: Sequence[SegmentAssessment]
    ) -> list[VoucherReplayEvidence]:
        evidence: list[VoucherReplayEvidence] = []
        for assessment in assessments:
            key = assessment.source_idempotency_key
            if not key:
                continue
            receipt = self.ledger.get_commit_receipt_by_key(key)
            if receipt is None:
                evidence.append(
                    VoucherReplayEvidence(
                        segment_id=assessment.segment_id,
                        batch_id=assessment.source_batch_id,
                        idempotency_key=key,
                        original_revision=None,
                        original_status=None,
                        action="NOT_FOUND_IN_LEDGER",
                    )
                )
            else:
                evidence.append(
                    VoucherReplayEvidence(
                        segment_id=assessment.segment_id,
                        batch_id=assessment.source_batch_id or receipt.batch_id,
                        idempotency_key=key,
                        original_revision=receipt.revision,
                        original_status=receipt.status,
                        action="CACHED_NO_REPOST",
                    )
                )
        return evidence

    # -- read views ------------------------------------------------------------

    def ledger_view(self, incident_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        if incident_id:
            completed = self.book.get_completed_report(incident_id)
            return {
                "incident": next((i for i in self.book.list_incidents(limit=limit) if i["incident_id"] == incident_id), None),
                "segments": self.book.list_segment_verdicts(incident_id),
                "audit": self.book.list_audit(incident_id=incident_id, limit=limit),
                "warning_count": self.book.count_warnings(incident_id),
                "report": None if completed is None else completed["report"],
            }
        return {"incidents": self.book.list_incidents(limit=limit), "audit": self.book.list_audit(limit=limit)}

    def list_warnings(
        self, incident_id: str, segment_id: str | None = None, level: str | None = None, limit: int = 5000
    ) -> list[dict[str, Any]]:
        return self.book.list_warnings(incident_id, segment_id=segment_id, level=level, limit=limit)


# ---------------------------------------------------------------------------
# Performance budget: recovery at thousand-scale vs the current production
# process_batch entry.  Timing is measured without tracemalloc hooks; peak
# memory is measured in a separate traced pass, mirroring run_linear_benchmark.
# ---------------------------------------------------------------------------


def _timed_best_ms(fn: Any, repeats: int = 2) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return round(best, 3)


def _traced_peak_kb(fn: Any) -> float:
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def measure_recovery_budget(
    scenario: Any,
    request_factory: Any,
    config: RecoveryConfig | None = None,
) -> Any:
    """Compare one production ``process_batch`` pass with one recovery run.

    ``request_factory(incident_id: str) -> RecoveryRequest`` lets the demo and
    tests supply an isolated performance request.
    """
    from .contracts import PerformanceBudget

    cfg = config or RecoveryConfig()
    all_records = list(scenario.all_records())
    window = scenario.union_window()
    items = len(all_records)

    def run_baseline() -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            pipe.process_batch(
                "perf-production-baseline",
                all_records,
                window,
                micro_batch_size=cfg.micro_batch_size,
            )
        finally:
            pipe.close()

    def run_recovery() -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            request = request_factory(f"{scenario.incident_id}:perf-time")
            RecoveryOrchestrator(pipe).recover(request)
        finally:
            pipe.close()

    def run_recovery_mem() -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            request = request_factory(f"{scenario.incident_id}:perf-mem")
            RecoveryOrchestrator(pipe).recover(request)
        finally:
            pipe.close()

    baseline_ms = _timed_best_ms(run_baseline)
    recovery_ms = _timed_best_ms(run_recovery)
    baseline_peak_kb = _traced_peak_kb(run_baseline)
    recovery_peak_kb = _traced_peak_kb(run_recovery_mem)

    time_ratio = round(recovery_ms / max(baseline_ms, 1e-9), 3)
    memory_ratio = round(recovery_peak_kb / max(baseline_peak_kb, 1e-9), 3)
    return PerformanceBudget(
        items=items,
        baseline_elapsed_ms=baseline_ms,
        recovery_elapsed_ms=recovery_ms,
        time_ratio=time_ratio,
        baseline_peak_kb=baseline_peak_kb,
        recovery_peak_kb=recovery_peak_kb,
        memory_ratio=memory_ratio,
        within_two_x=(
            time_ratio <= cfg.performance_budget_ratio
            and memory_ratio <= cfg.performance_budget_ratio
        ),
    )
