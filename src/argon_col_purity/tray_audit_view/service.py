from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from argon_col_purity.argon_grad_step.service import GradientAccumulator
from argon_col_purity.asu_ckpt_wal.contracts import (
    CommitBatchRequest,
    DistillPolicySnapshot,
    FrozenBatchError,
    LedgerStateView,
    PolicyVersionError,
    RevisionConflictError,
    RollbackOutcome,
)
from argon_col_purity.asu_ckpt_wal.service import AsuCheckpointLedger, load_default_policy
from argon_col_purity.column_tree_red.service import balanced_tree_reduce, build_grad_leaves
from argon_col_purity.cryo_tray_intake.contracts import TrayTelemetrySample, WindowBounds
from argon_col_purity.cryo_tray_intake.service import ingest_and_chunk
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, normalize_micro_batch
from argon_col_purity.nitrogen_choke_gate.contracts import ArbitedBatchPlan
from argon_col_purity.nitrogen_choke_gate.service import arbitrate_commit, screen_choke_anomalies

from .contracts import AuditSnapshotView, ReconciliationSummary


class ArgonColumnPipeline:
    """End-to-end cryogenic argon column batch pipeline with WAL audit reconciliation."""

    def __init__(self, db_path: str | Path = ":memory:", config_path: str | Path | None = None) -> None:
        self.ledger = AsuCheckpointLedger(db_path)
        policy, init_weights, init_bias = load_default_policy(config_path)
        self.ledger.initialize_defaults(policy, init_weights, init_bias)
        self._last_accumulator: GradientAccumulator | None = None

    def get_state(self) -> LedgerStateView:
        return self.ledger.get_state()

    def publish_policy(self, policy: DistillPolicySnapshot, expected_revision: int) -> LedgerStateView:
        state = self.ledger.publish_policy(policy, expected_revision=expected_revision)
        self._last_accumulator = None
        return state

    def rollback_policy(self, target_revision: int, reason: str = "operator_rollback", retract_batch_id: str | None = None) -> RollbackOutcome:
        outcome = self.ledger.rollback_to_revision(target_revision=target_revision, reason=reason, retract_batch_id=retract_batch_id)
        self._last_accumulator = None
        return outcome

    def recover_incident(self, request: Any) -> Any:
        """Run the incident recovery ledger + corrected warnings (lazy facade).

        See :mod:`argon_col_purity.argon_recovery` for the request contract and
        the health/comparability-driven topology selection.  The orchestrator is
        cached on the pipeline so the recovery book shares the WAL connection.
        """
        from argon_col_purity.argon_recovery import RecoveryOrchestrator

        orchestrator = getattr(self, "_recovery_orchestrator", None)
        if orchestrator is None:
            orchestrator = RecoveryOrchestrator(self)
            self._recovery_orchestrator = orchestrator
        return orchestrator.recover(request)

    def recovery_plan(self, request: Any) -> Any:
        """Dry-run the recovery health/comparability plan without writing."""
        from argon_col_purity.argon_recovery import RecoveryOrchestrator

        orchestrator = getattr(self, "_recovery_orchestrator", None)
        if orchestrator is None:
            orchestrator = RecoveryOrchestrator(self)
            self._recovery_orchestrator = orchestrator
        return orchestrator.plan(request)

    def recovery_ledger_view(self, incident_id: str | None = None, limit: int = 50) -> dict[str, object]:
        from argon_col_purity.argon_recovery import RecoveryOrchestrator

        orchestrator = getattr(self, "_recovery_orchestrator", None)
        if orchestrator is None:
            orchestrator = RecoveryOrchestrator(self)
            self._recovery_orchestrator = orchestrator
        return orchestrator.ledger_view(incident_id=incident_id, limit=limit)

    def recovery_warnings_view(
        self, incident_id: str, segment_id: str | None = None, level: str | None = None, limit: int = 5000
    ) -> list[dict[str, object]]:
        from argon_col_purity.argon_recovery import RecoveryOrchestrator

        orchestrator = getattr(self, "_recovery_orchestrator", None)
        if orchestrator is None:
            orchestrator = RecoveryOrchestrator(self)
            self._recovery_orchestrator = orchestrator
        return orchestrator.list_warnings(incident_id, segment_id=segment_id, level=level, limit=limit)

    def get_audit_view(self, limit: int = 50) -> AuditSnapshotView:
        state = self.ledger.get_state()
        return AuditSnapshotView(
            revision=state.revision, rule_version=state.active_policy.rule_version,
            weights=state.weights, bias=state.bias, step_count=state.step_count,
            frozen_batches=state.frozen_batches, recent_audits=tuple(self.ledger.list_audit_entries(limit=limit)),
        )

    def _build_summary(
        self, batch_id: str, rule_version: str, base_rev: int, committed_rev: int, status: str, dedup: bool,
        total_rec: int, valid_rec: int, pad_rec: int, sent_rec: int, quar_rec: int, down_rec: int,
        late_rec: int, mb_cnt: int, tree_depth: int, parity_delta: float, grad_norm: float, clipped: bool,
        prev_w: tuple[float, ...], next_w: tuple[float, ...], prev_b: float, next_b: float, next_step: int,
        verdict_code: str, reasons: tuple[str, ...],
    ) -> ReconciliationSummary:
        return ReconciliationSummary(
            batch_id=batch_id, rule_version=rule_version, base_revision=base_rev, committed_revision=committed_rev,
            status=status, deduplicated=dedup, total_records=total_rec, valid_records=valid_rec,
            padded_records=pad_rec, sentinel_records=sent_rec, quarantined_records=quar_rec,
            downweighted_records=down_rec, rejected_late_records=late_rec, micro_batch_count=mb_cnt,
            tree_depth=tree_depth, parity_delta=parity_delta, grad_l2_norm=grad_norm, clipped=clipped,
            prev_weights=prev_w, next_weights=next_w, prev_bias=prev_b, next_bias=next_b,
            next_step_count=next_step, verdict_code=verdict_code, reasons=reasons,
        )

    def process_batch(
        self,
        batch_id: str,
        raw_records: Sequence[Mapping[str, Any] | TrayTelemetrySample],
        window: WindowBounds,
        expected_revision: int | None = None,
        rule_version: str | None = None,
        micro_batch_size: int = 8,
        pad_to_batch_size: bool = False,
        idempotency_key: str | None = None,
    ) -> ReconciliationSummary:
        """Ingest, mask, reduce, accumulate, arbitrate, and atomically commit a tray batch."""
        if self.ledger.is_batch_frozen(batch_id):
            raise FrozenBatchError(f"Batch {batch_id} is frozen and cannot be processed")

        state = self.ledger.get_state()
        policy = state.active_policy
        target_version = rule_version or policy.rule_version
        envelope = ingest_and_chunk(
            batch_id=batch_id, raw_records=raw_records, window=window,
            rule_version=target_version, micro_batch_size=micro_batch_size, pad_to_batch_size=pad_to_batch_size,
        )
        idem_key = idempotency_key or f"{batch_id}:{target_version}:{expected_revision if expected_revision is not None else state.revision}"
        if idempotency_key is not None:
            cached = self.ledger.lookup_idempotency(idem_key, envelope.payload_digest)
            if cached is not None:
                return self._build_summary(
                    batch_id, cached.rule_version, cached.revision - 1, cached.revision, cached.status, True,
                    len(raw_records), envelope.total_valid, envelope.total_padding, 0, 0, 0,
                    envelope.rejected_late, len(envelope.micro_batches), 0, 0.0, 0.0, False,
                    cached.weights, cached.weights, cached.bias, cached.bias, cached.step_count, "DEDUPLICATED", (),
                )

        if target_version != policy.rule_version:
            raise PolicyVersionError(f"Stale rule_version={target_version}; active ledger rule_version={policy.rule_version}")
        target_rev = state.revision if expected_revision is None else int(expected_revision)
        if target_rev != state.revision:
            raise RevisionConflictError(f"Stale expected_revision={target_rev}; active ledger revision={state.revision}")

        all_samples = [s for mb in envelope.micro_batches for s in mb.samples]
        shared_moments = compute_shifted_moments(all_samples, policy)
        accum = GradientAccumulator(rule_version=policy.rule_version, base_revision=state.revision)
        self._last_accumulator = accum

        screened_all, quar_ids, down_ids, ret_ids, reasons = [], [], [], [], []
        max_depth = 0
        for mb in envelope.micro_batches:
            norm_b = normalize_micro_batch(mb, policy=policy, base_revision=state.revision, shared_moments=shared_moments)
            arb_mb = screen_choke_anomalies(norm_b.vectors, policy)
            screened_all.extend(arb_mb.vectors)
            quar_ids.extend(arb_mb.quarantined_ids)
            down_ids.extend(arb_mb.downweighted_ids)
            ret_ids.extend(arb_mb.retained_ids)
            reasons.extend(arb_mb.reasons)
            leaves = build_grad_leaves(arb_mb.vectors, state.weights, state.bias, policy)
            red = balanced_tree_reduce(leaves, rule_version=policy.rule_version, base_revision=state.revision)
            max_depth = max(max_depth, red.tree_depth)
            accum.accumulate(red)

        step_res = accum.finalize_step(state.weights, state.bias, state.step_count, policy)
        uni_leaves = build_grad_leaves(screened_all, state.weights, state.bias, policy)
        uni_red = balanced_tree_reduce(uni_leaves, rule_version=policy.rule_version, base_revision=state.revision)
        ref_accum = GradientAccumulator(rule_version=policy.rule_version, base_revision=state.revision)
        ref_accum.accumulate(uni_red)
        ref_step = ref_accum.finalize_step(state.weights, state.bias, state.step_count, policy)
        parity_delta = max([abs(a - b) for a, b in zip(step_res.next_weights, ref_step.next_weights)] + [abs(step_res.next_bias - ref_step.next_bias)])

        merged_arb = ArbitedBatchPlan(tuple(screened_all), tuple(quar_ids), tuple(down_ids), tuple(ret_ids), tuple(reasons))
        verdict = arbitrate_commit(step_res, self.ledger.get_state(), parity_delta, merged_arb, batch_id, self.ledger.is_batch_frozen(batch_id))
        tree_depth = max(max_depth, uni_red.tree_depth)

        if not verdict.approved:
            self.ledger.append_audit_entry(
                state.revision, batch_id, policy.rule_version, "HELD",
                {"verdict_code": verdict.verdict_code, "parity_delta": parity_delta, "quarantined": list(verdict.quarantined_ids), "reasons": list(verdict.reasons)},
            )
            return self._build_summary(
                batch_id, policy.rule_version, state.revision, state.revision, "HELD", False,
                len(raw_records), shared_moments.active_count, envelope.total_padding, shared_moments.sentinel_count,
                len(verdict.quarantined_ids), len(verdict.downweighted_ids), envelope.rejected_late,
                len(envelope.micro_batches), tree_depth, parity_delta, step_res.grad_l2_norm, step_res.clipped,
                state.weights, state.weights, state.bias, state.bias, state.step_count, verdict.verdict_code, verdict.reasons,
            )

        summary_obj = {
            "verdict_code": verdict.verdict_code, "parity_delta": parity_delta,
            "valid_records": shared_moments.active_count, "padded_records": envelope.total_padding,
            "sentinel_records": shared_moments.sentinel_count, "quarantined_records": len(verdict.quarantined_ids),
            "downweighted_records": len(verdict.downweighted_ids), "rejected_late_records": envelope.rejected_late,
            "grad_l2_norm": step_res.grad_l2_norm,
        }
        receipt = self.ledger.commit_checkpoint(
            CommitBatchRequest(
                batch_id=batch_id, idempotency_key=idem_key, expected_revision=target_rev,
                rule_version=policy.rule_version, payload_digest=envelope.payload_digest,
                new_weights=step_res.next_weights, new_bias=step_res.next_bias,
                new_step_count=step_res.next_step_count, summary_json=json.dumps(summary_obj, sort_keys=True),
                status="COMMITTED_NOOP" if step_res.is_noop else "COMMITTED",
            )
        )
        return self._build_summary(
            batch_id, receipt.rule_version, state.revision, receipt.revision, receipt.status, receipt.deduplicated,
            len(raw_records), shared_moments.active_count, envelope.total_padding, shared_moments.sentinel_count,
            len(verdict.quarantined_ids), len(verdict.downweighted_ids), envelope.rejected_late,
            len(envelope.micro_batches), tree_depth, parity_delta, step_res.grad_l2_norm, step_res.clipped,
            state.weights, receipt.weights, state.bias, receipt.bias, receipt.step_count, verdict.verdict_code, verdict.reasons,
        )

    def close(self) -> None:
        self.ledger.close()
