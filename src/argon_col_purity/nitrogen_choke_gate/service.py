from __future__ import annotations

import math
from typing import Sequence

from argon_col_purity.argon_grad_step.contracts import WeightStepResult
from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot, LedgerStateView
from argon_col_purity.distill_mask_norm.contracts import NormalizedTrayVector

from .contracts import ArbitedBatchPlan, GateVerdict


def screen_choke_anomalies(
    vectors: Sequence[NormalizedTrayVector],
    policy: DistillPolicySnapshot,
) -> ArbitedBatchPlan:
    """Quarantine extreme DP/purity spikes while downweighting high-load tail precursors."""
    screened: list[NormalizedTrayVector] = []
    quarantined: list[str] = []
    downweighted: list[str] = []
    retained: list[str] = []
    reasons: list[str] = []

    for vec in vectors:
        if not vec.is_active or vec.mask_weight <= 0.0:
            screened.append(vec)
            continue

        max_abs_z = max(abs(val) for val in vec.features)
        if not math.isfinite(max_abs_z) or max_abs_z > policy.outlier_z_limit:
            quarantined.append(vec.sample_id)
            reasons.append(f"{vec.sample_id}:quarantined(z={max_abs_z:.3f}>{policy.outlier_z_limit})")
            screened.append(
                NormalizedTrayVector(
                    sample_id=vec.sample_id,
                    tray_index=vec.tray_index,
                    shard_id=vec.shard_id,
                    event_ts_ms=vec.event_ts_ms,
                    canonical_key=vec.canonical_key,
                    features=(0.0, 0.0, 0.0),
                    target=0.0,
                    mask_weight=0.0,
                    is_active=False,
                    isolation_reason="CHOKE_OUTLIER_QUARANTINED",
                    raw_purity_pct=vec.raw_purity_pct,
                    raw_dp_kpa=vec.raw_dp_kpa,
                )
            )
            continue

        is_high_load_tail = (
            max_abs_z > policy.tail_z_threshold
            or vec.raw_purity_pct < policy.choke_purity_floor
        )
        if is_high_load_tail:
            damped_w = vec.mask_weight * policy.tail_damp_factor
            downweighted.append(vec.sample_id)
            reasons.append(
                f"{vec.sample_id}:tail_downweighted(z={max_abs_z:.3f},purity={vec.raw_purity_pct:.2f})"
            )
            screened.append(
                NormalizedTrayVector(
                    sample_id=vec.sample_id,
                    tray_index=vec.tray_index,
                    shard_id=vec.shard_id,
                    event_ts_ms=vec.event_ts_ms,
                    canonical_key=vec.canonical_key,
                    features=vec.features,
                    target=vec.target,
                    mask_weight=damped_w,
                    is_active=True,
                    isolation_reason=None,
                    raw_purity_pct=vec.raw_purity_pct,
                    raw_dp_kpa=vec.raw_dp_kpa,
                )
            )
            continue

        retained.append(vec.sample_id)
        screened.append(vec)

    return ArbitedBatchPlan(
        vectors=tuple(screened),
        quarantined_ids=tuple(quarantined),
        downweighted_ids=tuple(downweighted),
        retained_ids=tuple(retained),
        reasons=tuple(reasons),
    )


def arbitrate_commit(
    step_result: WeightStepResult,
    active_state: LedgerStateView,
    parity_delta: float,
    arbited: ArbitedBatchPlan,
    batch_id: str,
    is_frozen: bool = False,
) -> GateVerdict:
    """Arbitrate whether a gradient step may commit under active policy, revision, and parity bounds."""
    reasons = list(arbited.reasons)
    policy = active_state.active_policy

    if is_frozen:
        reasons.append(f"Batch {batch_id} was frozen by rollback or retraction")
        return GateVerdict(
            approved=False,
            verdict_code="BATCH_FROZEN_STALE",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    if step_result.rule_version != policy.rule_version:
        reasons.append(
            f"Stale rule_version {step_result.rule_version}; active ledger is {policy.rule_version}"
        )
        return GateVerdict(
            approved=False,
            verdict_code="STALE_RULE_VERSION",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    if step_result.base_revision != active_state.revision:
        reasons.append(
            f"Stale base_revision {step_result.base_revision}; active ledger revision is {active_state.revision}"
        )
        return GateVerdict(
            approved=False,
            verdict_code="STALE_BASE_REVISION",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    if not math.isfinite(parity_delta) or parity_delta > policy.parity_tolerance:
        reasons.append(
            f"Parity delta {parity_delta:.3e} exceeds tolerance {policy.parity_tolerance:.3e}"
        )
        return GateVerdict(
            approved=False,
            verdict_code="PARITY_TOLERANCE_EXCEEDED",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    if step_result.is_noop and arbited.quarantined_ids and not arbited.retained_ids and not arbited.downweighted_ids:
        reasons.append("All active tray samples were quarantined")
        return GateVerdict(
            approved=False,
            verdict_code="ALL_SAMPLES_QUARANTINED",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    if any(not math.isfinite(w) for w in step_result.next_weights) or not math.isfinite(step_result.next_bias):
        reasons.append("Non-finite weights produced during gradient step")
        return GateVerdict(
            approved=False,
            verdict_code="NON_FINITE_WEIGHTS",
            rule_version=step_result.rule_version,
            base_revision=step_result.base_revision,
            quarantined_ids=arbited.quarantined_ids,
            downweighted_ids=arbited.downweighted_ids,
            retained_ids=arbited.retained_ids,
            max_parity_delta=parity_delta,
            reasons=tuple(reasons),
        )

    return GateVerdict(
        approved=True,
        verdict_code="APPROVED_NOOP" if step_result.is_noop else "APPROVED",
        rule_version=step_result.rule_version,
        base_revision=step_result.base_revision,
        quarantined_ids=arbited.quarantined_ids,
        downweighted_ids=arbited.downweighted_ids,
        retained_ids=arbited.retained_ids,
        max_parity_delta=parity_delta,
        reasons=tuple(reasons),
    )
