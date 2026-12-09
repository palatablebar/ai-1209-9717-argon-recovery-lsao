"""Corrected nitrogen-choke warning fan-out and old/new caliber reconciliation.

Warnings are scored from the *recovered* model with the shared whole-tower
normalization moments (the new 口径).  Every valid tray sample gets a stable
warning id, a calibrated risk score and an operational level; gate decisions
(extreme outlier quarantine / high-load tail damping) and physical channels add
explainable reasons.  Shift rollups give the operator the per-shift warning
status that was previously frozen on the stale v1/tainted-chain caliber.
"""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from argon_col_purity.argon_grad_step.service import WeightStepResult
from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.distill_mask_norm.contracts import NormalizedTrayVector
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, normalize_samples

from .contracts import (
    LEVEL_ALARM,
    LEVEL_NORMAL,
    LEVEL_SENSOR_FAULT,
    LEVEL_WARNING,
    LEVEL_WATCH,
    RecoveryConfig,
    ShiftWarningSummary,
    TrayWarning,
    WarningReport,
)


def sigmoid_stable(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def risk_from_model(
    features: tuple[float, float, float],
    weights: tuple[float, ...],
    bias: float,
) -> float:
    logit = weights[0] * features[0] + weights[1] * features[1] + weights[2] * features[2] + bias
    if not math.isfinite(logit):
        return 0.0
    return sigmoid_stable(logit)


def level_for_risk(risk: float, config: RecoveryConfig) -> str:
    if risk >= config.warning_alarm_risk:
        return LEVEL_ALARM
    if risk >= config.warning_warning_risk:
        return LEVEL_WARNING
    if risk >= config.warning_watch_risk:
        return LEVEL_WATCH
    return LEVEL_NORMAL


def _physical_reasons(vec: NormalizedTrayVector, config: RecoveryConfig, gate_state: str | None) -> list[str]:
    reasons: list[str] = []
    if gate_state == "quarantined":
        reasons.append("GATE_OUTLIER_QUARANTINED")
    elif gate_state == "downweighted":
        reasons.append("GATE_HIGH_LOAD_TAIL_DAMPED")
    if vec.raw_purity_pct < config.purity_watch_pct:
        reasons.append(f"PURITY_BELOW_WATCH_{config.purity_watch_pct:.1f}")
    if vec.raw_dp_kpa >= config.dp_watch_kpa:
        reasons.append(f"DP_ABOVE_WATCH_{config.dp_watch_kpa:.1f}")
    max_abs_z = max(abs(f) for f in vec.features) if vec.features else 0.0
    if max_abs_z >= 2.5:
        reasons.append(f"TAIL_Z_{max_abs_z:.2f}")
    return reasons


def build_warning_report(
    *,
    incident_id: str,
    basis_label: str,
    policy: DistillPolicySnapshot,
    step: WeightStepResult,
    tagged_vectors: Sequence[tuple[str, NormalizedTrayVector]],
    gate_status: dict[str, str],
    segment_order: Sequence[str],
    segment_batch_ids: dict[str, str | None],
    segment_record_counts: dict[str, int],
    config: RecoveryConfig,
) -> WarningReport:
    """Fan out deterministic per-sample warnings and per-shift rollups."""
    warnings: list[TrayWarning] = []
    per_segment: dict[str, list[TrayWarning]] = {sid: [] for sid in segment_order}

    for seg_id, vec in tagged_vectors:
        if vec.sample_id.startswith("__pad_"):
            continue
        wid = f"rw:{incident_id}:{vec.sample_id}"
        if not vec.is_active:
            reason = vec.isolation_reason or "ISOLATED"
            warning = TrayWarning(
                warning_id=wid,
                incident_id=incident_id,
                segment_id=seg_id,
                sample_id=vec.sample_id,
                tray_index=vec.tray_index,
                shard_id=vec.shard_id,
                event_ts_ms=vec.event_ts_ms,
                risk_score=0.0,
                level=LEVEL_SENSOR_FAULT,
                basis=f"mask:{reason}",
                features=vec.features,
                reasons=(reason,),
            )
            warnings.append(warning)
            per_segment.setdefault(seg_id, []).append(warning)
            continue

        risk = risk_from_model(vec.features, step.next_weights, step.next_bias)
        level = level_for_risk(risk, config)
        gate_state = gate_status.get(vec.sample_id)
        reasons = _physical_reasons(vec, config, gate_state)
        basis = "recovered_canonical_model"
        if gate_state == "quarantined":
            # Extreme sensor distortion is isolated from training but must still
            # reach the operator as a top-level alert.
            level = LEVEL_ALARM
            basis = "recovered_canonical_model+gate_quarantine"
        warning = TrayWarning(
            warning_id=wid,
            incident_id=incident_id,
            segment_id=seg_id,
            sample_id=vec.sample_id,
            tray_index=vec.tray_index,
            shard_id=vec.shard_id,
            event_ts_ms=vec.event_ts_ms,
            risk_score=round(risk, 12),
            level=level,
            basis=basis,
            features=tuple(round(float(f), 12) for f in vec.features),
            reasons=tuple(reasons),
        )
        warnings.append(warning)
        per_segment.setdefault(seg_id, []).append(warning)

    level_counts: dict[str, int] = {}
    for w in warnings:
        level_counts[w.level] = level_counts.get(w.level, 0) + 1

    summaries: list[ShiftWarningSummary] = []
    for seg_id in segment_order:
        seg_warnings = per_segment.get(seg_id, [])
        scored = [w for w in seg_warnings if w.level != LEVEL_SENSOR_FAULT]
        sensor_faults = [w for w in seg_warnings if w.level == LEVEL_SENSOR_FAULT]
        counts: dict[str, int] = {}
        for w in seg_warnings:
            counts[w.level] = counts.get(w.level, 0) + 1
        risks = [w.risk_score for w in scored]
        max_risk = max(risks) if risks else 0.0
        mean_risk = sum(risks) / len(risks) if risks else 0.0
        status = LEVEL_NORMAL
        for w in scored:
            from .contracts import _LEVEL_ORDER

            if _LEVEL_ORDER[w.level] > _LEVEL_ORDER[status]:
                status = w.level
        trigger_reasons = sorted({r for w in seg_warnings for r in w.reasons})[:8]
        digest_src = "|".join(
            f"{w.sample_id}@{w.level}@{w.risk_score:.10f}" for w in sorted(seg_warnings, key=lambda w: w.warning_id)
        )
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
        summaries.append(
            ShiftWarningSummary(
                segment_id=seg_id,
                source_batch_id=segment_batch_ids.get(seg_id),
                total_samples=segment_record_counts.get(seg_id, len(seg_warnings)),
                scored_samples=len(scored),
                sensor_fault_samples=len(sensor_faults),
                level_counts=counts,
                max_risk=round(max_risk, 6),
                mean_risk=round(mean_risk, 6),
                shift_status=status,
                trigger_reasons=tuple(trigger_reasons),
                warning_digest=digest,
            )
        )

    model_digest = hashlib.sha256(
        "|".join([policy.rule_version, *[f"{w:.15g}" for w in step.next_weights], f"{step.next_bias:.15g}"])
        .encode("utf-8")
    ).hexdigest()
    report_digest = hashlib.sha256(
        "|".join(f"{w.warning_id}:{w.level}:{w.risk_score:.12f}" for w in sorted(warnings, key=lambda w: w.warning_id)).encode("utf-8")
    ).hexdigest()

    return WarningReport(
        incident_id=incident_id,
        basis_label=basis_label,
        rule_version=policy.rule_version,
        model_digest=model_digest,
        warnings=tuple(warnings),
        shift_summaries=tuple(summaries),
        level_counts=dict(sorted(level_counts.items())),
        report_digest=report_digest,
    )


def score_legacy_segment_warnings(
    *,
    incident_id: str,
    segment_id: str,
    records: Sequence[AnyRecord],
    policy: DistillPolicySnapshot,
    weights: tuple[float, ...],
    bias: float,
    config: RecoveryConfig,
    source_batch_id: str | None = None,
) -> WarningReport:
    """Reconstruct the stale per-shift warnings emitted on the old tainted chain.

    Uses the segment-local moments that the original per-shift batch used and
    the historical checkpoint weights captured before/at rollback.
    """
    from argon_col_purity.cryo_tray_intake.service import coerce_sample

    samples = [coerce_sample(r) for r in records]
    moments = compute_shifted_moments(samples, policy)
    norm_batch = normalize_samples(segment_id, samples, policy, base_revision=0, shared_moments=moments)
    tagged = [(segment_id, v) for v in norm_batch.vectors]
    return build_warning_report(
        incident_id=f"{incident_id}:legacy",
        basis_label="stale_v1_tainted_chain",
        policy=policy,
        step=_StaticStep(weights=weights, bias=bias),
        tagged_vectors=tagged,
        gate_status={},
        segment_order=[segment_id],
        segment_batch_ids={segment_id: source_batch_id},
        segment_record_counts={segment_id: len(records)},
        config=config,
    )


class _StaticStep:
    """Minimal step carrier for scoring a historical checkpoint."""

    def __init__(self, weights: tuple[float, ...], bias: float) -> None:
        self.next_weights = weights
        self.next_bias = bias


# Type alias kept loose to avoid an import cycle in annotations.
AnyRecord = object


def reconcile_warning_reports(new: WarningReport, stale_by_segment: dict[str, WarningReport]) -> dict[str, object]:
    """Compare corrected warnings against the frozen old-caliber warnings."""
    stale_by_id: dict[str, TrayWarning] = {}
    for report in stale_by_segment.values():
        for w in report.warnings:
            stale_by_id[w.sample_id] = w

    changed_levels = 0
    risk_deltas: list[float] = []
    per_shift: list[dict[str, object]] = []
    new_by_sample = {w.sample_id: w for w in new.warnings}
    for seg in new.shift_summaries:
        seg_stale = stale_by_segment.get(seg.segment_id)
        stale_counts: dict[str, int] = {}
        seg_changed = 0
        seg_deltas: list[float] = []
        if seg_stale is not None:
            for w in seg_stale.warnings:
                stale_counts[w.level] = stale_counts.get(w.level, 0) + 1
                new_w = new_by_sample.get(w.sample_id)
                if new_w is not None:
                    if new_w.level != w.level:
                        seg_changed += 1
                        changed_levels += 1
                    seg_deltas.append(abs(new_w.risk_score - w.risk_score))
                    risk_deltas.append(abs(new_w.risk_score - w.risk_score))
        per_shift.append(
            {
                "segment_id": seg.segment_id,
                "new_status": seg.shift_status,
                "new_level_counts": seg.level_counts,
                "stale_level_counts": stale_counts,
                "level_changed_samples": seg_changed,
                "mean_abs_risk_delta": round(sum(seg_deltas) / len(seg_deltas), 6) if seg_deltas else 0.0,
            }
        )
    return {
        "new_report_digest": new.report_digest,
        "stale_report_digests": {sid: rep.report_digest for sid, rep in stale_by_segment.items()},
        "samples_with_level_change": changed_levels,
        "mean_abs_risk_delta": round(sum(risk_deltas) / len(risk_deltas), 6) if risk_deltas else 0.0,
        "per_shift": per_shift,
    }
