"""Health-segment classification, operating-condition comparability and planning.

The analyzer drift is an additive (and possibly ramping) bias on the argon
purity channel.  Raw purity shifts alone cannot separate analyzer drift from a
genuine operating-condition move (high load / high delta-P also lowers purity).
We therefore fit a small condition model ``purity ~ 1 + dp + load`` on the
trusted anchor segment and measure each segment's *condition-adjusted* purity
residual and its within-segment trend.  A standardized fingerprint distance in
moment space then quantifies operating-condition comparability.

The planner combines the two signals:

* drift-contaminated / explicitly marked wrong segments are isolated;
* healthy but condition-incomparable segments force the conservative
  whole-tower topology;
* only an all-healthy, mutually comparable survivor sequence may use the
  bounded-memory segment-stream topology (which is numerically equivalent to
  the one-shot whole-tower accounting, certified by the accounting layer).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake.contracts import TrayTelemetrySample, WindowBounds
from argon_col_purity.cryo_tray_intake.service import compute_payload_digest
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, detect_sentinel_reason

from .contracts import (
    DECISION_ADMIT,
    DECISION_ISOLATE,
    DECISION_REFERENCE,
    HEALTH_DRIFT,
    HEALTH_MARKED_WRONG,
    HEALTH_REGIME_SHIFT,
    HEALTH_TRUSTED,
    HEALTH_UNHEALTHY,
    HEALTH_HEALTHY,
    STRATEGY_SEGMENT_STREAM,
    STRATEGY_TOWER,
    RecoveryConfig,
    RecoveryPlan,
    RecoveryRequest,
    SegmentAssessment,
    SegmentInput,
)


def fit_condition_model(
    samples: Sequence[TrayTelemetrySample], min_samples: int = 8
) -> tuple[float, float, float]:
    """Fit ``argon_purity ~ a + b*dp + c*load`` by a tiny ridge normal solve.

    With too few trusted anchor samples the multivariate fit is unstable; fall
    back to a pure anchor-mean purity model (condition coefficients zero).
    """
    rows = [
        (s.tray_dp_kpa, s.argon_purity_pct, s.vapor_load_ratio)
        for s in samples
        if all(math.isfinite(v) for v in (s.tray_dp_kpa, s.argon_purity_pct, s.vapor_load_ratio))
        and detect_sentinel_reason(s) is None
    ]
    if len(rows) < max(3, int(min_samples)):
        mean_pur = sum(r[1] for r in rows) / len(rows) if rows else 95.0
        return mean_pur, 0.0, 0.0

    a_mat = [[0.0, 0.0, 0.0] for _ in range(3)]
    b_vec = [0.0, 0.0, 0.0]
    for dp, pur, load in rows:
        x = (1.0, dp, load)
        for i in range(3):
            b_vec[i] += x[i] * pur
            for j in range(3):
                a_mat[i][j] += x[i] * x[j]
    # Light ridge keeps the solve stable for narrow operating ranges.
    for i in range(3):
        a_mat[i][i] += 1e-9

    matrix = [a_mat[i][:] + [b_vec[i]] for i in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(matrix[r][col]))
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        pivot_value = matrix[col][col]
        if abs(pivot_value) < 1e-15:
            return sum(r[1] for r in rows) / len(rows), 0.0, 0.0
        for j in range(col, 4):
            matrix[col][j] /= pivot_value
        for row in range(3):
            if row == col:
                continue
            factor = matrix[row][col]
            for j in range(col, 4):
                matrix[row][j] -= factor * matrix[col][j]
    return matrix[0][3], matrix[1][3], matrix[2][3]


def condition_residual_stats(
    samples: Sequence[TrayTelemetrySample], coef: tuple[float, float, float]
) -> tuple[float, float]:
    """Return mean condition-adjusted purity residual (pct) and ramp (pct/h)."""
    residuals: list[tuple[float, float]] = []  # (hours since first ts, residual)
    ts_values = [s.event_ts_ms for s in samples if not s.is_padding]
    t0 = min(ts_values) if ts_values else 0
    a, b_dp, c_load = coef
    for s in samples:
        if s.is_padding or detect_sentinel_reason(s) is not None:
            continue
        if not all(math.isfinite(v) for v in (s.tray_dp_kpa, s.argon_purity_pct, s.vapor_load_ratio)):
            continue
        predicted = a + b_dp * s.tray_dp_kpa + c_load * s.vapor_load_ratio
        residual = s.argon_purity_pct - predicted
        hours = (s.event_ts_ms - t0) / 3_600_000.0
        residuals.append((hours, residual))
    if not residuals:
        return 0.0, 0.0
    mean_resid = sum(r for _, r in residuals) / len(residuals)
    mean_x = sum(x for x, _ in residuals) / len(residuals)
    denom = sum((x - mean_x) ** 2 for x, _ in residuals)
    if denom <= 1e-12:
        return mean_resid, 0.0
    slope = sum((x - mean_x) * (r - mean_resid) for x, r in residuals) / denom
    return mean_resid, slope


def fingerprint(samples: Sequence[TrayTelemetrySample], policy: DistillPolicySnapshot) -> dict[str, float]:
    """Canonical operating-condition fingerprint from shifted robust moments."""
    stats = compute_shifted_moments(samples, policy)
    return {
        "dp_mean": stats.dp_mean,
        "dp_std": stats.dp_std,
        "purity_centered_mean": stats.purity_mean,
        "purity_std": stats.purity_std,
        "load_mean": stats.load_mean,
        "load_std": stats.load_std,
        "active_count": float(stats.active_count),
    }


def comparability_distance(fp: dict[str, float], ref_fp: dict[str, float]) -> float:
    """Standardized moment-space distance; ~0 for same regime, >2 for a shift."""
    scales = {
        "dp_mean": max(ref_fp["dp_std"], 1e-6),
        "purity_centered_mean": max(ref_fp["purity_std"], 1e-6),
        "load_mean": max(ref_fp["load_std"], 1e-6),
    }
    return math.sqrt(
        ((fp["dp_mean"] - ref_fp["dp_mean"]) / scales["dp_mean"]) ** 2
        + ((fp["purity_centered_mean"] - ref_fp["purity_centered_mean"]) / scales["purity_centered_mean"]) ** 2
        + ((fp["load_mean"] - ref_fp["load_mean"]) / scales["load_mean"]) ** 2
    )


def segment_digest(samples: Sequence[TrayTelemetrySample], policy: DistillPolicySnapshot, window: WindowBounds) -> str:
    return compute_payload_digest(samples, rule_version=policy.rule_version, window=window)


def classify_segment(
    seg: SegmentInput,
    ordinal: int,
    samples: Sequence[TrayTelemetrySample],
    rejected_late: int,
    window: WindowBounds,
    policy: DistillPolicySnapshot,
    config: RecoveryConfig,
    ref_coef: tuple[float, float, float],
    ref_fp: dict[str, float],
    frozen_batch_ids: frozenset[str] | set[str],
) -> SegmentAssessment:
    """Produce the health/comparability verdict and isolation decision."""
    reasons: list[str] = []
    non_padding = [s for s in samples if not s.is_padding]
    sentinel_count = sum(1 for s in non_padding if detect_sentinel_reason(s) is not None)
    valid_count = len(non_padding) - sentinel_count
    accepted_count = len(samples)

    bias, trend_per_hour = condition_residual_stats(non_padding, ref_coef)
    ts_values = [s.event_ts_ms for s in non_padding]
    span_hours = (max(ts_values) - min(ts_values)) / 3_600_000.0 if ts_values else 0.0
    trend_total = trend_per_hour * span_hours
    fp = fingerprint(samples, policy)
    distance = comparability_distance(fp, ref_fp)
    digest = segment_digest(samples, policy, window)

    role = (seg.role or "auto").strip().lower()
    is_reference_role = role == "trusted"
    explicitly_wrong = role == "drift"
    ledger_frozen = bool(seg.source_batch_id and seg.source_batch_id in frozen_batch_ids)
    if ledger_frozen:
        reasons.append(f"source batch {seg.source_batch_id} is frozen by rollback/retraction")

    drift_by_signal = (
        abs(bias) >= config.drift_bias_threshold_pct
        or abs(trend_total) >= config.drift_trend_threshold_pct
    )
    if drift_by_signal:
        reasons.append(
            f"condition-adjusted purity bias={bias:+.3f}pct "
            f"(threshold {config.drift_bias_threshold_pct}) total ramp={trend_total:+.3f}pct "
            f"over {span_hours:.2f}h (slope {trend_per_hour:+.3f}pct/h, "
            f"threshold ramp {config.drift_trend_threshold_pct}pct)"
        )
    reasons.append(f"operating-condition distance={distance:.3f} vs trusted anchor")

    health = HEALTH_HEALTHY
    decision = DECISION_ADMIT

    if is_reference_role:
        health = HEALTH_TRUSTED
        decision = DECISION_REFERENCE
        reasons.append("designated trusted healthy anchor; retained as recovery base checkpoint")
    elif valid_count <= 0:
        health = HEALTH_UNHEALTHY
        decision = DECISION_ISOLATE
        reasons.append("no valid active samples after sentinel isolation")
    elif explicitly_wrong:
        health = HEALTH_DRIFT if drift_by_signal else HEALTH_MARKED_WRONG
        decision = DECISION_ISOLATE
        if not drift_by_signal:
            reasons.append("segment explicitly marked as analyzer-drift wrong batch")
        else:
            reasons.append("drift signature confirmed; wrong batch must stay separated")
    elif drift_by_signal:
        health = HEALTH_DRIFT
        decision = DECISION_ISOLATE
        reasons.append("data-driven drift detection overrides healthy role hint; isolating")
    elif distance > config.regime_distance_threshold:
        health = HEALTH_REGIME_SHIFT
        reasons.append(
            f"operating regime differs from anchor (distance {distance:.2f} > "
            f"{config.regime_distance_threshold}); analyzer channel itself is clean"
        )

    if sentinel_count:
        reasons.append(f"{sentinel_count} sentinel/non-finite record(s) isolated by intake masks")
    if rejected_late:
        reasons.append(f"{rejected_late} over-late record(s) rejected by window contract")

    return SegmentAssessment(
        segment_id=seg.segment_id,
        ordinal=ordinal,
        role_hint=role,
        source_batch_id=seg.source_batch_id,
        source_idempotency_key=seg.source_idempotency_key,
        health=health,
        decision=decision,
        reasons=tuple(reasons),
        record_count=len(seg.records),
        accepted_count=accepted_count,
        valid_count=valid_count,
        sentinel_count=sentinel_count,
        rejected_late=rejected_late,
        drift_bias_residual_pct=round(bias, 6),
        drift_trend_pct_per_hour=round(trend_per_hour, 6),
        drift_trend_total_pct=round(trend_total, 6),
        comparability_distance=round(distance, 6),
        fingerprint={k: round(v, 12) for k, v in fp.items()},
        payload_digest=digest,
        ledger_frozen=ledger_frozen,
    )


def build_recovery_plan(
    request: RecoveryRequest,
    assessments: Sequence[SegmentAssessment],
    config: RecoveryConfig,
    request_digest: str,
) -> RecoveryPlan:
    """Choose segment-stream vs whole-tower topology from health/comparability."""
    by_id = {a.segment_id: a for a in assessments}
    reference_id = request.reference_segment_id or next(
        (a.segment_id for a in assessments if a.decision == DECISION_REFERENCE),
        assessments[0].segment_id if assessments else "",
    )

    reference_ids = tuple(a.segment_id for a in assessments if a.decision == DECISION_REFERENCE)
    admitted = tuple(a.segment_id for a in assessments if a.decision == DECISION_ADMIT)
    isolated = tuple(a.segment_id for a in assessments if a.decision == DECISION_ISOLATE)

    requested = request.strategy
    rationale: list[str] = []
    if requested in (STRATEGY_SEGMENT_STREAM, STRATEGY_TOWER):
        selected = requested
        rationale.append(f"topology explicitly requested as {requested}")
    else:
        use_tower = False
        if isolated:
            use_tower = True
            rationale.append(
                f"{len(isolated)} wrong/drift segment(s) separated ({', '.join(isolated)}); "
                "rebuild surviving sequence with the conservative whole-tower accounting"
            )
        for aid in admitted:
            assessment = by_id[aid]
            dist = assessment.comparability_distance or 0.0
            if assessment.health == HEALTH_REGIME_SHIFT:
                use_tower = True
                rationale.append(
                    f"healthy segment {aid} runs a different operating regime "
                    f"(moment distance={dist:.2f} > regime threshold "
                    f"{config.regime_distance_threshold}); shared whole-tower moments chosen over local continuation"
                )
            elif dist > config.comparable_distance_threshold:
                use_tower = True
                rationale.append(
                    f"healthy segment {aid} is condition-incomparable with anchor "
                    f"(distance={dist:.2f} > {config.comparable_distance_threshold}); "
                    "shared whole-tower moments chosen over local continuation"
                )
            if assessment.health == HEALTH_DRIFT:
                use_tower = True
                rationale.append(f"segment {aid} carries residual drift signature")
        if use_tower:
            selected = STRATEGY_TOWER
            rationale.append("selected whole-tower one-shot-equivalent replay for stability")
        else:
            selected = STRATEGY_SEGMENT_STREAM
            rationale.append(
                "all surviving segments are healthy and condition-comparable; "
                "ordered segment streaming with per-segment receipts keeps the evolution "
                "trail and bounded memory while sharing one canonical accounting"
            )

    if not admitted:
        rationale.append("WARNING: no segment admitted for recovery accounting")

    return RecoveryPlan(
        incident_id=request.incident_id,
        request_digest=request_digest,
        requested_strategy=request.strategy,
        strategy=selected,
        rationale=tuple(rationale),
        reference_segment_id=reference_id,
        assessments=tuple(assessments),
        admitted_segment_ids=admitted,
        isolated_segment_ids=isolated,
        reference_segment_ids=reference_ids or ((reference_id,) if reference_id else ()),
        config=config,
    )


def with_ledger_frozen(assessment: SegmentAssessment, frozen: bool) -> SegmentAssessment:
    """Return a copy with the ledger-frozen cross-check flag refreshed."""
    if assessment.ledger_frozen == frozen:
        return assessment
    return replace(assessment, ledger_frozen=frozen)
