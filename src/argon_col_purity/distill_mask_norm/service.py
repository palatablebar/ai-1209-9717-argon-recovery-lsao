from __future__ import annotations

import math
from decimal import Context, Decimal
from typing import Sequence

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake.contracts import TrayMicroBatch, TrayTelemetrySample

from .contracts import (
    ColumnMomentStats,
    MaskedNormBatch,
    NormPolicyMismatchError,
    NormalizedTrayVector,
)

_DEC_CTX = Context(prec=34)


def detect_sentinel_reason(sample: TrayTelemetrySample) -> str | None:
    """Identify offline analyzer sentinels, non-finite readings, or invalid weights."""
    if sample.is_padding:
        return None
    fields = (
        sample.tray_dp_kpa,
        sample.argon_purity_pct,
        sample.vapor_load_ratio,
        sample.choke_label,
        sample.sample_weight,
    )
    if any(not math.isfinite(val) for val in fields):
        return "NON_FINITE_SENSOR"
    if sample.tray_dp_kpa <= -500.0:
        return "DP_TRANSMITTER_SENTINEL"
    if sample.argon_purity_pct < 0.0 or sample.argon_purity_pct > 100.0:
        return "ANALYZER_PURITY_OUT_OF_RANGE"
    if sample.vapor_load_ratio < 0.0:
        return "NEGATIVE_VAPOR_LOAD"
    if sample.sample_weight <= 0.0:
        return "NON_POSITIVE_WEIGHT"
    return None


def _shifted_channel_stats(values: Sequence[float], min_scale_floor: float) -> tuple[float, float, float]:
    """Compute anchor-shifted mean and scale-protected std without overflow or cancellation."""
    if not values:
        return 0.0, 0.0, max(min_scale_floor, 1e-6)
    anchor_f = float(values[0])
    anchor_d = _DEC_CTX.create_decimal(repr(anchor_f))
    deltas = [_DEC_CTX.subtract(_DEC_CTX.create_decimal(repr(float(v))), anchor_d) for v in values]
    n_dec = _DEC_CTX.create_decimal(len(deltas))

    sum_delta = Decimal(0)
    max_abs = Decimal(0)
    for d in deltas:
        sum_delta = _DEC_CTX.add(sum_delta, d)
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad

    mean_delta = _DEC_CTX.divide(sum_delta, n_dec)
    mean_val = float(_DEC_CTX.add(anchor_d, mean_delta))

    if max_abs == 0:
        return anchor_f, mean_val, max(min_scale_floor, 1e-6)

    scaled_sq_sum = Decimal(0)
    for d in deltas:
        centered = _DEC_CTX.subtract(d, mean_delta)
        unit = _DEC_CTX.divide(centered, max_abs)
        scaled_sq_sum = _DEC_CTX.add(scaled_sq_sum, _DEC_CTX.multiply(unit, unit))

    scaled_var = _DEC_CTX.divide(scaled_sq_sum, n_dec)
    std_dec = _DEC_CTX.multiply(max_abs, _DEC_CTX.sqrt(scaled_var))
    std_val = float(std_dec)
    if not math.isfinite(std_val) or std_val < min_scale_floor:
        std_val = min_scale_floor
    return anchor_f, mean_val, std_val


def compute_shifted_moments(
    samples: Sequence[TrayTelemetrySample],
    policy: DistillPolicySnapshot,
) -> ColumnMomentStats:
    """Estimate column ΔP, purity, and vapor load moments over active samples only."""
    padded_count = 0
    sentinel_count = 0
    active_samples: list[TrayTelemetrySample] = []

    for sample in samples:
        if sample.is_padding:
            padded_count += 1
            continue
        if detect_sentinel_reason(sample) is not None:
            sentinel_count += 1
            continue
        active_samples.append(sample)

    active_samples.sort(key=lambda s: s.canonical_key())
    dp_vals = [s.tray_dp_kpa * policy.pressure_scale_kpa for s in active_samples]
    pur_vals = [s.argon_purity_pct - policy.purity_target_pct for s in active_samples]
    load_vals = [s.vapor_load_ratio for s in active_samples]

    dp_anchor, dp_mean, dp_std = _shifted_channel_stats(dp_vals, policy.min_scale_floor)
    pur_anchor, pur_mean, pur_std = _shifted_channel_stats(pur_vals, policy.min_scale_floor)
    load_anchor, load_mean, load_std = _shifted_channel_stats(load_vals, policy.min_scale_floor)

    return ColumnMomentStats(
        rule_version=policy.rule_version,
        active_count=len(active_samples),
        padded_count=padded_count,
        sentinel_count=sentinel_count,
        dp_anchor=dp_anchor,
        dp_mean=dp_mean,
        dp_std=dp_std,
        purity_anchor=pur_anchor,
        purity_mean=pur_mean,
        purity_std=pur_std,
        load_anchor=load_anchor,
        load_mean=load_mean,
        load_std=load_std,
    )


def _normalize_single_sample(
    sample: TrayTelemetrySample,
    policy: DistillPolicySnapshot,
    moments: ColumnMomentStats,
) -> NormalizedTrayVector:
    if sample.is_padding:
        return NormalizedTrayVector(
            sample_id=sample.sample_id,
            tray_index=sample.tray_index,
            shard_id=sample.shard_id,
            event_ts_ms=sample.event_ts_ms,
            canonical_key=sample.canonical_key(),
            features=(0.0, 0.0, 0.0),
            target=0.0,
            mask_weight=0.0,
            is_active=False,
            isolation_reason="PADDING_SLOT",
            raw_purity_pct=0.0,
            raw_dp_kpa=0.0,
        )

    sentinel_reason = detect_sentinel_reason(sample)
    if sentinel_reason is not None:
        return NormalizedTrayVector(
            sample_id=sample.sample_id,
            tray_index=sample.tray_index,
            shard_id=sample.shard_id,
            event_ts_ms=sample.event_ts_ms,
            canonical_key=sample.canonical_key(),
            features=(0.0, 0.0, 0.0),
            target=0.0,
            mask_weight=0.0,
            is_active=False,
            isolation_reason=sentinel_reason,
            raw_purity_pct=0.0,
            raw_dp_kpa=0.0,
        )

    dp_scaled = sample.tray_dp_kpa * policy.pressure_scale_kpa
    pur_centered = sample.argon_purity_pct - policy.purity_target_pct

    f_dp = (dp_scaled - moments.dp_mean) / moments.dp_std
    f_pur = (pur_centered - moments.purity_mean) / moments.purity_std
    f_load = (sample.vapor_load_ratio - moments.load_mean) / moments.load_std

    if not (math.isfinite(f_dp) and math.isfinite(f_pur) and math.isfinite(f_load)):
        return NormalizedTrayVector(
            sample_id=sample.sample_id,
            tray_index=sample.tray_index,
            shard_id=sample.shard_id,
            event_ts_ms=sample.event_ts_ms,
            canonical_key=sample.canonical_key(),
            features=(0.0, 0.0, 0.0),
            target=0.0,
            mask_weight=0.0,
            is_active=False,
            isolation_reason="NON_FINITE_NORMALIZED_FEATURE",
            raw_purity_pct=sample.argon_purity_pct,
            raw_dp_kpa=sample.tray_dp_kpa,
        )

    return NormalizedTrayVector(
        sample_id=sample.sample_id,
        tray_index=sample.tray_index,
        shard_id=sample.shard_id,
        event_ts_ms=sample.event_ts_ms,
        canonical_key=sample.canonical_key(),
        features=(f_dp, f_pur, f_load),
        target=sample.choke_label,
        mask_weight=sample.sample_weight,
        is_active=True,
        isolation_reason=None,
        raw_purity_pct=sample.argon_purity_pct,
        raw_dp_kpa=sample.tray_dp_kpa,
    )


def normalize_micro_batch(
    micro_batch: TrayMicroBatch,
    policy: DistillPolicySnapshot,
    base_revision: int,
    shared_moments: ColumnMomentStats | None = None,
) -> MaskedNormBatch:
    """Normalize a micro-batch using shared or batch moments while masking padding and sentinels."""
    if micro_batch.rule_version != policy.rule_version:
        raise NormPolicyMismatchError(
            f"Micro-batch rule_version={micro_batch.rule_version} mismatches policy={policy.rule_version}"
        )
    moments = shared_moments if shared_moments is not None else compute_shifted_moments(micro_batch.samples, policy)
    if moments.rule_version != policy.rule_version:
        raise NormPolicyMismatchError(
            f"Shared moments rule_version={moments.rule_version} mismatches policy={policy.rule_version}"
        )
    vectors = tuple(_normalize_single_sample(s, policy, moments) for s in micro_batch.samples)
    isolated = tuple(
        v.sample_id for v in vectors if (not v.is_active and v.isolation_reason not in (None, "PADDING_SLOT"))
    )
    return MaskedNormBatch(
        batch_id=micro_batch.batch_id,
        chunk_index=micro_batch.chunk_index,
        rule_version=policy.rule_version,
        base_revision=base_revision,
        vectors=vectors,
        moments=moments,
        isolated_samples=isolated,
    )


def normalize_samples(
    batch_id: str,
    samples: Sequence[TrayTelemetrySample],
    policy: DistillPolicySnapshot,
    base_revision: int,
    shared_moments: ColumnMomentStats | None = None,
) -> MaskedNormBatch:
    """Normalize an arbitrary sample sequence under active policy and revision."""
    moments = shared_moments if shared_moments is not None else compute_shifted_moments(samples, policy)
    vectors = tuple(_normalize_single_sample(s, policy, moments) for s in samples)
    isolated = tuple(
        v.sample_id for v in vectors if (not v.is_active and v.isolation_reason not in (None, "PADDING_SLOT"))
    )
    return MaskedNormBatch(
        batch_id=batch_id,
        chunk_index=0,
        rule_version=policy.rule_version,
        base_revision=base_revision,
        vectors=vectors,
        moments=moments,
        isolated_samples=isolated,
    )
