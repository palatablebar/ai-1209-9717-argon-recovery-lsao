from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    IntakeEnvelope,
    IntakeValidationError,
    TrayMicroBatch,
    TrayTelemetrySample,
    WindowBoundaryError,
    WindowBounds,
)


def _to_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def coerce_sample(raw: Mapping[str, Any] | TrayTelemetrySample, seq_hint: int = 0) -> TrayTelemetrySample:
    """Convert raw mapping or sample object into a normalized TrayTelemetrySample."""
    if isinstance(raw, TrayTelemetrySample):
        if raw.is_padding and raw.sample_weight != 0.0:
            return TrayTelemetrySample(
                sample_id=raw.sample_id,
                tray_index=raw.tray_index,
                shard_id=raw.shard_id,
                event_ts_ms=raw.event_ts_ms,
                tray_dp_kpa=raw.tray_dp_kpa,
                argon_purity_pct=raw.argon_purity_pct,
                vapor_load_ratio=raw.vapor_load_ratio,
                choke_label=raw.choke_label,
                sample_weight=0.0,
                is_padding=True,
                is_late=raw.is_late,
                seq_hint=raw.seq_hint,
            )
        return raw

    sample_id = str(raw.get("sample_id", "")).strip()
    if not sample_id:
        raise IntakeValidationError("Missing sample_id in tray telemetry record")
    is_padding = bool(raw.get("is_padding", False))
    weight = 0.0 if is_padding else _to_float(raw.get("sample_weight", 1.0), default=1.0)
    return TrayTelemetrySample(
        sample_id=sample_id,
        tray_index=int(raw.get("tray_index", 0)),
        shard_id=str(raw.get("shard_id", "shard-0")),
        event_ts_ms=int(raw.get("event_ts_ms", 0)),
        tray_dp_kpa=_to_float(raw.get("tray_dp_kpa")),
        argon_purity_pct=_to_float(raw.get("argon_purity_pct")),
        vapor_load_ratio=_to_float(raw.get("vapor_load_ratio", 1.0)),
        choke_label=_to_float(raw.get("choke_label", 0.0), default=0.0),
        sample_weight=weight,
        is_padding=is_padding,
        is_late=bool(raw.get("is_late", False)),
        seq_hint=int(raw.get("seq_hint", seq_hint)),
    )


def validate_window_timestamp(event_ts_ms: int, window: WindowBounds) -> tuple[bool, bool]:
    """Check event timestamp against window bounds.

    Returns (accepted, is_late). Raises WindowBoundaryError on future leakage.
    """
    if event_ts_ms > window.window_end_ms:
        if window.strict_future:
            raise WindowBoundaryError(
                f"Future window leakage: event_ts_ms={event_ts_ms} > window_end_ms={window.window_end_ms}"
            )
        return False, False
    earliest_allowed = window.window_start_ms - window.late_grace_ms
    if event_ts_ms < earliest_allowed:
        return False, True
    is_late = event_ts_ms < window.window_start_ms
    return True, is_late


def build_padding_slot(batch_id: str, chunk_index: int, slot_index: int, window: WindowBounds) -> TrayTelemetrySample:
    """Create a zero-weight padding slot for micro-batch alignment."""
    return TrayTelemetrySample(
        sample_id=f"__pad_{batch_id}_{chunk_index}_{slot_index}",
        tray_index=-1,
        shard_id="__pad__",
        event_ts_ms=window.window_start_ms,
        tray_dp_kpa=0.0,
        argon_purity_pct=0.0,
        vapor_load_ratio=0.0,
        choke_label=0.0,
        sample_weight=0.0,
        is_padding=True,
        is_late=False,
        seq_hint=-1,
    )


def sort_canonical_samples(samples: Sequence[TrayTelemetrySample]) -> tuple[TrayTelemetrySample, ...]:
    """Order samples deterministically by canonical key."""
    return tuple(sorted(samples, key=lambda s: s.canonical_key()))


def compute_payload_digest(samples: Sequence[TrayTelemetrySample], rule_version: str, window: WindowBounds) -> str:
    """Compute canonical SHA-256 digest independent of input permutation or padding."""
    non_pad = sort_canonical_samples([s for s in samples if not s.is_padding])
    encoded = [
        {
            "id": s.sample_id,
            "tray": s.tray_index,
            "shard": s.shard_id,
            "ts": s.event_ts_ms,
            "dp": repr(s.tray_dp_kpa) if not math.isfinite(s.tray_dp_kpa) else round(s.tray_dp_kpa, 12),
            "pur": repr(s.argon_purity_pct) if not math.isfinite(s.argon_purity_pct) else round(s.argon_purity_pct, 12),
            "load": repr(s.vapor_load_ratio) if not math.isfinite(s.vapor_load_ratio) else round(s.vapor_load_ratio, 12),
            "lbl": repr(s.choke_label) if not math.isfinite(s.choke_label) else round(s.choke_label, 12),
            "w": repr(s.sample_weight) if not math.isfinite(s.sample_weight) else round(s.sample_weight, 12),
        }
        for s in non_pad
    ]
    payload = {
        "rule_version": rule_version,
        "window": [window.window_start_ms, window.window_end_ms, window.late_grace_ms],
        "records": encoded,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw_bytes).hexdigest()


def partition_by_shard(samples: Sequence[TrayTelemetrySample]) -> dict[str, tuple[TrayTelemetrySample, ...]]:
    """Group non-padding samples by shard_id in canonical order."""
    grouped: dict[str, list[TrayTelemetrySample]] = {}
    for sample in samples:
        if sample.is_padding:
            continue
        grouped.setdefault(sample.shard_id, []).append(sample)
    return {
        shard: sort_canonical_samples(items)
        for shard, items in sorted(grouped.items(), key=lambda kv: kv[0])
    }


def ingest_and_chunk(
    batch_id: str,
    raw_records: Sequence[Mapping[str, Any] | TrayTelemetrySample],
    window: WindowBounds,
    rule_version: str,
    micro_batch_size: int = 8,
    pad_to_batch_size: bool = False,
) -> IntakeEnvelope:
    """Validate timestamps, build canonical payload digest, and split into micro-batches."""
    if not batch_id:
        raise IntakeValidationError("batch_id must be non-empty")
    if micro_batch_size < 1:
        raise IntakeValidationError("micro_batch_size must be >= 1")

    accepted_samples: list[TrayTelemetrySample] = []
    rejected_late = 0
    total_input_padding = 0

    for idx, raw in enumerate(raw_records):
        sample = coerce_sample(raw, seq_hint=idx)
        if sample.is_padding:
            total_input_padding += 1
            accepted_samples.append(sample)
            continue
        accepted, is_late = validate_window_timestamp(sample.event_ts_ms, window)
        if not accepted:
            rejected_late += 1
            continue
        if is_late and not sample.is_late:
            sample = TrayTelemetrySample(
                sample_id=sample.sample_id,
                tray_index=sample.tray_index,
                shard_id=sample.shard_id,
                event_ts_ms=sample.event_ts_ms,
                tray_dp_kpa=sample.tray_dp_kpa,
                argon_purity_pct=sample.argon_purity_pct,
                vapor_load_ratio=sample.vapor_load_ratio,
                choke_label=sample.choke_label,
                sample_weight=sample.sample_weight,
                is_padding=False,
                is_late=True,
                seq_hint=sample.seq_hint,
            )
        accepted_samples.append(sample)

    digest = compute_payload_digest(accepted_samples, rule_version=rule_version, window=window)

    micro_batches: list[TrayMicroBatch] = []
    total_padding_added = 0
    if not accepted_samples:
        return IntakeEnvelope(
            batch_id=batch_id,
            rule_version=rule_version,
            window=window,
            micro_batches=(),
            total_valid=0,
            total_padding=total_input_padding,
            rejected_late=rejected_late,
            payload_digest=digest,
        )

    for chunk_idx, start in enumerate(range(0, len(accepted_samples), micro_batch_size)):
        chunk = list(accepted_samples[start : start + micro_batch_size])
        pad_added = 0
        if pad_to_batch_size and len(chunk) < micro_batch_size:
            needed = micro_batch_size - len(chunk)
            for slot_idx in range(needed):
                chunk.append(build_padding_slot(batch_id, chunk_idx, slot_idx, window))
            pad_added = needed
            total_padding_added += needed
        pad_count = sum(1 for item in chunk if item.is_padding)
        valid_count = len(chunk) - pad_count
        late_count = sum(1 for item in chunk if (not item.is_padding and item.is_late))
        micro_batches.append(
            TrayMicroBatch(
                batch_id=batch_id,
                chunk_index=chunk_idx,
                rule_version=rule_version,
                window=window,
                samples=tuple(chunk),
                valid_slot_count=valid_count,
                padding_slot_count=pad_count,
                late_count=late_count,
            )
        )

    total_valid = sum(mb.valid_slot_count for mb in micro_batches)
    total_padding = sum(mb.padding_slot_count for mb in micro_batches)
    return IntakeEnvelope(
        batch_id=batch_id,
        rule_version=rule_version,
        window=window,
        micro_batches=tuple(micro_batches),
        total_valid=total_valid,
        total_padding=total_padding,
        rejected_late=rejected_late,
        payload_digest=digest,
    )
