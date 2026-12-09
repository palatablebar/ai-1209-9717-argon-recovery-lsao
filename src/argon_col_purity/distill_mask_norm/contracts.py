from __future__ import annotations

from dataclasses import dataclass


class NormPolicyMismatchError(ValueError):
    """Raised when micro-batch rule_version mismatches active distillation policy."""


@dataclass(frozen=True)
class NormalizedTrayVector:
    sample_id: str
    tray_index: int
    shard_id: str
    event_ts_ms: int
    canonical_key: tuple[str, int, int, str]
    features: tuple[float, float, float]
    target: float
    mask_weight: float
    is_active: bool
    isolation_reason: str | None = None
    raw_purity_pct: float = 0.0
    raw_dp_kpa: float = 0.0


@dataclass(frozen=True)
class ColumnMomentStats:
    rule_version: str
    active_count: int
    padded_count: int
    sentinel_count: int
    dp_anchor: float
    dp_mean: float
    dp_std: float
    purity_anchor: float
    purity_mean: float
    purity_std: float
    load_anchor: float
    load_mean: float
    load_std: float


@dataclass(frozen=True)
class MaskedNormBatch:
    batch_id: str
    chunk_index: int
    rule_version: str
    base_revision: int
    vectors: tuple[NormalizedTrayVector, ...]
    moments: ColumnMomentStats
    isolated_samples: tuple[str, ...]
