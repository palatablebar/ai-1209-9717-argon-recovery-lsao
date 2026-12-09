from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ReconciliationSummary:
    batch_id: str
    rule_version: str
    base_revision: int
    committed_revision: int
    status: str
    deduplicated: bool
    total_records: int
    valid_records: int
    padded_records: int
    sentinel_records: int
    quarantined_records: int
    downweighted_records: int
    rejected_late_records: int
    micro_batch_count: int
    tree_depth: int
    parity_delta: float
    grad_l2_norm: float
    clipped: bool
    prev_weights: tuple[float, ...]
    next_weights: tuple[float, ...]
    prev_bias: float
    next_bias: float
    next_step_count: int
    verdict_code: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("prev_weights", "next_weights", "reasons"):
            data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class AuditSnapshotView:
    revision: int
    rule_version: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    frozen_batches: tuple[str, ...]
    recent_audits: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("weights", "frozen_batches", "recent_audits"):
            data[key] = list(data[key])
        return data
