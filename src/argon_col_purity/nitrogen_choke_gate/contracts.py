from __future__ import annotations

from dataclasses import dataclass

from argon_col_purity.distill_mask_norm.contracts import NormalizedTrayVector


@dataclass(frozen=True)
class ArbitedBatchPlan:
    vectors: tuple[NormalizedTrayVector, ...]
    quarantined_ids: tuple[str, ...]
    downweighted_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateVerdict:
    approved: bool
    verdict_code: str
    rule_version: str
    base_revision: int
    quarantined_ids: tuple[str, ...]
    downweighted_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]
    max_parity_delta: float
    reasons: tuple[str, ...]
