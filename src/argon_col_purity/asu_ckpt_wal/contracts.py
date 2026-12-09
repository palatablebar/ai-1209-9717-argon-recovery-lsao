from __future__ import annotations

from dataclasses import asdict, dataclass, field


class LedgerError(Exception):
    """Base error for cryogenic distillation checkpoint ledger."""


class RevisionConflictError(LedgerError):
    """Raised when optimistic lock expected_revision mismatches current revision."""


class IdempotencyMismatchError(LedgerError):
    """Raised when an idempotency key is reused with a different payload digest."""


class FrozenBatchError(LedgerError):
    """Raised when attempting to commit or replay a batch frozen by rollback."""


class PolicyVersionError(LedgerError):
    """Raised when requested rule_version is missing or inactive."""


@dataclass(frozen=True)
class DistillPolicySnapshot:
    rule_version: str
    pressure_scale_kpa: float = 1.0
    purity_target_pct: float = 95.0
    learning_rate: float = 0.05
    decay_rate: float = 0.02
    clip_norm: float = 2.5
    tail_z_threshold: float = 2.5
    outlier_z_limit: float = 6.0
    choke_purity_floor: float = 88.0
    tail_damp_factor: float = 0.35
    min_scale_floor: float = 1e-6
    late_grace_ms: int = 5000
    parity_tolerance: float = 1e-10

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    revision: int
    rule_version: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    batch_id: str
    idempotency_key: str
    payload_digest: str
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class LedgerStateView:
    revision: int
    active_policy: DistillPolicySnapshot
    weights: tuple[float, ...]
    bias: float
    step_count: int
    frozen_batches: tuple[str, ...]
    commit_count: int


@dataclass(frozen=True)
class CommitBatchRequest:
    batch_id: str
    idempotency_key: str
    expected_revision: int
    rule_version: str
    payload_digest: str
    new_weights: tuple[float, ...]
    new_bias: float
    new_step_count: int
    summary_json: str
    status: str = "COMMITTED"


@dataclass(frozen=True)
class CommitReceipt:
    committed: bool
    deduplicated: bool
    revision: int
    rule_version: str
    batch_id: str
    status: str
    weights: tuple[float, ...]
    bias: float
    step_count: int


@dataclass(frozen=True)
class RollbackOutcome:
    restored_revision: int
    new_revision: int
    restored_rule_version: str
    frozen_batch_ids: tuple[str, ...] = field(default_factory=tuple)
    weights: tuple[float, ...] = field(default_factory=tuple)
    bias: float = 0.0
