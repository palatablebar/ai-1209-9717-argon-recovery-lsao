"""Recovery ledger and corrected choke-warning contracts.

The recovery subsystem sits above the versioned WAL ledger and the existing
mask/normalize/tree/step/gate pipeline.  It turns the incident timeline
(trusted anchor -> analyzer-drift wrong batches -> frozen healthy shifts) into
an isolated recovery book and a model accounting that is provably equivalent
to a single whole-tower calculation over the surviving healthy sequence.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, get_args, get_origin, get_type_hints

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake.contracts import TrayTelemetrySample, WindowBounds


class RecoveryError(Exception):
    """Base error for incident recovery orchestration."""


class RecoveryRequestError(RecoveryError, ValueError):
    """Malformed recovery request (unknown segment, bad window, ...)."""


class RecoveryNoHealthySegmentError(RecoveryError):
    """Every candidate segment was isolated; nothing safe to re-account."""


class RecoveryIdempotencyMismatchError(RecoveryError):
    """Same incident id reused with a different canonical request digest."""


class RecoveryConflictError(RecoveryError):
    """Recovery cannot be applied against the current ledger revision."""


# Segment health classifications -------------------------------------------------

HEALTH_TRUSTED = "TRUSTED_BASELINE"
HEALTH_HEALTHY = "HEALTHY"
HEALTH_REGIME_SHIFT = "REGIME_SHIFT_HEALTHY"
HEALTH_DRIFT = "DRIFT_CONTAMINATED"
HEALTH_MARKED_WRONG = "MARKED_WRONG_BATCH"
HEALTH_UNHEALTHY = "UNHEALTHY"

DECISION_REFERENCE = "USE_AS_REFERENCE"
DECISION_ADMIT = "ADMIT_RECOVERY"
DECISION_ISOLATE = "ISOLATE_WRONG_BATCH"

# Recovery topologies ------------------------------------------------------------

STRATEGY_AUTO = "auto"
STRATEGY_SEGMENT_STREAM = "segment_stream"
STRATEGY_TOWER = "tower_replay"
VALID_STRATEGIES = (STRATEGY_AUTO, STRATEGY_SEGMENT_STREAM, STRATEGY_TOWER)

# Warning levels -----------------------------------------------------------------

LEVEL_NORMAL = "NORMAL"
LEVEL_WATCH = "WATCH"
LEVEL_WARNING = "WARNING"
LEVEL_ALARM = "ALARM"
LEVEL_SENSOR_FAULT = "SENSOR_FAULT"
_LEVEL_ORDER = {
    LEVEL_NORMAL: 0,
    LEVEL_WATCH: 1,
    LEVEL_WARNING: 2,
    LEVEL_ALARM: 3,
    LEVEL_SENSOR_FAULT: 4,
}


@dataclass(frozen=True)
class RecoveryConfig:
    """Thresholds governing drift detection, comparability and warning levels."""

    drift_bias_threshold_pct: float = 1.5
    drift_trend_threshold_pct: float = 1.0
    comparable_distance_threshold: float = 3.0
    regime_distance_threshold: float = 2.0
    min_reference_samples: int = 8
    micro_batch_size: int = 50
    parity_tolerance: float = 1e-10
    warning_watch_risk: float = 0.45
    warning_warning_risk: float = 0.55
    warning_alarm_risk: float = 0.75
    purity_watch_pct: float = 94.5
    dp_watch_kpa: float = 20.5
    performance_budget_ratio: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "RecoveryConfig":
        if not raw:
            return cls()
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in dict(raw).items() if k in fields})


@dataclass(frozen=True)
class SegmentInput:
    """One timeline segment (a shift or a wrong-batch window) and its vouchers."""

    segment_id: str
    records: tuple[Mapping[str, Any] | TrayTelemetrySample, ...]
    window: WindowBounds | None = None
    role: str = "auto"  # auto | trusted | healthy | drift
    source_batch_id: str | None = None
    source_idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "role": self.role,
            "source_batch_id": self.source_batch_id,
            "source_idempotency_key": self.source_idempotency_key,
            "window": None if self.window is None else asdict(self.window),
            "record_count": len(self.records),
        }


@dataclass(frozen=True)
class RecoveryRequest:
    """Full recovery instruction: incident id, timeline segments, topology."""

    incident_id: str
    segments: tuple[SegmentInput, ...]
    strategy: str = STRATEGY_AUTO
    reference_segment_id: str | None = None
    config: RecoveryConfig | None = None
    policy: DistillPolicySnapshot | None = None
    base_weights: tuple[float, ...] | None = None
    base_bias: float | None = None
    base_step_count: int | None = None
    legacy_continuation: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.incident_id or not str(self.incident_id).strip():
            raise RecoveryRequestError("incident_id must be non-empty")
        if not self.segments:
            raise RecoveryRequestError("recovery request requires at least one segment")
        if self.strategy not in VALID_STRATEGIES:
            raise RecoveryRequestError(f"Unknown recovery strategy: {self.strategy}")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RecoveryRequest":
        raw_segments = payload.get("segments", [])
        if not isinstance(raw_segments, list) or not raw_segments:
            raise RecoveryRequestError("payload.segments must be a non-empty list")
        segments: list[SegmentInput] = []
        for idx, raw_seg in enumerate(raw_segments):
            if not isinstance(raw_seg, Mapping):
                raise RecoveryRequestError(f"segments[{idx}] must be an object")
            seg_id = str(raw_seg.get("segment_id", "")).strip()
            if not seg_id:
                raise RecoveryRequestError(f"segments[{idx}].segment_id is required")
            records = raw_seg.get("records", [])
            if not isinstance(records, list):
                raise RecoveryRequestError(f"segments[{idx}].records must be a list")
            window = None
            if raw_seg.get("window_start_ms") is not None and raw_seg.get("window_end_ms") is not None:
                window = WindowBounds(
                    window_start_ms=int(raw_seg["window_start_ms"]),
                    window_end_ms=int(raw_seg["window_end_ms"]),
                    late_grace_ms=int(raw_seg.get("late_grace_ms", 5000)),
                    strict_future=bool(raw_seg.get("strict_future", True)),
                )
            elif isinstance(raw_seg.get("window"), Mapping):
                w = raw_seg["window"]
                window = WindowBounds(
                    window_start_ms=int(w["window_start_ms"]),
                    window_end_ms=int(w["window_end_ms"]),
                    late_grace_ms=int(w.get("late_grace_ms", 0)),
                    strict_future=bool(w.get("strict_future", True)),
                )
            segments.append(
                SegmentInput(
                    segment_id=seg_id,
                    records=tuple(records),
                    window=window,
                    role=str(raw_seg.get("role", "auto")),
                    source_batch_id=raw_seg.get("source_batch_id") or None,
                    source_idempotency_key=raw_seg.get("source_idempotency_key") or None,
                )
            )
        policy = None
        if isinstance(payload.get("policy"), Mapping):
            pol_raw = dict(payload["policy"])
            policy_fields = {f.name for f in dataclasses.fields(DistillPolicySnapshot)}
            policy = DistillPolicySnapshot(
                **{k: v for k, v in pol_raw.items() if k in policy_fields}
            )
        config = RecoveryConfig.from_dict(payload.get("config")) if payload.get("config") else None
        return cls(
            incident_id=str(payload.get("incident_id", "")).strip(),
            segments=tuple(segments),
            strategy=str(payload.get("strategy", STRATEGY_AUTO)),
            reference_segment_id=(str(payload["reference_segment_id"]) if payload.get("reference_segment_id") else None),
            config=config,
            policy=policy,
            base_weights=(tuple(float(x) for x in payload["base_weights"]) if payload.get("base_weights") else None),
            base_bias=(float(payload["base_bias"]) if payload.get("base_bias") is not None else None),
            base_step_count=(int(payload["base_step_count"]) if payload.get("base_step_count") is not None else None),
            legacy_continuation=dict(payload.get("legacy_continuation") or {}),
        )


@dataclass(frozen=True)
class SegmentAssessment:
    segment_id: str
    ordinal: int
    role_hint: str
    source_batch_id: str | None
    source_idempotency_key: str | None
    health: str
    decision: str
    reasons: tuple[str, ...]
    record_count: int
    accepted_count: int
    valid_count: int
    sentinel_count: int
    rejected_late: int
    drift_bias_residual_pct: float | None
    drift_trend_pct_per_hour: float | None
    drift_trend_total_pct: float | None
    comparability_distance: float | None
    fingerprint: dict[str, float]
    payload_digest: str
    ledger_frozen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryPlan:
    incident_id: str
    request_digest: str
    requested_strategy: str
    strategy: str
    rationale: tuple[str, ...]
    reference_segment_id: str
    assessments: tuple[SegmentAssessment, ...]
    admitted_segment_ids: tuple[str, ...]
    isolated_segment_ids: tuple[str, ...]
    reference_segment_ids: tuple[str, ...]
    config: RecoveryConfig

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["config"] = self.config.to_dict()
        return data


@dataclass(frozen=True)
class RecoveredModel:
    rule_version: str
    base_revision: int
    base_weights: tuple[float, ...]
    base_bias: float
    base_step_count: int
    weights: tuple[float, ...]
    bias: float
    step_count: int
    grad_l2_norm: float
    clipped: bool
    equivalence_delta: float
    cross_topology_delta: float
    equivalence_passed: bool
    topology: str
    tree_depth: int
    tree_digest: str
    accounting_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrayWarning:
    warning_id: str
    incident_id: str
    segment_id: str
    sample_id: str
    tray_index: int
    shard_id: str
    event_ts_ms: int
    risk_score: float
    level: str
    basis: str
    features: tuple[float, float, float]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShiftWarningSummary:
    segment_id: str
    source_batch_id: str | None
    total_samples: int
    scored_samples: int
    sensor_fault_samples: int
    level_counts: dict[str, int]
    max_risk: float
    mean_risk: float
    shift_status: str
    trigger_reasons: tuple[str, ...]
    warning_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WarningReport:
    incident_id: str
    basis_label: str
    rule_version: str
    model_digest: str
    warnings: tuple[TrayWarning, ...]
    shift_summaries: tuple[ShiftWarningSummary, ...]
    level_counts: dict[str, int]
    report_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VoucherReplayEvidence:
    segment_id: str
    batch_id: str | None
    idempotency_key: str
    original_revision: int | None
    original_status: str | None
    action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryLedgerReceipt:
    committed: bool
    deduplicated: bool
    revision: int
    recovery_batch_id: str
    idempotency_key: str
    rule_version: str
    weights: tuple[float, ...]
    bias: float
    step_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PerformanceBudget:
    items: int
    baseline_elapsed_ms: float
    recovery_elapsed_ms: float
    time_ratio: float
    baseline_peak_kb: float
    recovery_peak_kb: float
    memory_ratio: float
    within_two_x: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryReport:
    incident_id: str
    deduplicated: bool
    request_digest: str
    created_at_ms: int
    plan: RecoveryPlan
    model: RecoveredModel
    ledger_receipt: RecoveryLedgerReceipt
    warnings: WarningReport
    old_voucher_replays: tuple[VoucherReplayEvidence, ...]
    legacy_continuation: dict[str, Any] = field(default_factory=dict)
    performance: PerformanceBudget | None = None
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def digest_request(request: RecoveryRequest) -> str:
    """Canonical SHA-256 over the recovery intent (independent of dict order)."""
    payload = {
        "incident_id": request.incident_id,
        "strategy": request.strategy,
        "reference_segment_id": request.reference_segment_id,
        "policy": None if request.policy is None else request.policy.to_dict(),
        "base_weights": None if request.base_weights is None else list(request.base_weights),
        "base_bias": request.base_bias,
        "base_step_count": request.base_step_count,
        "config": (request.config or RecoveryConfig()).to_dict(),
        "segments": [
            {
                "segment_id": s.segment_id,
                "role": s.role,
                "source_batch_id": s.source_batch_id,
                "source_idempotency_key": s.source_idempotency_key,
                "window": None if s.window is None else asdict(s.window),
                "records": list(s.records),
            }
            for s in request.segments
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    import hashlib

    return hashlib.sha256(raw).hexdigest()


def hydrate_dataclass(cls: type, data: Any) -> Any:
    """Reconstruct frozen dataclasses (including tuple/nested fields) from dict JSON."""
    if dataclasses.is_dataclass(cls) and isinstance(data, dict):
        hints = get_type_hints(cls)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name not in data:
                continue
            kwargs[f.name] = hydrate_dataclass(hints.get(f.name, Any), data[f.name])
        return cls(**kwargs)  # type: ignore[call-arg]
    origin = get_origin(cls)
    if origin in (tuple, tuple[Any, ...]):
        args = get_args(cls)
        item_cls = args[0] if args else Any
        return tuple(hydrate_dataclass(item_cls, v) for v in data)
    if origin in (list,):
        args = get_args(cls)
        item_cls = args[0] if args else Any
        return [hydrate_dataclass(item_cls, v) for v in data]
    if origin in (dict,):
        return dict(data)
    return data
