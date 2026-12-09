from __future__ import annotations

from dataclasses import dataclass


class IntakeValidationError(ValueError):
    """Raised when incoming argon column tray records fail schema checks."""


class WindowBoundaryError(IntakeValidationError):
    """Raised when a sample timestamp leaks past the window upper boundary."""


@dataclass(frozen=True)
class WindowBounds:
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 0
    strict_future: bool = True

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise IntakeValidationError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise IntakeValidationError("late_grace_ms must be >= 0")


@dataclass(frozen=True)
class TrayTelemetrySample:
    sample_id: str
    tray_index: int
    shard_id: str
    event_ts_ms: int
    tray_dp_kpa: float
    argon_purity_pct: float
    vapor_load_ratio: float
    choke_label: float
    sample_weight: float = 1.0
    is_padding: bool = False
    is_late: bool = False
    seq_hint: int = 0

    def canonical_key(self) -> tuple[str, int, int, str]:
        return (self.sample_id, self.tray_index, self.event_ts_ms, self.shard_id)


@dataclass(frozen=True)
class TrayMicroBatch:
    batch_id: str
    chunk_index: int
    rule_version: str
    window: WindowBounds
    samples: tuple[TrayTelemetrySample, ...]
    valid_slot_count: int
    padding_slot_count: int
    late_count: int


@dataclass(frozen=True)
class IntakeEnvelope:
    batch_id: str
    rule_version: str
    window: WindowBounds
    micro_batches: tuple[TrayMicroBatch, ...]
    total_valid: int
    total_padding: int
    rejected_late: int
    payload_digest: str
