from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ParityModeSnapshot:
    mode: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    tree_digest: str
    max_abs_diff: float


@dataclass(frozen=True)
class FiveWayParityReport:
    passed: bool
    rule_version: str
    sample_count: int
    max_weight_diff: float
    max_bias_diff: float
    modes: tuple[ParityModeSnapshot, ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for m in data["modes"]:
            m["weights"] = list(m["weights"])
        return data


@dataclass(frozen=True)
class LinearBenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    scaling_ratio_4x: float
    is_linear_ok: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayCase:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    passed: bool
    cases: tuple[FaultReplayCase, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
