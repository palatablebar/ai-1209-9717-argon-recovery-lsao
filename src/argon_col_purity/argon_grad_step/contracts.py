from __future__ import annotations

from dataclasses import dataclass


class AccumulatorVersionError(ValueError):
    """Raised when a reduction result mismatches the accumulator rule version or revision."""


@dataclass(frozen=True)
class AccumBufferSnapshot:
    rule_version: str
    base_revision: int
    effective_samples: int
    micro_steps: int
    accum_weight: float
    accum_grad: tuple[float, float, float]
    accum_bias_grad: float


@dataclass(frozen=True)
class WeightStepResult:
    applied: bool
    is_noop: bool
    rule_version: str
    base_revision: int
    prev_weights: tuple[float, ...]
    next_weights: tuple[float, ...]
    prev_bias: float
    next_bias: float
    next_step_count: int
    effective_lr: float
    clipped: bool
    grad_l2_norm: float
    effective_samples: int
    mean_loss: float
    step_digest: str
