from __future__ import annotations

import hashlib
import math
from decimal import Context, Decimal
from typing import Sequence

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.column_tree_red.contracts import TreeReductionResult

from .contracts import (
    AccumBufferSnapshot,
    AccumulatorVersionError,
    WeightStepResult,
)

_STEP_CTX = Context(prec=34)


def safe_l2_norm(vec: Sequence[float]) -> float:
    """Compute L2 norm with dynamic max-abs scaling to avoid overflow or underflow."""
    if not vec:
        return 0.0
    abs_vals = [abs(float(x)) for x in vec]
    max_abs = max(abs_vals)
    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        return float("inf")
    sq_sum = 0.0
    for val in abs_vals:
        scaled = val / max_abs
        sq_sum += scaled * scaled
    return max_abs * math.sqrt(sq_sum)


def clip_gradient_vector(
    grad_vec: Sequence[float],
    bias_grad: float,
    clip_norm: float,
) -> tuple[tuple[float, ...], float, bool, float]:
    """Clip joint (grad_vec, bias_grad) by L2 norm when exceeding clip_norm."""
    full_vec = [*grad_vec, float(bias_grad)]
    norm = safe_l2_norm(full_vec)
    if clip_norm > 0.0 and norm > clip_norm and math.isfinite(norm):
        scale = clip_norm / norm
        clipped_g = tuple(float(x) * scale for x in grad_vec)
        clipped_b = float(bias_grad) * scale
        return clipped_g, clipped_b, True, norm
    return tuple(float(x) for x in grad_vec), float(bias_grad), False, norm


class GradientAccumulator:
    """Version-bound micro-batch gradient accumulator with single-shot normalization."""

    def __init__(self, rule_version: str, base_revision: int) -> None:
        self.rule_version = rule_version
        self.base_revision = int(base_revision)
        self._grad_dec: list[Decimal] = [Decimal(0), Decimal(0), Decimal(0)]
        self._bias_dec: Decimal = Decimal(0)
        self._loss_dec: Decimal = Decimal(0)
        self._weight_dec: Decimal = Decimal(0)
        self._effective_samples: int = 0
        self._micro_steps: int = 0
        self._digests: list[str] = []

    def reset(self, rule_version: str, base_revision: int) -> None:
        self.rule_version = rule_version
        self.base_revision = int(base_revision)
        self._grad_dec = [Decimal(0), Decimal(0), Decimal(0)]
        self._bias_dec = Decimal(0)
        self._loss_dec = Decimal(0)
        self._weight_dec = Decimal(0)
        self._effective_samples = 0
        self._micro_steps = 0
        self._digests = []

    def accumulate(self, reduction: TreeReductionResult) -> AccumBufferSnapshot:
        """Accumulate unnormalized weighted gradients from a tree reduction result."""
        if reduction.rule_version != self.rule_version:
            raise AccumulatorVersionError(
                f"Reduction rule_version={reduction.rule_version} mismatches accumulator={self.rule_version}"
            )
        if reduction.base_revision != self.base_revision:
            raise AccumulatorVersionError(
                f"Reduction base_revision={reduction.base_revision} mismatches accumulator={self.base_revision}"
            )
        self._micro_steps += 1
        if reduction.leaf_count == 0:
            return self.snapshot()

        for idx in range(3):
            term = _STEP_CTX.create_decimal(reduction.sum_grad_dec[idx])
            self._grad_dec[idx] = _STEP_CTX.add(self._grad_dec[idx], term)
        self._bias_dec = _STEP_CTX.add(self._bias_dec, _STEP_CTX.create_decimal(reduction.sum_bias_dec))
        self._loss_dec = _STEP_CTX.add(self._loss_dec, _STEP_CTX.create_decimal(reduction.sum_loss_dec))
        self._weight_dec = _STEP_CTX.add(self._weight_dec, _STEP_CTX.create_decimal(reduction.sum_weight_dec))
        self._effective_samples += reduction.leaf_count
        self._digests.append(reduction.tree_digest)
        return self.snapshot()

    def snapshot(self) -> AccumBufferSnapshot:
        return AccumBufferSnapshot(
            rule_version=self.rule_version,
            base_revision=self.base_revision,
            effective_samples=self._effective_samples,
            micro_steps=self._micro_steps,
            accum_weight=float(self._weight_dec),
            accum_grad=(float(self._grad_dec[0]), float(self._grad_dec[1]), float(self._grad_dec[2])),
            accum_bias_grad=float(self._bias_dec),
        )

    def finalize_step(
        self,
        prev_weights: tuple[float, ...],
        prev_bias: float,
        prev_step_count: int,
        policy: DistillPolicySnapshot,
    ) -> WeightStepResult:
        """Perform single-shot weight normalization, clipping, and decayed step update."""
        if policy.rule_version != self.rule_version:
            raise AccumulatorVersionError(
                f"Policy rule_version={policy.rule_version} mismatches accumulator={self.rule_version}"
            )
        if len(prev_weights) != 3:
            raise ValueError(f"Expected 3 weights, got {len(prev_weights)}")

        if self._effective_samples == 0 or self._weight_dec <= Decimal(0):
            noop_digest = hashlib.sha256(
                f"noop:{self.rule_version}:{self.base_revision}:{prev_step_count}".encode("utf-8")
            ).hexdigest()
            return WeightStepResult(
                applied=False,
                is_noop=True,
                rule_version=self.rule_version,
                base_revision=self.base_revision,
                prev_weights=prev_weights,
                next_weights=prev_weights,
                prev_bias=float(prev_bias),
                next_bias=float(prev_bias),
                next_step_count=int(prev_step_count),
                effective_lr=0.0,
                clipped=False,
                grad_l2_norm=0.0,
                effective_samples=0,
                mean_loss=0.0,
                step_digest=noop_digest,
            )

        mean_g = tuple(float(_STEP_CTX.divide(self._grad_dec[idx], self._weight_dec)) for idx in range(3))
        mean_b = float(_STEP_CTX.divide(self._bias_dec, self._weight_dec))
        mean_loss = float(_STEP_CTX.divide(self._loss_dec, self._weight_dec))

        clipped_g, clipped_b, was_clipped, raw_norm = clip_gradient_vector(mean_g, mean_b, policy.clip_norm)
        eff_lr = policy.learning_rate / (1.0 + policy.decay_rate * max(0, int(prev_step_count)))
        next_weights = tuple(float(prev_weights[i]) - eff_lr * clipped_g[i] for i in range(3))
        next_bias = float(prev_bias) - eff_lr * clipped_b
        next_step = int(prev_step_count) + 1

        step_payload = "|".join(
            [
                self.rule_version,
                str(self.base_revision),
                str(next_step),
                *[f"{w:.15g}" for w in next_weights],
                f"{next_bias:.15g}",
            ]
        )
        step_digest = hashlib.sha256(step_payload.encode("utf-8")).hexdigest()
        return WeightStepResult(
            applied=True,
            is_noop=False,
            rule_version=self.rule_version,
            base_revision=self.base_revision,
            prev_weights=prev_weights,
            next_weights=next_weights,
            prev_bias=float(prev_bias),
            next_bias=next_bias,
            next_step_count=next_step,
            effective_lr=eff_lr,
            clipped=was_clipped,
            grad_l2_norm=raw_norm,
            effective_samples=self._effective_samples,
            mean_loss=mean_loss,
            step_digest=step_digest,
        )
