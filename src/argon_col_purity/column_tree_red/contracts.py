from __future__ import annotations

from dataclasses import dataclass


class TreeReductionError(ValueError):
    """Raised when tree reduction receives mismatched versions or invalid leaves."""


@dataclass(frozen=True)
class TrayGradLeaf:
    canonical_key: tuple[str, int, int, str]
    shard_id: str
    grad_vec: tuple[float, float, float]
    bias_grad: float
    loss_contrib: float
    weight: float
    prediction: float


@dataclass(frozen=True)
class TreeNodeTuple:
    grad_dec: tuple[str, str, str]
    bias_dec: str
    loss_dec: str
    weight_dec: str


@dataclass(frozen=True)
class TreeReductionResult:
    rule_version: str
    base_revision: int
    leaf_count: int
    tree_depth: int
    sum_grad_dec: tuple[str, str, str]
    sum_bias_dec: str
    sum_loss_dec: str
    sum_weight_dec: str
    grad_floats: tuple[float, float, float]
    bias_grad_float: float
    loss_float: float
    weight_float: float
    tree_digest: str
