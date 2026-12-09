from __future__ import annotations

import hashlib
import math
from decimal import Context, Decimal
from typing import Sequence

from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.distill_mask_norm.contracts import MaskedNormBatch, NormalizedTrayVector

from .contracts import (
    TrayGradLeaf,
    TreeReductionError,
    TreeReductionResult,
)

_TREE_CTX = Context(prec=34)


def _dec(val: float) -> Decimal:
    return _TREE_CTX.create_decimal(repr(float(val)))


def _sigmoid_stable(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def build_grad_leaves(
    vectors: Sequence[NormalizedTrayVector],
    weights: tuple[float, ...],
    bias: float,
    policy: DistillPolicySnapshot,
) -> tuple[TrayGradLeaf, ...]:
    """Compute weighted logistic-risk gradient leaves for active masked tray vectors."""
    if len(weights) != 3:
        raise TreeReductionError(f"Expected 3 model weights, got {len(weights)}")

    leaves: list[TrayGradLeaf] = []
    w0, w1, w2 = float(weights[0]), float(weights[1]), float(weights[2])
    b_val = float(bias)

    for vec in vectors:
        if not vec.is_active or vec.mask_weight <= 0.0:
            continue
        f0, f1, f2 = vec.features
        logit = w0 * f0 + w1 * f1 + w2 * f2 + b_val
        pred = _sigmoid_stable(logit)
        err = pred - vec.target
        # Binary cross-entropy contribution stabilized away from 0/1 bounds
        p_clamped = min(max(pred, 1e-12), 1.0 - 1e-12)
        loss = -(vec.target * math.log(p_clamped) + (1.0 - vec.target) * math.log(1.0 - p_clamped))
        leaves.append(
            TrayGradLeaf(
                canonical_key=vec.canonical_key,
                shard_id=vec.shard_id,
                grad_vec=(err * f0, err * f1, err * f2),
                bias_grad=err,
                loss_contrib=loss,
                weight=vec.mask_weight,
                prediction=pred,
            )
        )
    leaves.sort(key=lambda leaf: leaf.canonical_key)
    return tuple(leaves)


def _leaf_to_decimal_node(leaf: TrayGradLeaf) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    w_d = _dec(leaf.weight)
    g0 = _TREE_CTX.multiply(w_d, _dec(leaf.grad_vec[0]))
    g1 = _TREE_CTX.multiply(w_d, _dec(leaf.grad_vec[1]))
    g2 = _TREE_CTX.multiply(w_d, _dec(leaf.grad_vec[2]))
    gb = _TREE_CTX.multiply(w_d, _dec(leaf.bias_grad))
    ls = _TREE_CTX.multiply(w_d, _dec(leaf.loss_contrib))
    return (g0, g1, g2, gb, ls, w_d)


def _combine_pair(
    left: tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal],
    right: tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal],
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    return (
        _TREE_CTX.add(left[0], right[0]),
        _TREE_CTX.add(left[1], right[1]),
        _TREE_CTX.add(left[2], right[2]),
        _TREE_CTX.add(left[3], right[3]),
        _TREE_CTX.add(left[4], right[4]),
        _TREE_CTX.add(left[5], right[5]),
    )


def balanced_tree_reduce(
    leaves: Sequence[TrayGradLeaf],
    rule_version: str,
    base_revision: int,
) -> TreeReductionResult:
    """Reduce sorted leaves via iterative balanced binary-tree pairwise combination."""
    if not leaves:
        empty_digest = hashlib.sha256(f"{rule_version}:{base_revision}:empty".encode("utf-8")).hexdigest()
        return TreeReductionResult(
            rule_version=rule_version,
            base_revision=base_revision,
            leaf_count=0,
            tree_depth=0,
            sum_grad_dec=("0", "0", "0"),
            sum_bias_dec="0",
            sum_loss_dec="0",
            sum_weight_dec="0",
            grad_floats=(0.0, 0.0, 0.0),
            bias_grad_float=0.0,
            loss_float=0.0,
            weight_float=0.0,
            tree_digest=empty_digest,
        )

    sorted_leaves = sorted(leaves, key=lambda leaf: leaf.canonical_key)
    level_nodes = [_leaf_to_decimal_node(leaf) for leaf in sorted_leaves]
    depth = 0
    while len(level_nodes) > 1:
        next_level: list[tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]] = []
        n = len(level_nodes)
        for idx in range(0, n - 1, 2):
            next_level.append(_combine_pair(level_nodes[idx], level_nodes[idx + 1]))
        if n % 2 == 1:
            next_level.append(level_nodes[-1])
        level_nodes = next_level
        depth += 1

    root = level_nodes[0]
    sum_grad_dec = (str(root[0]), str(root[1]), str(root[2]))
    sum_bias_dec = str(root[3])
    sum_loss_dec = str(root[4])
    sum_weight_dec = str(root[5])

    digest_input = "|".join(
        [
            rule_version,
            str(base_revision),
            str(len(sorted_leaves)),
            *sum_grad_dec,
            sum_bias_dec,
            sum_weight_dec,
            *[":".join(map(str, leaf.canonical_key)) for leaf in sorted_leaves],
        ]
    )
    tree_digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()

    return TreeReductionResult(
        rule_version=rule_version,
        base_revision=base_revision,
        leaf_count=len(sorted_leaves),
        tree_depth=depth,
        sum_grad_dec=sum_grad_dec,
        sum_bias_dec=sum_bias_dec,
        sum_loss_dec=sum_loss_dec,
        sum_weight_dec=sum_weight_dec,
        grad_floats=(float(root[0]), float(root[1]), float(root[2])),
        bias_grad_float=float(root[3]),
        loss_float=float(root[4]),
        weight_float=float(root[5]),
        tree_digest=tree_digest,
    )


def merge_shard_leaf_groups(
    shard_groups: Sequence[Sequence[TrayGradLeaf]],
    rule_version: str,
    base_revision: int,
) -> TreeReductionResult:
    """Merge independent shard leaf groups into a single canonical balanced binary tree."""
    merged: list[TrayGradLeaf] = []
    for group in shard_groups:
        merged.extend(group)
    return balanced_tree_reduce(merged, rule_version=rule_version, base_revision=base_revision)


def reduce_norm_batch(
    norm_batch: MaskedNormBatch,
    weights: tuple[float, ...],
    bias: float,
    policy: DistillPolicySnapshot,
) -> TreeReductionResult:
    """Convenience facade: validate version and run balanced tree reduction on a masked norm batch."""
    if norm_batch.rule_version != policy.rule_version:
        raise TreeReductionError(
            f"Normalized batch rule_version={norm_batch.rule_version} != policy={policy.rule_version}"
        )
    leaves = build_grad_leaves(norm_batch.vectors, weights, bias, policy)
    return balanced_tree_reduce(leaves, rule_version=policy.rule_version, base_revision=norm_batch.base_revision)
