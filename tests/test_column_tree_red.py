import random
import unittest

from argon_col_purity.asu_ckpt_wal import DistillPolicySnapshot
from argon_col_purity.column_tree_red import (
    TrayGradLeaf,
    TreeReductionError,
    balanced_tree_reduce,
    build_grad_leaves,
    merge_shard_leaf_groups,
    reduce_norm_batch,
)
from argon_col_purity.distill_mask_norm import ColumnMomentStats, MaskedNormBatch, NormalizedTrayVector


class TestColumnTreeRed(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DistillPolicySnapshot(rule_version="v1")

    def _make_vectors(self, n: int) -> list[NormalizedTrayVector]:
        return [
            NormalizedTrayVector(
                sample_id=f"s-{i:03d}",
                tray_index=(i % 30) + 1,
                shard_id=f"seg-{i % 3}",
                event_ts_ms=10_000 + i,
                canonical_key=(f"s-{i:03d}", (i % 30) + 1, 10_000 + i, f"seg-{i % 3}"),
                features=((i - 3) * 0.25, (2 - i) * 0.15, 0.1 * i),
                target=float(i % 2),
                mask_weight=1.0 + (i % 2) * 0.5,
                is_active=True,
            )
            for i in range(n)
        ]

    def test_balanced_tree_reduction_is_permutation_invariant(self) -> None:
        vecs = self._make_vectors(13)
        leaves_a = build_grad_leaves(vecs, (0.2, -0.3, 0.1), 0.0, self.policy)
        shuffled = list(leaves_a)
        random.Random(9).shuffle(shuffled)
        res_a = balanced_tree_reduce(leaves_a, "v1", 0)
        res_b = balanced_tree_reduce(shuffled, "v1", 0)
        self.assertEqual(res_a.sum_grad_dec, res_b.sum_grad_dec)
        self.assertEqual(res_a.tree_digest, res_b.tree_digest)
        self.assertEqual(res_a.tree_depth, 4)

    def test_sharded_leaf_merge_matches_unified_tree_reduction(self) -> None:
        vecs = self._make_vectors(11)
        leaves = build_grad_leaves(vecs, (0.25, -0.4, 0.15), -0.05, self.policy)
        unified = balanced_tree_reduce(leaves, "v1", 2)
        shards: dict[str, list[TrayGradLeaf]] = {}
        for leaf in leaves:
            shards.setdefault(leaf.shard_id, []).append(leaf)
        merged = merge_shard_leaf_groups(list(shards.values()), "v1", 2)
        self.assertEqual(unified.sum_grad_dec, merged.sum_grad_dec)
        self.assertEqual(unified.sum_bias_dec, merged.sum_bias_dec)
        self.assertEqual(unified.tree_digest, merged.tree_digest)

    def test_high_precision_tree_resists_large_offset_cancellation(self) -> None:
        leaves = [
            TrayGradLeaf(("a", 1, 1, "s0"), "s0", (1e15, 0.0, 0.0), 0.0, 0.1, 1.0, 0.5),
            TrayGradLeaf(("b", 2, 2, "s0"), "s0", (1.25, 0.0, 0.0), 0.0, 0.1, 1.0, 0.5),
            TrayGradLeaf(("c", 3, 3, "s0"), "s0", (-1e15, 0.0, 0.0), 0.0, 0.1, 1.0, 0.5),
        ]
        res = balanced_tree_reduce(leaves, "v1", 0)
        self.assertAlmostEqual(res.grad_floats[0], 1.25, places=12)

    def test_inactive_and_zero_weight_vectors_excluded_from_leaves(self) -> None:
        vecs = self._make_vectors(3) + [
            NormalizedTrayVector("pad", -1, "__pad__", 0, ("pad", -1, 0, "__pad__"), (99.0, 99.0, 99.0), 1.0, 0.0, False, "PADDING_SLOT"),
            NormalizedTrayVector("sent", 5, "s0", 0, ("sent", 5, 0, "s0"), (50.0, 50.0, 50.0), 1.0, 0.0, False, "DP_TRANSMITTER_SENTINEL"),
        ]
        leaves = build_grad_leaves(vecs, (0.2, -0.3, 0.1), 0.0, self.policy)
        self.assertEqual(len(leaves), 3)

    def test_empty_leaves_produce_zero_reduction(self) -> None:
        res = balanced_tree_reduce([], "v1", 0)
        self.assertEqual(res.leaf_count, 0)
        self.assertEqual(res.grad_floats, (0.0, 0.0, 0.0))
        self.assertEqual(res.weight_float, 0.0)

    def test_reduce_norm_batch_rejects_mismatched_policy_version(self) -> None:
        moments = ColumnMomentStats("v-old", 0, 0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        nb = MaskedNormBatch("b1", 0, "v-old", 0, (), moments, ())
        with self.assertRaises(TreeReductionError):
            reduce_norm_batch(nb, (0.1, 0.2, 0.3), 0.0, self.policy)


if __name__ == "__main__":
    unittest.main()
