import unittest

from argon_col_purity.argon_grad_step import (
    AccumulatorVersionError,
    GradientAccumulator,
    clip_gradient_vector,
    safe_l2_norm,
)
from argon_col_purity.asu_ckpt_wal import DistillPolicySnapshot
from argon_col_purity.column_tree_red import TrayGradLeaf, balanced_tree_reduce


class TestArgonGradStep(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DistillPolicySnapshot(
            rule_version="v1",
            learning_rate=0.1,
            decay_rate=0.5,
            clip_norm=2.0,
        )

    def _make_leaves(self, n: int) -> list[TrayGradLeaf]:
        return [
            TrayGradLeaf(
                canonical_key=(f"k-{i:02d}", i + 1, 1000 + i, "s0"),
                shard_id="s0",
                grad_vec=(0.3 * (i + 1), -0.2 * (i + 1), 0.1 * (i + 1)),
                bias_grad=0.05 * (i + 1),
                loss_contrib=0.4,
                weight=1.0 + 0.25 * (i % 3),
                prediction=0.6,
            )
            for i in range(n)
        ]

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        leaves = self._make_leaves(7)
        full_acc = GradientAccumulator("v1", 0)
        full_acc.accumulate(balanced_tree_reduce(leaves, "v1", 0))
        full_step = full_acc.finalize_step((0.2, -0.3, 0.1), 0.0, 0, self.policy)

        micro_acc = GradientAccumulator("v1", 0)
        for chunk in (leaves[:2], leaves[2:5], leaves[5:]):
            micro_acc.accumulate(balanced_tree_reduce(chunk, "v1", 0))
        micro_step = micro_acc.finalize_step((0.2, -0.3, 0.1), 0.0, 0, self.policy)

        self.assertEqual(full_step.next_weights, micro_step.next_weights)
        self.assertEqual(full_step.next_bias, micro_step.next_bias)

    def test_empty_or_all_padding_buffer_produces_noop_step(self) -> None:
        acc = GradientAccumulator("v1", 0)
        acc.accumulate(balanced_tree_reduce([], "v1", 0))
        step = acc.finalize_step((0.25, -0.4, 0.15), -0.05, 3, self.policy)
        self.assertTrue(step.is_noop)
        self.assertFalse(step.applied)
        self.assertEqual(step.next_weights, (0.25, -0.4, 0.15))
        self.assertEqual(step.next_step_count, 3)

    def test_safe_l2_norm_resists_extreme_scale_overflow(self) -> None:
        huge = (3e200, 4e200, 0.0)
        norm = safe_l2_norm(huge)
        self.assertAlmostEqual(norm / 1e200, 5.0, places=9)

    def test_norm_clipping_bounds_step_magnitude(self) -> None:
        clipped_g, clipped_b, was_clipped, raw_norm = clip_gradient_vector((6.0, 8.0, 0.0), 0.0, clip_norm=2.0)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 10.0, places=9)
        self.assertAlmostEqual(safe_l2_norm((*clipped_g, clipped_b)), 2.0, places=9)

    def test_versioned_decay_reduces_effective_lr_with_step_count(self) -> None:
        leaves = self._make_leaves(2)
        acc0 = GradientAccumulator("v1", 0)
        acc0.accumulate(balanced_tree_reduce(leaves, "v1", 0))
        s0 = acc0.finalize_step((0.2, -0.3, 0.1), 0.0, 0, self.policy)
        s2 = acc0.finalize_step((0.2, -0.3, 0.1), 0.0, 2, self.policy)
        self.assertAlmostEqual(s0.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(s2.effective_lr, 0.05, places=12)

    def test_stale_reduction_version_rejected_by_accumulator(self) -> None:
        acc = GradientAccumulator("v2", 1)
        red = balanced_tree_reduce(self._make_leaves(2), "v1", 1)
        with self.assertRaises(AccumulatorVersionError):
            acc.accumulate(red)


if __name__ == "__main__":
    unittest.main()
