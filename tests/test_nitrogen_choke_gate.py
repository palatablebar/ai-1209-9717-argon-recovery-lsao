import unittest

from argon_col_purity.argon_grad_step import WeightStepResult
from argon_col_purity.asu_ckpt_wal import DistillPolicySnapshot, LedgerStateView
from argon_col_purity.distill_mask_norm import NormalizedTrayVector
from argon_col_purity.nitrogen_choke_gate import (
    ArbitedBatchPlan,
    arbitrate_commit,
    screen_choke_anomalies,
)


class TestNitrogenChokeGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DistillPolicySnapshot(
            rule_version="v1",
            tail_z_threshold=2.5,
            outlier_z_limit=6.0,
            choke_purity_floor=88.0,
            tail_damp_factor=0.35,
            parity_tolerance=1e-10,
        )
        self.state = LedgerStateView(
            revision=1,
            active_policy=self.policy,
            weights=(0.2, -0.4, 0.1),
            bias=-0.05,
            step_count=1,
            frozen_batches=(),
            commit_count=1,
        )
        self.step = WeightStepResult(
            applied=True,
            is_noop=False,
            rule_version="v1",
            base_revision=1,
            prev_weights=(0.2, -0.4, 0.1),
            next_weights=(0.19, -0.39, 0.11),
            prev_bias=-0.05,
            next_bias=-0.04,
            next_step_count=2,
            effective_lr=0.05,
            clipped=False,
            grad_l2_norm=0.2,
            effective_samples=3,
            mean_loss=0.4,
            step_digest="dig",
        )

    def test_outlier_tray_quarantined_while_high_load_tail_downweighted(self) -> None:
        vectors = (
            NormalizedTrayVector("normal", 1, "s0", 1000, ("normal", 1, 1000, "s0"), (0.5, -0.4, 0.2), 0.0, 1.0, True, None, 95.5, 18.2),
            NormalizedTrayVector("tail-choke", 2, "s0", 1001, ("tail-choke", 2, 1001, "s0"), (3.2, -2.0, 1.5), 1.0, 1.0, True, None, 86.5, 23.0),
            NormalizedTrayVector("extreme-spike", 3, "s0", 1002, ("extreme-spike", 3, 1002, "s0"), (8.5, 0.0, 0.0), 1.0, 1.0, True, None, 90.0, 99.0),
        )
        plan = screen_choke_anomalies(vectors, self.policy)
        self.assertEqual(plan.retained_ids, ("normal",))
        self.assertEqual(plan.downweighted_ids, ("tail-choke",))
        self.assertEqual(plan.quarantined_ids, ("extreme-spike",))
        self.assertAlmostEqual(plan.vectors[1].mask_weight, 0.35, places=9)
        self.assertFalse(plan.vectors[2].is_active)
        self.assertEqual(plan.vectors[2].mask_weight, 0.0)

    def test_stale_rule_version_blocks_commit_and_preserves_weights(self) -> None:
        stale_step = WeightStepResult(**{**self.step.__dict__, "rule_version": "v0"})
        plan = ArbitedBatchPlan((), (), (), ("normal",), ())
        verdict = arbitrate_commit(stale_step, self.state, 0.0, plan, "b1", False)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.verdict_code, "STALE_RULE_VERSION")

    def test_stale_base_revision_blocks_commit(self) -> None:
        stale_step = WeightStepResult(**{**self.step.__dict__, "base_revision": 0})
        plan = ArbitedBatchPlan((), (), (), ("normal",), ())
        verdict = arbitrate_commit(stale_step, self.state, 0.0, plan, "b1", False)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.verdict_code, "STALE_BASE_REVISION")

    def test_parity_tolerance_exceeded_blocks_commit(self) -> None:
        plan = ArbitedBatchPlan((), (), (), ("normal",), ())
        verdict = arbitrate_commit(self.step, self.state, 1e-6, plan, "b1", False)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.verdict_code, "PARITY_TOLERANCE_EXCEEDED")

    def test_frozen_batch_blocked_by_gate(self) -> None:
        plan = ArbitedBatchPlan((), (), (), ("normal",), ())
        verdict = arbitrate_commit(self.step, self.state, 0.0, plan, "b-frozen", is_frozen=True)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.verdict_code, "BATCH_FROZEN_STALE")

    def test_all_samples_quarantined_blocks_noop_commit(self) -> None:
        noop_step = WeightStepResult(**{**self.step.__dict__, "applied": False, "is_noop": True, "effective_samples": 0})
        plan = ArbitedBatchPlan((), ("bad-1",), (), (), ())
        verdict = arbitrate_commit(noop_step, self.state, 0.0, plan, "b-all-bad", False)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.verdict_code, "ALL_SAMPLES_QUARANTINED")


if __name__ == "__main__":
    unittest.main()
