import math
import unittest

from argon_col_purity.asu_ckpt_wal import DistillPolicySnapshot
from argon_col_purity.cryo_tray_intake import TrayMicroBatch, TrayTelemetrySample, WindowBounds
from argon_col_purity.distill_mask_norm import (
    NormPolicyMismatchError,
    compute_shifted_moments,
    normalize_micro_batch,
)


class TestDistillMaskNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DistillPolicySnapshot(rule_version="v1", min_scale_floor=1e-6)
        self.window = WindowBounds(window_start_ms=1_000, window_end_ms=5_000)

    def test_anchor_shifted_moments_resist_large_offset_cancellation(self) -> None:
        samples = [
            TrayTelemetrySample(f"s{i}", i + 1, "seg0", 2_000 + i, 1e8 + i * 1e-4, 94.5 + i * 1e-4, 1.0 + i * 1e-4, 0.0)
            for i in range(5)
        ]
        stats = compute_shifted_moments(samples, self.policy)
        expected_std = math.sqrt(2.0) * 1e-4
        self.assertAlmostEqual(stats.dp_mean, 1e8 + 2e-4, places=9)
        self.assertAlmostEqual(stats.dp_std, expected_std, places=10)

    def test_extreme_tiny_scale_avoids_underflow(self) -> None:
        tiny_policy = DistillPolicySnapshot(rule_version="v1", min_scale_floor=1e-18)
        samples = [
            TrayTelemetrySample(f"t{i}", i + 1, "seg0", 2_000 + i, 18.0 + i * 1e-12, 95.0 + i * 1e-12, 1.0 + i * 1e-12, 0.0)
            for i in range(3)
        ]
        stats = compute_shifted_moments(samples, tiny_policy)
        expected_std = math.sqrt(2.0 / 3.0) * 1e-12
        self.assertAlmostEqual(stats.dp_std, expected_std, places=20)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        samples = [
            TrayTelemetrySample(f"c{i}", i + 1, "seg0", 2_000 + i, 18.2, 95.4, 1.0, 0.0)
            for i in range(4)
        ]
        stats = compute_shifted_moments(samples, self.policy)
        self.assertEqual(stats.dp_std, self.policy.min_scale_floor)
        self.assertEqual(stats.purity_std, self.policy.min_scale_floor)

    def test_sentinel_analyzer_and_non_finite_readings_isolated(self) -> None:
        samples = [
            TrayTelemetrySample("ok-0", 1, "seg0", 2_000, 18.0, 95.0, 1.0, 0.0),
            TrayTelemetrySample("ok-1", 2, "seg0", 2_010, 20.0, 93.0, 1.1, 1.0),
            TrayTelemetrySample("bad-nan", 3, "seg0", 2_020, float("nan"), 94.0, 1.0, 0.0),
            TrayTelemetrySample("bad-inf", 4, "seg0", 2_030, float("inf"), 94.0, 1.0, 0.0),
            TrayTelemetrySample("bad-dp", 5, "seg0", 2_040, -999.0, 94.0, 1.0, 0.0),
            TrayTelemetrySample("bad-pur", 6, "seg0", 2_050, 18.5, -1.0, 1.0, 0.0),
        ]
        mb = TrayMicroBatch("b1", 0, "v1", self.window, tuple(samples), 6, 0, 0)
        norm = normalize_micro_batch(mb, self.policy, base_revision=0)
        self.assertEqual(norm.moments.active_count, 2)
        self.assertEqual(norm.moments.sentinel_count, 4)
        self.assertEqual(len(norm.isolated_samples), 4)
        for vec in norm.vectors[2:]:
            self.assertFalse(vec.is_active)
            self.assertEqual(vec.mask_weight, 0.0)
            self.assertEqual(vec.features, (0.0, 0.0, 0.0))

    def test_padding_slots_have_zero_contribution_to_moments_and_features(self) -> None:
        clean = [
            TrayTelemetrySample("a0", 1, "seg0", 2_000, 18.0, 95.0, 0.9, 0.0),
            TrayTelemetrySample("a1", 2, "seg0", 2_010, 20.0, 93.0, 1.1, 1.0),
        ]
        padded = clean + [
            TrayTelemetrySample("p0", -1, "__pad__", 1_000, 9999.0, 0.0, 99.0, 1.0, sample_weight=0.0, is_padding=True),
            TrayTelemetrySample("p1", -1, "__pad__", 1_000, -8888.0, 0.0, 99.0, 1.0, sample_weight=0.0, is_padding=True),
        ]
        s_clean = compute_shifted_moments(clean, self.policy)
        s_padded = compute_shifted_moments(padded, self.policy)
        self.assertEqual(s_clean.dp_mean, s_padded.dp_mean)
        self.assertEqual(s_clean.dp_std, s_padded.dp_std)
        self.assertEqual(s_padded.padded_count, 2)

    def test_mismatched_rule_version_raises_norm_policy_mismatch(self) -> None:
        mb = TrayMicroBatch(
            "b1",
            0,
            "v-old",
            self.window,
            (TrayTelemetrySample("a0", 1, "seg0", 2_000, 18.0, 95.0, 1.0, 0.0),),
            1,
            0,
            0,
        )
        with self.assertRaises(NormPolicyMismatchError):
            normalize_micro_batch(mb, self.policy, base_revision=0)


if __name__ == "__main__":
    unittest.main()
