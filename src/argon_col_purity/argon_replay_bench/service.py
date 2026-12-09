from __future__ import annotations

import random
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from argon_col_purity.argon_grad_step.service import GradientAccumulator
from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot, FrozenBatchError, PolicyVersionError
from argon_col_purity.column_tree_red.service import balanced_tree_reduce, build_grad_leaves, merge_shard_leaf_groups
from argon_col_purity.cryo_tray_intake.contracts import TrayTelemetrySample, WindowBoundaryError, WindowBounds
from argon_col_purity.cryo_tray_intake.service import ingest_and_chunk, partition_by_shard
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, normalize_micro_batch, normalize_samples
from argon_col_purity.nitrogen_choke_gate.service import screen_choke_anomalies
from argon_col_purity.tray_audit_view.service import ArgonColumnPipeline

from .contracts import FaultReplayCase, FaultReplayReport, FiveWayParityReport, LinearBenchReport, ParityModeSnapshot


def generate_synthetic_argon_records(count: int, window: WindowBounds, seed: int = 42) -> list[dict[str, Any]]:
    """Generate realistic crude argon column tray ΔP and purity telemetry records."""
    rng = random.Random(seed)
    span = max(1, window.window_end_ms - window.window_start_ms)
    records: list[dict[str, Any]] = []
    for idx in range(count):
        is_choke = 1.0 if (idx % 7 == 0) else 0.0
        records.append({
            "sample_id": f"tray-{idx:05d}",
            "tray_index": (idx % 48) + 1,
            "shard_id": f"tower-seg-{idx % 4}",
            "event_ts_ms": window.window_start_ms + (idx * 17) % (span + 1),
            "tray_dp_kpa": (21.8 if is_choke else 18.2) + rng.uniform(-0.45, 0.55),
            "argon_purity_pct": (92.4 if is_choke else 95.8) + rng.uniform(-0.35, 0.35),
            "vapor_load_ratio": (1.08 if is_choke else 0.94) + rng.uniform(-0.04, 0.04),
            "choke_label": is_choke,
            "sample_weight": 1.0 + (idx % 3) * 0.25,
            "is_padding": False,
        })
    return records


def _run_chunked_mode(
    mode_name: str,
    records: Sequence[Mapping[str, Any] | TrayTelemetrySample],
    window: WindowBounds,
    policy: DistillPolicySnapshot,
    initial_weights: tuple[float, ...],
    initial_bias: float,
    chunk_size: int,
    pad_to_batch_size: bool,
) -> tuple[tuple[float, ...], float, int, str]:
    envelope = ingest_and_chunk(f"parity-{mode_name}", records, window, policy.rule_version, chunk_size, pad_to_batch_size)
    all_samples = [s for mb in envelope.micro_batches for s in mb.samples]
    moments = compute_shifted_moments(all_samples, policy)
    accum = GradientAccumulator(policy.rule_version, 0)
    last_digest = ""
    for mb in envelope.micro_batches:
        norm_b = normalize_micro_batch(mb, policy, 0, shared_moments=moments)
        arb = screen_choke_anomalies(norm_b.vectors, policy)
        leaves = build_grad_leaves(arb.vectors, initial_weights, initial_bias, policy)
        red = balanced_tree_reduce(leaves, policy.rule_version, 0)
        last_digest = red.tree_digest
        accum.accumulate(red)
    step = accum.finalize_step(initial_weights, initial_bias, 0, policy)
    return step.next_weights, step.next_bias, step.next_step_count, last_digest


def verify_five_way_parity(
    raw_records: Sequence[Mapping[str, Any] | TrayTelemetrySample],
    window: WindowBounds,
    policy: DistillPolicySnapshot,
    initial_weights: tuple[float, ...] = (0.25, -0.40, 0.15),
    initial_bias: float = -0.05,
    micro_batch_size: int = 4,
    seed: int = 42,
) -> FiveWayParityReport:
    """Verify exact equivalence across single, micro-padded, full, shuffled, and sharded modes."""
    n = max(1, len(raw_records))
    single_res = _run_chunked_mode("single_record", raw_records, window, policy, initial_weights, initial_bias, 1, False)
    micro_res = _run_chunked_mode("micro_batch", raw_records, window, policy, initial_weights, initial_bias, micro_batch_size, True)
    full_res = _run_chunked_mode("full_batch", raw_records, window, policy, initial_weights, initial_bias, n, False)
    shuffled = list(raw_records)
    random.Random(seed).shuffle(shuffled)
    shuffled_res = _run_chunked_mode("shuffled_micro", shuffled, window, policy, initial_weights, initial_bias, micro_batch_size, True)

    envelope = ingest_and_chunk("parity-sharded", shuffled, window, policy.rule_version, n, False)
    all_samples = [s for mb in envelope.micro_batches for s in mb.samples]
    shared_moments = compute_shifted_moments(all_samples, policy)
    shard_leaf_groups = []
    for shard_id, shard_samples in partition_by_shard(all_samples).items():
        norm_s = normalize_samples(f"shard-{shard_id}", shard_samples, policy, 0, shared_moments=shared_moments)
        arb_s = screen_choke_anomalies(norm_s.vectors, policy)
        shard_leaf_groups.append(build_grad_leaves(arb_s.vectors, initial_weights, initial_bias, policy))
    merged_red = merge_shard_leaf_groups(shard_leaf_groups, policy.rule_version, 0)
    shard_acc = GradientAccumulator(policy.rule_version, 0)
    shard_acc.accumulate(merged_red)
    shard_step = shard_acc.finalize_step(initial_weights, initial_bias, 0, policy)
    sharded_res = (shard_step.next_weights, shard_step.next_bias, shard_step.next_step_count, merged_red.tree_digest)

    ref_w, ref_b, _, _ = full_res
    snapshots: list[ParityModeSnapshot] = []
    max_w_diff, max_b_diff = 0.0, 0.0
    for name, (w_val, b_val, sc_val, dig_val) in (
        ("single_record", single_res), ("micro_batch", micro_res), ("full_batch", full_res),
        ("shuffled_micro", shuffled_res), ("sharded_merge", sharded_res),
    ):
        w_diff = max(abs(a - b) for a, b in zip(w_val, ref_w))
        b_diff = abs(b_val - ref_b)
        max_w_diff, max_b_diff = max(max_w_diff, w_diff), max(max_b_diff, b_diff)
        snapshots.append(ParityModeSnapshot(name, w_val, b_val, sc_val, dig_val, max(w_diff, b_diff)))

    return FiveWayParityReport(
        passed=(max_w_diff <= policy.parity_tolerance and max_b_diff <= policy.parity_tolerance),
        rule_version=policy.rule_version, sample_count=len(raw_records),
        max_weight_diff=max_w_diff, max_bias_diff=max_b_diff, modes=tuple(snapshots),
    )


def _execute_bench_pass(records: Sequence[Mapping[str, Any]], window: WindowBounds, batch_size: int) -> tuple[float, list[float]]:
    policy = DistillPolicySnapshot(rule_version="bench-v1")
    t0 = time.perf_counter()
    envelope = ingest_and_chunk("bench", records, window, policy.rule_version, micro_batch_size=batch_size)
    all_samples = [s for mb in envelope.micro_batches for s in mb.samples]
    moments = compute_shifted_moments(all_samples, policy)
    accum = GradientAccumulator(policy.rule_version, 0)
    batch_latencies: list[float] = []
    weights, bias = (0.25, -0.40, 0.15), -0.05
    for mb in envelope.micro_batches:
        bt0 = time.perf_counter()
        nb = normalize_micro_batch(mb, policy, 0, shared_moments=moments)
        arb = screen_choke_anomalies(nb.vectors, policy)
        leaves = build_grad_leaves(arb.vectors, weights, bias, policy)
        accum.accumulate(balanced_tree_reduce(leaves, policy.rule_version, 0))
        batch_latencies.append((time.perf_counter() - bt0) * 1000.0)
    accum.finalize_step(weights, bias, 0, policy)
    return (time.perf_counter() - t0) * 1000.0, batch_latencies


def run_linear_benchmark(items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
    """Measure O(N) scaling, P95 batch latency, and tracemalloc peak memory."""
    items, batch_size = max(40, int(items)), max(1, int(batch_size))
    window = WindowBounds(window_start_ms=1_000_000, window_end_ms=2_000_000, late_grace_ms=5000)
    full_records = generate_synthetic_argon_records(items, window=window, seed=7)
    small_records = full_records[: max(10, items // 4)]

    # Measure timing symmetrically without tracemalloc allocation hooks
    small_ms, _ = _execute_bench_pass(small_records, window, batch_size)
    full_ms, batch_latencies = _execute_bench_pass(full_records, window, batch_size)

    tracemalloc.start()
    try:
        _execute_bench_pass(full_records, window, batch_size)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sorted_lat = sorted(batch_latencies) or [0.0]
    p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))]
    throughput = items / max(full_ms / 1000.0, 1e-9)
    scaling_ratio = full_ms / max(small_ms, 1e-6)

    return LinearBenchReport(
        items=items, batch_size=batch_size, elapsed_ms=round(full_ms, 3),
        throughput_items_per_sec=round(throughput, 2), p95_batch_ms=round(p95_ms, 4),
        peak_memory_kb=round(peak_bytes / 1024.0, 2), scaling_ratio_4x=round(scaling_ratio, 3),
        is_linear_ok=(scaling_ratio <= 8.5),
    )


def run_fault_replay_suite() -> FaultReplayReport:
    """Execute adversarial fault replay scenarios across numerical and ledger invariants."""
    cases: list[FaultReplayCase] = []
    window = WindowBounds(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1000)
    policy = DistillPolicySnapshot(rule_version="asu-crude-argon-v1")

    offset_records = [
        TrayTelemetrySample(f"off-{i}", i + 1, "s0", 12_000 + i, 1e8 + i * 1e-4, 94.5 + i * 1e-4, 1.0 + i * 1e-4, 0.0)
        for i in range(5)
    ]
    m_off = compute_shifted_moments(offset_records, policy)
    cases.append(FaultReplayCase("large_offset_cancellation", abs(m_off.dp_std - (2.0 ** 0.5) * 1e-4) < 1e-9, f"dp_std={m_off.dp_std:.12e}"))

    const_records = [
        TrayTelemetrySample("c0", 1, "s0", 11_000, 18.0, 95.0, 1.0, 0.0),
        TrayTelemetrySample("c1", 2, "s0", 11_010, 18.0, 95.0, 1.0, 0.0),
        TrayTelemetrySample("bad-nan", 3, "s0", 11_020, float("nan"), 95.0, 1.0, 0.0),
        TrayTelemetrySample("bad-dp", 4, "s0", 11_030, -999.0, 95.0, 1.0, 0.0),
    ]
    m_const = compute_shifted_moments(const_records, policy)
    cases.append(FaultReplayCase("zero_variance_and_sentinel", m_const.active_count == 2 and m_const.sentinel_count == 2 and m_const.dp_std >= policy.min_scale_floor, f"active={m_const.active_count}"))

    future_blocked = False
    try:
        ingest_and_chunk("future-test", [{"sample_id": "f0", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 25_000, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0}], window, policy.rule_version)
    except WindowBoundaryError:
        future_blocked = True
    cases.append(FaultReplayCase("future_window_leak_blocked", future_blocked, "raised WindowBoundaryError"))

    parity = verify_five_way_parity(generate_synthetic_argon_records(25, window, seed=11), window, policy, micro_batch_size=4)
    cases.append(FaultReplayCase("five_way_parity", parity.passed, f"max_w_diff={parity.max_weight_diff:.3e}"))

    pipe = ArgonColumnPipeline(":memory:")
    try:
        recs = generate_synthetic_argon_records(12, window, seed=19)
        s1 = pipe.process_batch("batch-a", recs[:6], window, micro_batch_size=2, pad_to_batch_size=True)
        pipe.process_batch("batch-b", recs[6:], window, micro_batch_size=2)
        stale_blocked, frozen_blocked = False, False
        try:
            pipe.process_batch("batch-stale", recs[:3], window, rule_version="legacy-v0")
        except PolicyVersionError:
            stale_blocked = True
        rb = pipe.rollback_policy(s1.committed_revision, reason="replay_retract", retract_batch_id="batch-b")
        try:
            pipe.process_batch("batch-b", recs[6:], window)
        except FrozenBatchError:
            frozen_blocked = True
        cases.append(FaultReplayCase("stale_policy_and_rollback_freeze", stale_blocked and frozen_blocked and "batch-b" in rb.frozen_batch_ids, f"frozen={rb.frozen_batch_ids}"))
    finally:
        pipe.close()

    return FaultReplayReport(passed=all(c.passed for c in cases), cases=tuple(cases))
