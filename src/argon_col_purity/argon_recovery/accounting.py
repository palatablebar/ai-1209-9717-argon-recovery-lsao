"""Canonical recovery accounting with chunked/segment topology and tower oracle.

The recovered model is always the result of exactly one gradient finalization
over the union of *admitted* healthy segments under the active new policy,
starting from the trusted clean checkpoint.  Two execution topologies share
that single accounting boundary:

* ``tower_replay``: all screened leaves are sorted by canonical key and reduced
  by one balanced binary tree -- the literal whole-tower one-shot calculation;
* ``segment_stream``: segments are consumed in timeline order, each split into
  bounded micro-batches whose tree roots are summed in the Decimal accumulator
  with per-segment contribution receipts.

Because normalization uses one shared set of tower moments, screening is
per-sample deterministic, leaves carry canonical keys and the Decimal sums are
exact at context precision 34, both topologies agree with the one-shot oracle to
the ledger parity tolerance.  Chunk size, segment boundaries and input order
therefore cannot change the recovered model.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Sequence

from argon_col_purity.argon_grad_step.service import GradientAccumulator
from argon_col_purity.asu_ckpt_wal.contracts import DistillPolicySnapshot
from argon_col_purity.column_tree_red.service import balanced_tree_reduce, build_grad_leaves
from argon_col_purity.cryo_tray_intake.contracts import TrayTelemetrySample, WindowBounds
from argon_col_purity.cryo_tray_intake.service import coerce_sample, validate_window_timestamp
from argon_col_purity.distill_mask_norm.contracts import NormalizedTrayVector
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, normalize_samples
from argon_col_purity.nitrogen_choke_gate.service import screen_choke_anomalies

from .contracts import RecoveryConfig, RecoveryPlan, SegmentInput


@dataclass(frozen=True)
class PreparedSegment:
    segment: SegmentInput
    samples: tuple[TrayTelemetrySample, ...]
    window: WindowBounds
    rejected_late: int


@dataclass(frozen=True)
class SegmentContribution:
    segment_id: str
    leaf_count: int
    tree_depth: int
    tree_digest: str
    accum_weight_after: float
    accum_grad_after: tuple[float, float, float]
    accum_bias_grad_after: float


@dataclass
class AccountingOutcome:
    topology: str
    elapsed_ms: float
    step: object  # WeightStepResult of the chosen topology
    oracle_step: object  # literal whole-tower one-shot step
    stream_step: object  # ordered segment-stream step (cross-topology certificate)
    equivalence_delta: float
    cross_topology_delta: float
    moments: object
    base_revision: int
    tagged_vectors: tuple[tuple[str, NormalizedTrayVector], ...]
    screened_by_segment: dict[str, tuple[NormalizedTrayVector, ...]]
    gate_status: dict[str, str]
    quarantined_ids: tuple[str, ...]
    downweighted_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]
    contributions: tuple[SegmentContribution, ...]
    tree_depth: int
    tree_digest: str
    oracle_tree_depth: int
    oracle_tree_digest: str


def prepare_segment(seg: SegmentInput, default_grace_ms: int = 5000) -> PreparedSegment:
    """Coerce and window-validate one segment, mirroring the intake contract."""
    coerced: list[TrayTelemetrySample] = []
    for idx, raw in enumerate(seg.records):
        sample = coerce_sample(raw, seq_hint=idx)
        coerced.append(sample)

    non_padding_ts = [s.event_ts_ms for s in coerced if not s.is_padding]
    if seg.window is not None:
        window = seg.window
    elif non_padding_ts:
        window = WindowBounds(
            window_start_ms=min(non_padding_ts),
            window_end_ms=max(non_padding_ts),
            late_grace_ms=default_grace_ms,
            strict_future=True,
        )
    else:
        window = WindowBounds(window_start_ms=0, window_end_ms=0, late_grace_ms=0)

    accepted: list[TrayTelemetrySample] = []
    rejected_late = 0
    for sample in coerced:
        if sample.is_padding:
            accepted.append(sample)
            continue
        is_accepted, is_late = validate_window_timestamp(sample.event_ts_ms, window)
        if not is_accepted:
            rejected_late += 1
            continue
        if is_late and not sample.is_late:
            sample = TrayTelemetrySample(
                sample_id=sample.sample_id,
                tray_index=sample.tray_index,
                shard_id=sample.shard_id,
                event_ts_ms=sample.event_ts_ms,
                tray_dp_kpa=sample.tray_dp_kpa,
                argon_purity_pct=sample.argon_purity_pct,
                vapor_load_ratio=sample.vapor_load_ratio,
                choke_label=sample.choke_label,
                sample_weight=sample.sample_weight,
                is_padding=False,
                is_late=True,
                seq_hint=sample.seq_hint,
            )
        accepted.append(sample)

    return PreparedSegment(segment=seg, samples=tuple(accepted), window=window, rejected_late=rejected_late)


def _score_gate(
    seg_id: str,
    vectors: Sequence[NormalizedTrayVector],
    policy: DistillPolicySnapshot,
    gate_status: dict[str, str],
    quarantined: list[str],
    downweighted: list[str],
    retained: list[str],
) -> tuple[NormalizedTrayVector, ...]:
    arb = screen_choke_anomalies(vectors, policy)
    for vid in arb.quarantined_ids:
        gate_status[vid] = "quarantined"
        quarantined.append(vid)
    for vid in arb.downweighted_ids:
        gate_status[vid] = "downweighted"
        downweighted.append(vid)
    for vid in arb.retained_ids:
        gate_status[vid] = "retained"
        retained.append(vid)
    return arb.vectors


def run_recovery_accounting(
    plan: RecoveryPlan,
    prepared: Sequence[PreparedSegment],
    policy: DistillPolicySnapshot,
    base_weights: tuple[float, ...],
    base_bias: float,
    base_step_count: int,
    base_revision: int,
    config: RecoveryConfig,
) -> AccountingOutcome:
    """Execute the chosen topology and certify against the one-shot tower."""
    t0 = time.perf_counter()

    admitted_ids = set(plan.admitted_segment_ids)
    reference_ids = set(plan.reference_segment_ids)
    # Reference anchor only supplies the trusted base checkpoint/fingerprint;
    # it is not re-accounted (its committed checkpoint is the recovery base).
    target_prepared = [p for p in prepared if p.segment.segment_id in admitted_ids]
    if not target_prepared:
        raise ValueError("Recovery accounting has no admitted segments")

    all_samples = [s for p in target_prepared for s in p.samples]
    moments = compute_shifted_moments(all_samples, policy)

    tagged_vectors: list[tuple[str, NormalizedTrayVector]] = []
    screened_by_segment: dict[str, tuple[NormalizedTrayVector, ...]] = {}
    gate_status: dict[str, str] = {}
    quarantined: list[str] = []
    downweighted: list[str] = []
    retained: list[str] = []

    for prep in target_prepared:
        seg_id = prep.segment.segment_id
        norm_batch = normalize_samples(
            seg_id, prep.samples, policy, base_revision=base_revision, shared_moments=moments
        )
        tagged_vectors.extend((seg_id, v) for v in norm_batch.vectors)
        screened = _score_gate(
            seg_id, norm_batch.vectors, policy, gate_status, quarantined, downweighted, retained
        )
        screened_by_segment[seg_id] = screened

    all_screened = [v for seg_id in plan.admitted_segment_ids for v in screened_by_segment.get(seg_id, ())]

    # --- Literal whole-tower one-shot oracle -----------------------------------
    oracle_leaves = build_grad_leaves(all_screened, base_weights, base_bias, policy)
    oracle_red = balanced_tree_reduce(oracle_leaves, rule_version=policy.rule_version, base_revision=base_revision)
    oracle_acc = GradientAccumulator(rule_version=policy.rule_version, base_revision=base_revision)
    oracle_acc.accumulate(oracle_red)
    oracle_step = oracle_acc.finalize_step(base_weights, base_bias, base_step_count, policy)

    # --- Ordered segment stream: per-segment canonical trees, one finalize ----
    stream_acc = GradientAccumulator(rule_version=policy.rule_version, base_revision=base_revision)
    contributions: list[SegmentContribution] = []
    max_depth = 0
    digest_parts: list[str] = []
    for seg_id in plan.admitted_segment_ids:
        seg_screened = screened_by_segment.get(seg_id, ())
        leaves = build_grad_leaves(seg_screened, base_weights, base_bias, policy)
        red = balanced_tree_reduce(leaves, rule_version=policy.rule_version, base_revision=base_revision)
        stream_acc.accumulate(red)
        max_depth = max(max_depth, red.tree_depth)
        digest_parts.append(f"{seg_id}:{red.tree_digest}")
        snap = stream_acc.snapshot()
        contributions.append(
            SegmentContribution(
                segment_id=seg_id,
                leaf_count=red.leaf_count,
                tree_depth=red.tree_depth,
                tree_digest=red.tree_digest,
                accum_weight_after=snap.accum_weight,
                accum_grad_after=snap.accum_grad,
                accum_bias_grad_after=snap.accum_bias_grad,
            )
        )
    stream_step = stream_acc.finalize_step(base_weights, base_bias, base_step_count, policy)
    stream_depth = max_depth
    stream_digest = hashlib.sha256("|".join(digest_parts).encode("utf-8")).hexdigest()

    def _max_step_delta(a: object, b: object) -> float:
        return max(
            [abs(x - y) for x, y in zip(a.next_weights, b.next_weights)]
            + [abs(a.next_bias - b.next_bias)]
        )

    # Cross-topology certificate: segmented/batched/reordered execution must match
    # the literal whole-tower one-shot accounting.
    cross_topology_delta = float(_max_step_delta(stream_step, oracle_step))

    if plan.strategy == "tower_replay":
        chosen_step = oracle_step
        tree_depth = oracle_red.tree_depth
        tree_digest = oracle_red.tree_digest
    else:
        chosen_step = stream_step
        tree_depth = stream_depth
        tree_digest = stream_digest

    equivalence_delta = float(_max_step_delta(chosen_step, oracle_step))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AccountingOutcome(
        topology=plan.strategy,
        elapsed_ms=round(elapsed_ms, 3),
        step=chosen_step,
        oracle_step=oracle_step,
        stream_step=stream_step,
        equivalence_delta=equivalence_delta,
        cross_topology_delta=cross_topology_delta,
        moments=moments,
        base_revision=base_revision,
        tagged_vectors=tuple(tagged_vectors),
        screened_by_segment=screened_by_segment,
        gate_status=gate_status,
        quarantined_ids=tuple(quarantined),
        downweighted_ids=tuple(downweighted),
        retained_ids=tuple(retained),
        contributions=tuple(contributions),
        tree_depth=tree_depth,
        tree_digest=tree_digest,
        oracle_tree_depth=oracle_red.tree_depth,
        oracle_tree_digest=oracle_red.tree_digest,
    )
