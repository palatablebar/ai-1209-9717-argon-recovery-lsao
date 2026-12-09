"""Acceptance tests for the argon-drift recovery ledger and new warnings.

Covers every invariant from the incident brief:

* wrong (drift) batches are classified and isolated; healthy shifts admitted;
* health + operating-condition comparability drive the topology choice;
* segmented/batched/reordered recovery is equivalent to one whole-tower pass;
* recovery reruns and old voucher replays never double-post;
* corrected warnings are produced for the frozen healthy shifts and differ
  from the stale v1/tainted-chain warnings;
* thousand-reading time and peak memory stay within 2x of the production entry;
* the new capability is reachable through the CLI and HTTP entries.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from argon_col_purity.argon_grad_step.service import GradientAccumulator
from argon_col_purity.argon_recovery import (
    RecoveryConfig,
    RecoveryIdempotencyMismatchError,
    RecoveryNoHealthySegmentError,
    RecoveryRequest,
    SegmentInput,
    STRATEGY_SEGMENT_STREAM,
    STRATEGY_TOWER,
    build_demo_request,
    build_incident_scenario,
    measure_recovery_budget,
    run_recovery_demo,
)
from argon_col_purity.argon_recovery.service import RecoveryOrchestrator as Orchestrator
from argon_col_purity.cli import main as cli_main
from argon_col_purity.column_tree_red.service import balanced_tree_reduce, build_grad_leaves
from argon_col_purity.cryo_tray_intake.contracts import WindowBounds
from argon_col_purity.cryo_tray_intake.service import ingest_and_chunk
from argon_col_purity.distill_mask_norm.service import compute_shifted_moments, normalize_micro_batch
from argon_col_purity.http_api import ArgonHttpDispatcher
from argon_col_purity.nitrogen_choke_gate.service import screen_choke_anomalies
from argon_col_purity.tray_audit_view import ArgonColumnPipeline

SCENARIO = build_incident_scenario(seed=2611)
W0 = (0.25, -0.40, 0.15)
B0 = -0.05


def _http_scenario_body(incident_id: str, with_policy: bool = True) -> bytes:
    payload: dict[str, object] = {
        "incident_id": incident_id,
        "strategy": "auto",
        "reference_segment_id": SCENARIO.anchor.segment_id,
        "config": RecoveryConfig().to_dict(),
        "segments": [
            {
                "segment_id": s.segment_id,
                "role": s.role,
                "source_batch_id": s.batch_id,
                "source_idempotency_key": s.idempotency_key,
                "window_start_ms": s.window.window_start_ms,
                "window_end_ms": s.window.window_end_ms,
                "late_grace_ms": s.window.late_grace_ms,
                "records": list(s.records),
            }
            for s in SCENARIO.shifts
        ],
    }
    if with_policy:
        payload["policy"] = SCENARIO.policy_v2.to_dict()
    return json.dumps(payload).encode("utf-8")


class TestRecoveryScenarioShape(unittest.TestCase):
    def test_scenario_is_deterministic_and_thousand_scale(self) -> None:
        again = build_incident_scenario(seed=2611)
        self.assertEqual([s.records for s in SCENARIO.shifts], [s.records for s in again.shifts])
        total = sum(len(s.records) for s in SCENARIO.shifts)
        self.assertGreaterEqual(total, 1000)
        self.assertEqual(len(SCENARIO.drift_shifts), 2)
        self.assertEqual(len(SCENARIO.healthy_shifts), 4)
        self.assertEqual(len(SCENARIO.shifts), 7)

    def test_planner_classifies_drift_regime_and_comparable_healthy(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            orch = Orchestrator(pipe)
            plan = orch.plan(build_demo_request(SCENARIO, strategy="auto"))
            by_id = {a.segment_id: a for a in plan.assessments}
            self.assertEqual(by_id["shift-a-baseline"].decision, "USE_AS_REFERENCE")
            self.assertEqual(by_id["wrong-drift-batch-1"].decision, "ISOLATE_WRONG_BATCH")
            self.assertEqual(by_id["wrong-drift-batch-2"].decision, "ISOLATE_WRONG_BATCH")
            self.assertEqual(by_id["wrong-drift-batch-1"].health, "DRIFT_CONTAMINATED")
            self.assertLess(by_id["wrong-drift-batch-1"].drift_bias_residual_pct, -1.5)
            # The high-load shift is healthy analyzer-wise but condition-incomparable.
            c2 = by_id["healthy-shift-c2"]
            self.assertEqual(c2.health, "REGIME_SHIFT_HEALTHY")
            self.assertGreater(c2.comparability_distance, 2.0)
            for sid in ("healthy-shift-c1", "healthy-shift-c3", "healthy-shift-c4"):
                self.assertEqual(by_id[sid].decision, "ADMIT_RECOVERY")
                self.assertLess(by_id[sid].comparability_distance, 0.2)
            self.assertEqual(set(plan.isolated_segment_ids), {
                "wrong-drift-batch-1", "wrong-drift-batch-2"
            })
            self.assertEqual(
                set(plan.admitted_segment_ids),
                {s.segment_id for s in SCENARIO.healthy_shifts},
            )
            # Drift history + regime shift => conservative whole-tower topology.
            self.assertEqual(plan.strategy, STRATEGY_TOWER)
        finally:
            pipe.close()

    def test_all_comparable_survivors_select_segment_stream(self) -> None:
        keep = [SCENARIO.anchor, *(s for s in SCENARIO.healthy_shifts
                                 if s.segment_id in ("healthy-shift-c1", "healthy-shift-c3", "healthy-shift-c4"))]
        segments = tuple(
            SegmentInput(
                segment_id=s.segment_id, records=s.records, window=s.window, role=s.role,
                source_batch_id=s.batch_id, source_idempotency_key=s.idempotency_key,
            )
            for s in keep
        )
        request = RecoveryRequest(
            incident_id="plan-comparable-only",
            segments=segments,
            strategy="auto",
            reference_segment_id=SCENARIO.anchor.segment_id,
            config=RecoveryConfig(),
        )
        pipe = ArgonColumnPipeline(":memory:")
        try:
            plan = Orchestrator(pipe).plan(request)
            self.assertEqual(plan.strategy, STRATEGY_SEGMENT_STREAM)
            self.assertEqual(plan.isolated_segment_ids, ())
            self.assertEqual(len(plan.admitted_segment_ids), 3)
        finally:
            pipe.close()

    def test_all_sentinels_segment_is_isolated_and_recovery_refuses(self) -> None:
        sentinels = [
            {"sample_id": "s0", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 1000,
             "tray_dp_kpa": -999.0, "argon_purity_pct": 95.0, "vapor_load_ratio": 1.0},
            {"sample_id": "s1", "tray_index": 2, "shard_id": "s0", "event_ts_ms": 1010,
             "tray_dp_kpa": 18.0, "argon_purity_pct": float("nan"), "vapor_load_ratio": 1.0},
        ]
        seg = SegmentInput(
            segment_id="all-bad", records=tuple(sentinels),
            window=WindowBounds(0, 2000, late_grace_ms=0), role="healthy",
        )
        request = RecoveryRequest(incident_id="all-sentinel", segments=(seg,), config=RecoveryConfig())
        pipe = ArgonColumnPipeline(":memory:")
        try:
            orch = Orchestrator(pipe)
            plan = orch.plan(request)
            self.assertEqual(plan.assessments[0].decision, "ISOLATE_WRONG_BATCH")
            with self.assertRaises(RecoveryNoHealthySegmentError):
                orch.recover(request)
        finally:
            pipe.close()


class TestRecoveryEquivalence(unittest.TestCase):
    def _independent_tower_oracle(self) -> tuple[tuple[float, ...], float, int]:
        """Literal whole-tower one-shot accounting over the four healthy shifts."""
        records = [r for shift in SCENARIO.healthy_shifts for r in shift.records]
        window = SCENARIO.union_window()
        policy = SCENARIO.policy_v2
        envelope = ingest_and_chunk(
            "independent-oracle", records, window, policy.rule_version, micro_batch_size=len(records)
        )
        samples = [s for mb in envelope.micro_batches for s in mb.samples]
        moments = compute_shifted_moments(samples, policy)
        screened = []
        for mb in envelope.micro_batches:
            norm_b = normalize_micro_batch(mb, policy, 1, shared_moments=moments)
            arb = screen_choke_anomalies(norm_b.vectors, policy)
            screened.extend(arb.vectors)
        leaves = build_grad_leaves(screened, W0, B0, policy)
        red = balanced_tree_reduce(leaves, rule_version=policy.rule_version, base_revision=1)
        accum = GradientAccumulator(rule_version=policy.rule_version, base_revision=1)
        accum.accumulate(red)
        step = accum.finalize_step(W0, B0, 0, policy)
        return step.next_weights, step.next_bias, step.next_step_count

    def test_recovered_model_equals_independent_whole_tower_once(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            request = RecoveryRequest(
                incident_id="equiv-full-tower",
                segments=SCENARIO.request_segments(),
                strategy=STRATEGY_TOWER,
                reference_segment_id=SCENARIO.anchor.segment_id,
                config=RecoveryConfig(),
                policy=SCENARIO.policy_v2,
            )
            report = Orchestrator(pipe).recover(request)
            self.assertTrue(report.model.equivalence_passed)
            self.assertLessEqual(report.model.equivalence_delta, 1e-10)
            self.assertLessEqual(report.model.cross_topology_delta, 1e-10)

            ref_w, ref_b, ref_step = self._independent_tower_oracle()
            for got, expected in zip(report.model.weights, ref_w):
                self.assertAlmostEqual(got, expected, delta=1e-12)
            self.assertAlmostEqual(report.model.bias, ref_b, delta=1e-12)
            self.assertEqual(report.model.step_count, ref_step)
            # The recovery checkpoint is bound to the new rule version.
            state = pipe.get_state()
            self.assertEqual(state.active_policy.rule_version, SCENARIO.policy_v2.rule_version)
            self.assertEqual(state.weights, report.model.weights)
        finally:
            pipe.close()

    def test_segment_stream_and_reorder_match_tower(self) -> None:
        keep = [SCENARIO.anchor, *(s for s in SCENARIO.healthy_shifts
                                 if s.segment_id in ("healthy-shift-c1", "healthy-shift-c3", "healthy-shift-c4"))]

        def build(incident_id: str, ordered: list) -> RecoveryRequest:
            return RecoveryRequest(
                incident_id=incident_id,
                segments=tuple(
                    SegmentInput(
                        segment_id=s.segment_id, records=s.records, window=s.window, role=s.role,
                        source_batch_id=s.batch_id, source_idempotency_key=s.idempotency_key,
                    )
                    for s in ordered
                ),
                strategy=STRATEGY_SEGMENT_STREAM,
                reference_segment_id=SCENARIO.anchor.segment_id,
                config=RecoveryConfig(),
                policy=SCENARIO.policy_v2,
            )

        order_a = keep  # [anchor, c1, c3, c4]
        order_b = [keep[0], keep[3], keep[2], keep[1]]  # anchor + c4, c3, c1 reordered
        pipe_a = ArgonColumnPipeline(":memory:")
        pipe_b = ArgonColumnPipeline(":memory:")
        try:
            rep_a = Orchestrator(pipe_a).recover(build("reorder-a", order_a))
            rep_b = Orchestrator(pipe_b).recover(build("reorder-b", order_b))
            self.assertLessEqual(rep_a.model.cross_topology_delta, 1e-10)
            self.assertLessEqual(rep_b.model.cross_topology_delta, 1e-10)
            max_w = max(abs(a - b) for a, b in zip(rep_a.model.weights, rep_b.model.weights))
            self.assertLessEqual(max_w, 1e-12)
            self.assertAlmostEqual(rep_a.model.bias, rep_b.model.bias, delta=1e-12)
        finally:
            pipe_a.close()
            pipe_b.close()


class TestRecoveryDemoLedgerAndWarnings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.result = run_recovery_demo(out_dir=cls.tmp / "demo", measure_perf=False)
        cls.scenario = cls.result.scenario

    @classmethod
    def tearDownClass(cls) -> None:
        cls.result.close()
        cls._tmp.cleanup()

    def test_all_narrative_checks_pass_and_artifacts_exist(self) -> None:
        self.assertTrue(all(self.result.checks.values()), msg=json.dumps(self.result.checks, indent=2))
        for path in self.result.artifact_paths.values():
            if path.endswith(".json") or path.endswith(".sqlite3"):
                self.assertTrue(Path(path).exists(), path)
        ledger = json.loads(Path(self.result.artifact_paths["recovery_ledger_json"]).read_text("utf-8"))
        self.assertEqual(ledger["demo_status"], "ok")
        warnings_doc = json.loads(Path(self.result.artifact_paths["recovery_warnings_json"]).read_text("utf-8"))
        self.assertIn("new_caliber_warnings", warnings_doc)
        self.assertIn("stale_v1_tainted_warnings", warnings_doc)

    def test_wrong_batches_and_healthy_vouchers_remain_frozen(self) -> None:
        ledger = self.result.pipeline.ledger
        for shift in (*self.scenario.drift_shifts, *self.scenario.healthy_shifts):
            self.assertTrue(ledger.is_batch_frozen(shift.batch_id), shift.batch_id)
        # The anchor checkpoint is the restored base and is not frozen.
        self.assertFalse(ledger.is_batch_frozen(self.scenario.anchor.batch_id))
        with self.assertRaises(Exception):
            self.result.pipeline.process_batch(
                "drift-batch-1",
                self.scenario.drift_shifts[0].records,
                self.scenario.drift_shifts[0].window,
            )

    def test_recovery_rerun_dedupes_and_never_double_posts(self) -> None:
        pipe = self.result.pipeline
        commits_before = pipe.get_state().commit_count
        request = build_demo_request(self.scenario, strategy="auto", config=RecoveryConfig())
        rerun = self.result.orchestrator.recover(request)
        self.assertTrue(rerun.deduplicated)
        self.assertEqual(rerun.ledger_receipt.revision, self.result.report.ledger_receipt.revision)
        self.assertEqual(pipe.get_state().commit_count, commits_before)
        self.assertEqual(self.result.orchestrator.book.count_warnings(self.scenario.incident_id), 760)

    def test_same_incident_different_digest_conflicts(self) -> None:
        changed = build_demo_request(self.scenario, strategy=STRATEGY_TOWER, config=RecoveryConfig())
        with self.assertRaises(RecoveryIdempotencyMismatchError):
            self.result.orchestrator.recover(changed)

    def test_new_warnings_capture_every_injected_choke_sample(self) -> None:
        report = self.result.report.warnings
        self.assertEqual(len(report.warnings), sum(len(s.records) for s in self.scenario.healthy_shifts))
        positive_ids = {
            r["sample_id"]
            for shift in self.scenario.healthy_shifts
            for r in shift.records
            if float(r["choke_label"]) == 1.0
        }
        by_sample = {w.sample_id: w for w in report.warnings}
        self.assertEqual(len(positive_ids), 111)
        for sid in positive_ids:
            warning = by_sample[sid]
            self.assertEqual(warning.level, "ALARM", msg=f"{sid} risk={warning.risk_score}")
            self.assertGreaterEqual(warning.risk_score, RecoveryConfig().warning_alarm_risk)
        # Ordinary samples are not all alarms.
        self.assertGreater(report.level_counts.get("NORMAL", 0), 400)
        self.assertEqual(len(report.shift_summaries), 4)
        statuses = {s.segment_id: s.shift_status for s in report.shift_summaries}
        self.assertTrue(any(v in ("WARNING", "ALARM") for v in statuses.values()))

    def test_new_warnings_differ_from_stale_old_caliber(self) -> None:
        reconciliation = self.result.reconciliation
        self.assertGreater(reconciliation["samples_with_level_change"], 0)
        self.assertGreater(reconciliation["mean_abs_risk_delta"], 0.0)
        self.assertEqual(len(reconciliation["per_shift"]), 4)
        stale_digests = set(self.result.payload["stale_warning_digests"].values())
        self.assertNotIn(self.result.report.warnings.report_digest, stale_digests)

    def test_old_voucher_evidence_is_cached_no_repost(self) -> None:
        evidence = self.result.report.old_voucher_replays
        keys = {ev.idempotency_key for ev in evidence}
        self.assertIn(self.scenario.drift_shifts[0].idempotency_key, keys)
        self.assertIn(self.scenario.healthy_shifts[0].idempotency_key, keys)
        self.assertTrue(all(ev.action == "CACHED_NO_REPOST" for ev in evidence))
        revisions = {ev.segment_id: ev.original_revision for ev in evidence}
        self.assertEqual(revisions[self.scenario.anchor.segment_id], 1)


class TestRecoveryHttpAndCli(unittest.TestCase):
    def test_http_recovery_plan_execute_ledger_warnings_and_publish(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            disp = ArgonHttpDispatcher(pipe)
            code, routes = disp.handle_request("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            for path in (
                "/api/v1/argon/recovery/plan",
                "/api/v1/argon/recovery/execute",
                "/api/v1/argon/recovery/ledger",
                "/api/v1/argon/warnings",
                "/api/v1/argon/policies/publish",
            ):
                self.assertIn(path, paths)

            body = _http_scenario_body("http-recovery-1")
            code_plan, plan = disp.handle_request("POST", "/api/v1/argon/recovery/plan", body)
            self.assertEqual(code_plan, 200, plan)
            self.assertEqual(plan["strategy"], STRATEGY_TOWER)
            self.assertEqual(len(plan["admitted_segment_ids"]), 4)
            self.assertEqual(len(plan["isolated_segment_ids"]), 2)

            code_exec, report = disp.handle_request("POST", "/api/v1/argon/recovery/execute", body)
            self.assertEqual(code_exec, 200, report)
            self.assertFalse(report["deduplicated"])
            self.assertEqual(report["model"]["equivalence_delta"], 0.0)
            rev = report["ledger_receipt"]["revision"]

            code_again, again = disp.handle_request("POST", "/api/v1/argon/recovery/execute", body)
            self.assertEqual(code_again, 200)
            self.assertTrue(again["deduplicated"])
            self.assertEqual(again["ledger_receipt"]["revision"], rev)

            code_ledger, ledger = disp.handle_request(
                "GET", "/api/v1/argon/recovery/ledger?incident_id=http-recovery-1"
            )
            self.assertEqual(code_ledger, 200)
            self.assertEqual(len(ledger["segments"]), 7)
            self.assertEqual(ledger["warning_count"], 760)

            code_w, warnings = disp.handle_request(
                "GET", "/api/v1/argon/warnings?incident_id=http-recovery-1&level=ALARM&limit=5"
            )
            self.assertEqual(code_w, 200)
            self.assertEqual(warnings["count"], 5)
            self.assertTrue(all(w["level"] == "ALARM" for w in warnings["warnings"]))

            pub_body = json.dumps({
                "rule_version": "asu-crude-argon-v3-http",
                "expected_revision": rev,
                "learning_rate": 0.01,
            }).encode()
            code_pub, state = disp.handle_request("POST", "/api/v1/argon/policies/publish", pub_body)
            self.assertEqual(code_pub, 200, state)
            self.assertEqual(state["rule_version"], "asu-crude-argon-v3-http")

            code_404, missing = disp.handle_request("GET", "/api/v1/argon/recovery/ledger")
            self.assertEqual(code_404, 200)  # list view when no incident id
            self.assertIn("incidents", missing)
        finally:
            pipe.close()

    def test_cli_recover_demo_then_cached_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli_demo"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["recover", "--demo", "--out-dir", str(out), "--no-perf"])
            self.assertEqual(rc, 0, buf.getvalue()[-2000:])
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["demo_status"], "ok")
            self.assertTrue(all(payload["checks"].values()), payload["checks"])
            self.assertTrue((out / "recovery_ledger.json").exists())
            self.assertTrue((out / "recovery_warnings.json").exists())
            self.assertTrue((out / "argon_recovery.sqlite3").exists())

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["recovery", "--out-dir", str(out), "--no-perf"])
            self.assertEqual(rc2, 0, buf2.getvalue()[-2000:])
            cached = json.loads(buf2.getvalue())
            self.assertEqual(cached["demo_status"], "ok_cached")
            self.assertTrue(cached["deduplicated"])

    def test_cli_recover_from_scenario_json(self) -> None:
        scenario_path = Path(__file__).parent / "fixtures" / "recovery_small_scenario.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scenario_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "recover", "--scenario", str(scenario_path),
                    "--out-dir", str(out),
                ])
            self.assertEqual(rc, 0, buf.getvalue()[-2000:])
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["mode"], "scenario")
            report = payload["report"]
            self.assertTrue(report["checks"]["equivalence_within_tolerance"])
            self.assertIn("healthy-y", report["plan"]["admitted_segment_ids"])
            self.assertIn("drift-x", report["plan"]["isolated_segment_ids"])


class TestRecoveryPerformanceBudget(unittest.TestCase):
    def test_thousand_readings_within_two_x_production(self) -> None:
        scenario = build_incident_scenario(seed=2611)
        config = RecoveryConfig()
        budget = measure_recovery_budget(
            scenario,
            request_factory=lambda incident_id: build_demo_request(
                scenario, strategy="auto", config=config, incident_id=incident_id
            ),
            config=config,
        )
        self.assertGreaterEqual(budget.items, 1000)
        self.assertLessEqual(budget.time_ratio, 2.0, msg=f"time ratio {budget.time_ratio}")
        self.assertLessEqual(budget.memory_ratio, 2.0, msg=f"memory ratio {budget.memory_ratio}")
        self.assertTrue(budget.within_two_x)


if __name__ == "__main__":
    unittest.main()
