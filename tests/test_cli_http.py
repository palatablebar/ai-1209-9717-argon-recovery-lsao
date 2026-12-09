import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from argon_col_purity.cli import main as cli_main
from argon_col_purity.http_api import ArgonHttpDispatcher, create_http_server
from argon_col_purity.tray_audit_view import ArgonColumnPipeline


class TestCliHttp(unittest.TestCase):
    def test_http_dispatcher_healthz_routes_and_404(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            disp = ArgonHttpDispatcher(pipe)
            code, health = disp.handle_request("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = disp.handle_request("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/argon/batches", paths)

            code_404, err = disp.handle_request("GET", "/api/v1/unknown")
            self.assertEqual(code_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            pipe.close()

    def test_http_dispatcher_batch_commit_state_and_rollback(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            disp = ArgonHttpDispatcher(pipe)
            payload = {
                "batch_id": "http-batch-1",
                "idempotency_key": "http-idem-1",
                "expected_revision": 0,
                "window_start_ms": 1_000,
                "window_end_ms": 5_000,
                "batch_size": 2,
                "pad_to_batch_size": True,
                "records": [
                    {"sample_id": "a", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 2000, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.5, "vapor_load_ratio": 0.95, "choke_label": 0.0},
                    {"sample_id": "b", "tray_index": 2, "shard_id": "s1", "event_ts_ms": 2100, "tray_dp_kpa": 21.5, "argon_purity_pct": 92.2, "vapor_load_ratio": 1.08, "choke_label": 1.0},
                    {"sample_id": "c", "tray_index": 3, "shard_id": "s0", "event_ts_ms": 2200, "tray_dp_kpa": 18.4, "argon_purity_pct": 95.1, "vapor_load_ratio": 0.96, "choke_label": 0.0},
                ],
            }
            code, summary = disp.handle_request("POST", "/api/v1/argon/batches", json.dumps(payload).encode("utf-8"))
            self.assertEqual(code, 200)
            self.assertEqual(summary["status"], "COMMITTED")

            s_code, state = disp.handle_request("GET", "/api/v1/argon/state")
            self.assertEqual(s_code, 200)
            self.assertEqual(state["revision"], summary["committed_revision"])

            rb_code, rb = disp.handle_request(
                "POST",
                "/api/v1/argon/policies/rollback",
                json.dumps({"target_revision": 0, "reason": "http_retract"}).encode("utf-8"),
            )
            self.assertEqual(rb_code, 200)
            self.assertIn("http-batch-1", rb["frozen_batch_ids"])

            a_code, audit = disp.handle_request("GET", "/api/v1/argon/audit")
            self.assertEqual(a_code, 200)
            self.assertIn("http-batch-1", audit["frozen_batches"])
        finally:
            pipe.close()

    def test_http_dispatcher_rejects_future_leak_and_conflict(self) -> None:
        pipe = ArgonColumnPipeline(":memory:")
        try:
            disp = ArgonHttpDispatcher(pipe)
            bad_win = {
                "batch_id": "bad-win",
                "window_start_ms": 1_000,
                "window_end_ms": 2_000,
                "records": [{"sample_id": "f", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 3_000, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0}],
            }
            code, err = disp.handle_request("POST", "/api/v1/argon/batches", json.dumps(bad_win).encode("utf-8"))
            self.assertEqual(code, 422)
            self.assertEqual(err["error"], "intake_validation_error")

            stale = {
                "batch_id": "stale-rev",
                "expected_revision": 99,
                "window_start_ms": 1_000,
                "window_end_ms": 2_000,
                "records": [{"sample_id": "x", "tray_index": 1, "shard_id": "s0", "event_ts_ms": 1_500, "tray_dp_kpa": 18.0, "argon_purity_pct": 95.0}],
            }
            code_c, err_c = disp.handle_request("POST", "/api/v1/argon/batches", json.dumps(stale).encode("utf-8"))
            self.assertEqual(code_c, 409)
            self.assertEqual(err_c["error"], "ledger_conflict")
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, _, pipe = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_and_fault_replay_commands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_way_parity"]["passed"])

        buf_fuzz = io.StringIO()
        with redirect_stdout(buf_fuzz):
            rc_fuzz = cli_main(["fuzz"])
        self.assertEqual(rc_fuzz, 0)
        fuzz_out = json.loads(buf_fuzz.getvalue())
        self.assertTrue(fuzz_out["passed"])

    def test_cli_bench_command_linear_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "120", "--batch-size", "24"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIsInstance(out["is_linear_ok"], bool)
        self.assertEqual(out["items"], 120)


if __name__ == "__main__":
    unittest.main()
