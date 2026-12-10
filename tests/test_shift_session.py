"""M8 shift_session 与分段接入集成测试：任意切分乱序等价、同号复测去重、
坏读数终结、中断续跑、幂等结算、系统结算裁决与时延/内存不回归。"""

from __future__ import annotations

import json
import math
import tempfile
import time
import tracemalloc
import unittest
from http import HTTPStatus
from pathlib import Path

from corddip_sync.http_api import CordDipHttpApp
from corddip_sync.pipeline import CordDipPipeline
from corddip_sync.roll_ledger.contracts import SegmentConflictError

WATERMARK = 1735689600


def _row(idx: int, roll: str | None = None, peel: float | None = None) -> dict[str, object]:
    return {
        "sample_id": f"S-{idx:03d}",
        "roll_id": roll or f"ROLL-{idx % 4:02d}",
        "oven_id": f"OVEN-{idx % 3}",
        "cord_grade": "NY66-1400D2",
        "event_ts": WATERMARK - 600 - idx * 30,
        "rfl_solids_pct": 19.2 + 0.1 * (idx % 7),
        "stretch_tension_n": 140.0 + 0.7 * (idx % 9),
        "oven_zone_temp_c": 218.0 + 0.4 * (idx % 6),
        "dwell_time_sec": 48.0 + 0.3 * (idx % 5),
        "peel_force_n": peel if peel is not None else 126.0 + 0.9 * (idx % 11),
        "slot_mask": 1,
    }


def _rows(count: int) -> list[dict[str, object]]:
    return [_row(i) for i in range(count)]


def _split_round_robin(rows: list[dict[str, object]], k: int) -> list[list[dict[str, object]]]:
    segments: list[list[dict[str, object]]] = [[] for _ in range(k)]
    for idx, row in enumerate(rows):
        segments[idx % k].append(row)
    return segments


def _run_segmented(
    pipe: CordDipPipeline,
    batch_id: str,
    segments: list[list[dict[str, object]]],
    arrival: list[int] | None = None,
    **kwargs: object,
) -> dict[str, object]:
    order = arrival if arrival is not None else list(range(len(segments)))
    settled: dict[str, object] | None = None
    for seg_idx in order:
        out = pipe.run_segment(
            batch_id=batch_id,
            segment_id=f"seg-{seg_idx:03d}",
            raw_records=segments[seg_idx],
            rule_version=1,
            **kwargs,
        )
        if out["settlement"]["settled"]:
            settled = out
    if settled is None:
        raise AssertionError("segmented run did not settle")
    return settled


class TestSegmentedEquivalence(unittest.TestCase):
    def test_out_of_order_segments_match_one_shot_bit_exact(self) -> None:
        rows = _rows(24)
        one_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(one_pipe.close)
        one_shot = one_pipe.run_batch("b-one", rows, rule_version=1, micro_batch_size=3)

        seg_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(seg_pipe.close)
        segments = _split_round_robin(rows, 5)
        settled = _run_segmented(
            seg_pipe, "b-seg", segments, arrival=[3, 0, 4, 1, 2], expected_segments=5
        )
        for i in range(4):
            self.assertEqual(
                settled["weights_after"][i], one_shot["step"]["weights_after"][i]
            )
        self.assertEqual(settled["bias_after"], one_shot["step"]["bias_after"])
        self.assertEqual(settled["step"]["mean_loss"], one_shot["step"]["mean_loss"])
        self.assertEqual(
            settled["step"]["samples_applied"], one_shot["step"]["samples_applied"]
        )

    def test_arbitrary_segment_splits_match_one_shot(self) -> None:
        rows = _rows(18)
        one_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(one_pipe.close)
        one_shot = one_pipe.run_batch("b-one-split", rows, rule_version=1)
        ref_weights = one_shot["step"]["weights_after"]

        for seg_count in (1, 2, 3, 7, 18, 25):  # 25 > 18 条记录，含空分段
            seg_pipe = CordDipPipeline(db_path=":memory:")
            self.addCleanup(seg_pipe.close)
            segments = _split_round_robin(rows, seg_count)
            settled = _run_segmented(
                seg_pipe, f"b-split-{seg_count}", segments, expected_segments=seg_count
            )
            self.assertEqual(
                tuple(settled["weights_after"]),
                tuple(ref_weights),
                f"segment_count={seg_count} weights diverged",
            )
            self.assertEqual(settled["bias_after"], one_shot["step"]["bias_after"])

    def test_pipeline_segmented_parity_helper_reports_zero_drift(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        rows = _rows(20)
        dup = dict(rows[3])
        report = pipe.run_segmented_parity(rows + [dup], rule_version=1, segment_count=4)
        self.assertTrue(report["all_equivalent"])
        self.assertEqual(report["max_weight_drift"], 0.0)
        self.assertEqual(report["max_loss_drift"], 0.0)


class TestDuplicateAndBadReadings(unittest.TestCase):
    def test_same_sample_retest_counts_once_regardless_of_arrival_order(self) -> None:
        rows = _rows(12)
        original = dict(rows[5])
        retest = dict(rows[5])
        retest["event_ts"] = int(retest["event_ts"]) + 300
        retest["peel_force_n"] = 139.5

        outcomes = []
        for first, second in ((original, retest), (retest, original)):
            pipe = CordDipPipeline(db_path=":memory:")
            self.addCleanup(pipe.close)
            seg_a = rows[:6] + [first]
            seg_b = rows[6:] + [second]
            settled = _run_segmented(
                pipe,
                f"b-dup-{first is retest}",
                [seg_a, seg_b],
                expected_segments=2,
            )
            outcomes.append(settled)
            self.assertEqual(settled["session"]["unique_valid_samples"], 12)
            # 同号共上报 3 次（原始 + 两个复测版本），仅 1 条计入训练
            self.assertEqual(settled["session"]["duplicate_samples"], 2)
            self.assertEqual(settled["step"]["samples_applied"], 12)

        # 两种到达顺序结算权重逐位一致（event_ts 较新的复测读数胜出）
        for i in range(4):
            self.assertEqual(outcomes[0]["weights_after"][i], outcomes[1]["weights_after"][i])
        self.assertEqual(outcomes[0]["bias_after"], outcomes[1]["bias_after"])

        # 与整批去重结果一致
        ref_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(ref_pipe.close)
        one_shot = ref_pipe.run_batch(
            "b-dup-ref", rows + [original, retest], rule_version=1
        )
        for i in range(4):
            self.assertEqual(outcomes[0]["weights_after"][i], one_shot["step"]["weights_after"][i])

    def test_one_shot_intake_dedups_same_sample_readings(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        rows = _rows(8)
        dup_exact = dict(rows[2])
        retest_newer = dict(rows[2])
        retest_newer["event_ts"] = int(retest_newer["event_ts"]) + 60
        retest_newer["peel_force_n"] = 131.1
        out = pipe.run_batch("b-dedup", rows + [dup_exact, retest_newer], rule_version=1)
        stats = out["intake_stats"]
        self.assertEqual(stats["valid_kept"], 8)
        self.assertEqual(stats["duplicate_dropped"], 2)
        self.assertEqual(out["step"]["samples_applied"], 8)

    def test_bad_reading_neither_trains_nor_blocks_settlement(self) -> None:
        rows = _rows(10)
        bad = _row(100)
        bad["peel_force_n"] = math.nan
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        segments = _split_round_robin(rows + [bad], 3)
        settled = _run_segmented(
            pipe, "b-bad", segments, expected_segments=3, expected_samples=11
        )
        # 坏读数记为终结标记计入完备度，但不参与训练
        self.assertEqual(settled["session"]["invalid_terminal_samples"], 1)
        self.assertEqual(settled["step"]["samples_applied"], 10)
        self.assertIn("excluded_invalid=1", settled["settlement"]["reason"])

        status = pipe.session_status("b-bad")
        self.assertEqual(status["status"], "SETTLED")
        self.assertEqual(
            status["invalid_marks"],
            [{"sample_id": "S-100", "reason": "non_finite_reading"}],
        )

    def test_valid_retest_after_bad_reading_trains_exactly_once(self) -> None:
        rows = _rows(9)
        bad = _row(50)
        bad["peel_force_n"] = float("inf")
        good = _row(50)
        good["peel_force_n"] = 128.5

        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        first = pipe.run_segment(
            batch_id="b-retest",
            segment_id="seg-0",
            raw_records=rows[:5] + [bad],
            rule_version=1,
            expected_segments=2,
            expected_samples=10,
        )
        self.assertFalse(first["settlement"]["settled"])
        self.assertEqual(first["session"]["invalid_terminal_samples"], 1)

        settled = pipe.run_segment(
            batch_id="b-retest",
            segment_id="seg-1",
            raw_records=rows[5:] + [good],
            rule_version=1,
            expected_segments=2,
            expected_samples=10,
        )
        self.assertTrue(settled["settlement"]["settled"])
        self.assertEqual(settled["session"]["invalid_terminal_samples"], 0)
        self.assertEqual(settled["session"]["unique_valid_samples"], 10)
        self.assertEqual(settled["step"]["samples_applied"], 10)

        ref_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(ref_pipe.close)
        one_shot = ref_pipe.run_batch("b-retest-ref", rows + [good], rule_version=1)
        for i in range(4):
            self.assertEqual(
                settled["weights_after"][i], one_shot["step"]["weights_after"][i]
            )


class TestCrashResumeAndIdempotency(unittest.TestCase):
    def test_crash_resume_continues_from_persisted_progress(self) -> None:
        rows = _rows(16)
        segments = _split_round_robin(rows, 4)
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "ledger.sqlite3"
            pipe_a = CordDipPipeline(db_path=db_file)
            for idx in (0, 1):
                pipe_a.run_segment(
                    batch_id="b-crash",
                    segment_id=f"seg-{idx}",
                    raw_records=segments[idx],
                    rule_version=1,
                    expected_segments=4,
                )
            pipe_a.close()  # 模拟中断

            pipe_b = CordDipPipeline(db_path=db_file)
            self.addCleanup(pipe_b.close)
            resumed = pipe_b.session_status("b-crash")
            self.assertEqual(resumed["received_segments"], 2)
            self.assertEqual(resumed["unique_valid_samples"], 8)

            settled = _run_segmented(
                pipe_b, "b-crash", segments, arrival=[2, 3], expected_segments=4
            )
            # 重开进程后段回执仍幂等：重复投递已收段不重复计数
            replay = pipe_b.run_segment(
                batch_id="b-crash",
                segment_id="seg-0",
                raw_records=segments[0],
                rule_version=1,
                expected_segments=4,
            )
            self.assertTrue(replay["replayed_from_receipt"])
            self.assertEqual(replay["session"]["received_segments"], 4)

        ref_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(ref_pipe.close)
        one_shot = ref_pipe.run_batch("b-crash-ref", rows, rule_version=1)
        for i in range(4):
            self.assertEqual(settled["weights_after"][i], one_shot["step"]["weights_after"][i])

    def test_retry_of_settling_segment_never_double_settles(self) -> None:
        rows = _rows(9)
        segments = _split_round_robin(rows, 3)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        settled = _run_segmented(pipe, "b-idem", segments, expected_segments=3)
        ckpt_count = pipe.ledger.count_checkpoints(1)

        for _ in range(3):
            retry = pipe.run_segment(
                batch_id="b-idem",
                segment_id="seg-002",
                raw_records=segments[2],
                rule_version=1,
                expected_segments=3,
            )
            self.assertTrue(retry["replayed_from_receipt"])
            self.assertEqual(retry["checkpoint_id"], settled["checkpoint_id"])
        self.assertEqual(pipe.ledger.count_checkpoints(1), ckpt_count)

    def test_replay_token_heals_session_settled_state_after_crash(self) -> None:
        rows = _rows(8)
        segments = _split_round_robin(rows, 2)
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "ledger-heal.sqlite3"
            pipe = CordDipPipeline(db_path=db_file)
            settled = _run_segmented(pipe, "b-heal", segments, expected_segments=2)
            # 故障注入：结算检查点已提交但会话状态未落盘（模拟结算间隙崩溃）
            pipe.ledger._conn.execute(
                "UPDATE batch_sessions SET status = 'OPEN' WHERE batch_id = 'b-heal'"
            )
            pipe.ledger._conn.commit()
            pipe.close()

            reopened = CordDipPipeline(db_path=db_file)
            self.addCleanup(reopened.close)
            retry = reopened.run_segment(
                batch_id="b-heal",
                segment_id="seg-001",
                raw_records=segments[1],
                rule_version=1,
                expected_segments=2,
            )
            self.assertTrue(retry["settlement"]["settled"])
            self.assertEqual(retry["checkpoint_id"], settled["checkpoint_id"])
            self.assertEqual(reopened.session_status("b-heal")["status"], "SETTLED")
            self.assertEqual(reopened.ledger.count_checkpoints(1), 1)

    def test_late_segment_after_settle_is_ignored(self) -> None:
        rows = _rows(6)
        segments = _split_round_robin(rows, 2)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        settled = _run_segmented(pipe, "b-late", segments, expected_segments=2)

        late = pipe.run_segment(
            batch_id="b-late",
            segment_id="seg-late",
            raw_records=[_row(900)],
            rule_version=1,
        )
        self.assertTrue(late["late_ignored"])
        self.assertEqual(late["checkpoint_id"], settled["checkpoint_id"])
        self.assertEqual(pipe.ledger.count_checkpoints(1), 1)
        status = pipe.session_status("b-late")
        self.assertEqual(status["unique_valid_samples"], 6)


class TestSettlementPolicy(unittest.TestCase):
    def test_system_defers_release_until_declared_plan_complete(self) -> None:
        rows = _rows(12)
        segments = _split_round_robin(rows, 3)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        for idx in (0, 1):
            out = pipe.run_segment(
                batch_id="b-defer",
                segment_id=f"seg-{idx}",
                raw_records=segments[idx],
                rule_version=1,
                expected_segments=3,
            )
            self.assertFalse(out["settlement"]["settled"])
            self.assertEqual(out["settlement"]["release_decision"], "deferred")
            self.assertIn("awaiting completion", out["settlement"]["reason"])
            self.assertIsNone(pipe.ledger.latest_checkpoint(1))

        final = pipe.run_segment(
            batch_id="b-defer",
            segment_id="seg-2",
            raw_records=segments[2],
            rule_version=1,
            expected_segments=3,
        )
        self.assertTrue(final["settlement"]["settled"])
        self.assertEqual(final["settlement"]["release_decision"], "evaluated")
        self.assertFalse(final["settlement"]["provisional"])
        self.assertIn("declared plan complete", final["settlement"]["reason"])
        self.assertIn("outstanding retests are duplicates", final["settlement"]["reason"])

    def test_system_waits_without_plan_and_settles_on_final_segment(self) -> None:
        rows = _rows(6)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        out = pipe.run_segment(
            batch_id="b-noplan", segment_id="seg-0", raw_records=rows[:3], rule_version=1
        )
        self.assertFalse(out["settlement"]["settled"])
        self.assertIn("no completion plan declared", out["settlement"]["reason"])

        final = pipe.run_segment(
            batch_id="b-noplan",
            segment_id="seg-1",
            raw_records=rows[3:],
            rule_version=1,
            final_segment=True,
        )
        self.assertTrue(final["settlement"]["settled"])
        self.assertIn("final segment", final["settlement"]["reason"])

    def test_force_settle_is_flagged_provisional_with_reason(self) -> None:
        rows = _rows(10)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        out = pipe.run_segment(
            batch_id="b-force",
            segment_id="seg-0",
            raw_records=rows[:4],
            rule_version=1,
            expected_segments=3,
            expected_samples=10,
            force_settle=True,
        )
        self.assertTrue(out["settlement"]["settled"])
        self.assertTrue(out["settlement"]["provisional"])
        self.assertIn("operator_forced_settlement", out["settlement"]["reason"])
        self.assertIn("premature settlement may misjudge release", out["settlement"]["reason"])
        self.assertEqual(out["step"]["samples_applied"], 4)

    def test_final_segment_with_incomplete_plan_is_provisional(self) -> None:
        rows = _rows(10)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        out = pipe.run_segment(
            batch_id="b-early-final",
            segment_id="seg-0",
            raw_records=rows[:6],
            rule_version=1,
            expected_samples=10,
            final_segment=True,
        )
        self.assertTrue(out["settlement"]["settled"])
        self.assertTrue(out["settlement"]["provisional"])
        self.assertIn("incomplete plan", out["settlement"]["reason"])

    def test_segment_payload_conflict_is_rejected(self) -> None:
        rows = _rows(6)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        pipe.run_segment(
            batch_id="b-conflict",
            segment_id="seg-0",
            raw_records=rows[:3],
            rule_version=1,
            expected_segments=2,
        )
        with self.assertRaises(SegmentConflictError):
            pipe.run_segment(
                batch_id="b-conflict",
                segment_id="seg-0",
                raw_records=rows[3:],
                rule_version=1,
                expected_segments=2,
            )

    def test_one_shot_batch_id_colliding_with_session_is_rejected(self) -> None:
        rows = _rows(6)
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        pipe.run_segment(
            batch_id="b-shared",
            segment_id="seg-0",
            raw_records=rows[:3],
            rule_version=1,
            expected_segments=2,
        )
        with self.assertRaises(ValueError):
            pipe.run_batch("b-shared", rows, rule_version=1)

    def test_mid_session_roll_retraction_is_absorbed_at_settle(self) -> None:
        rows = _rows(12)
        segments = _split_round_robin(rows, 2)
        seg_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(seg_pipe.close)
        seg_pipe.run_segment(
            batch_id="b-retract",
            segment_id="seg-0",
            raw_records=segments[0],
            rule_version=1,
            expected_segments=2,
        )
        seg_pipe.retract_roll("ROLL-01", rule_version=1)
        settled = seg_pipe.run_segment(
            batch_id="b-retract",
            segment_id="seg-1",
            raw_records=segments[1],
            rule_version=1,
            expected_segments=2,
        )
        self.assertTrue(settled["settlement"]["settled"])

        ref_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(ref_pipe.close)
        ref_pipe.retract_roll("ROLL-01", rule_version=1)
        one_shot = ref_pipe.run_batch("b-retract-ref", rows, rule_version=1)
        for i in range(4):
            self.assertEqual(
                settled["weights_after"][i], one_shot["step"]["weights_after"][i]
            )
        self.assertEqual(
            settled["step"]["samples_applied"], one_shot["step"]["samples_applied"]
        )


class TestHttpAndPerformance(unittest.TestCase):
    def test_http_segment_flow_and_session_status_route(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        app = CordDipHttpApp(pipe)
        rows = _rows(8)
        segments = _split_round_robin(rows, 2)

        c1, r1 = app.dispatch(
            "POST",
            "/v1/dip/ingest",
            json.dumps(
                {
                    "batch_id": "b-http",
                    "segment_id": "seg-0",
                    "records": segments[0],
                    "rule_version": 1,
                    "expected_segments": 2,
                }
            ).encode("utf-8"),
        )
        self.assertEqual(c1, HTTPStatus.OK)
        self.assertEqual(r1["mode"], "segmented")
        self.assertFalse(r1["settlement"]["settled"])

        c_st, st = app.dispatch("GET", "/v1/dip/session/status?batch_id=b-http")
        self.assertEqual(c_st, HTTPStatus.OK)
        self.assertEqual(st["status"], "OPEN")
        self.assertEqual(st["received_segments"], 1)

        c2, r2 = app.dispatch(
            "POST",
            "/v1/dip/ingest",
            json.dumps(
                {
                    "batch_id": "b-http",
                    "segment_id": "seg-1",
                    "records": segments[1],
                    "rule_version": 1,
                    "expected_segments": 2,
                }
            ).encode("utf-8"),
        )
        self.assertEqual(c2, HTTPStatus.OK)
        self.assertTrue(r2["settlement"]["settled"])
        self.assertIn("checkpoint_id", r2)

        # 同段号不同载荷 -> 409 段冲突
        c3, err = app.dispatch(
            "POST",
            "/v1/dip/ingest",
            json.dumps(
                {"batch_id": "b-http", "segment_id": "seg-0", "records": rows, "rule_version": 1}
            ).encode("utf-8"),
        )
        self.assertEqual(c3, HTTPStatus.CONFLICT)
        self.assertEqual(err["code"], "SEGMENT_CONFLICT")

    def test_peak_memory_and_latency_do_not_regress_vs_one_shot(self) -> None:
        rows = _rows(240)

        one_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(one_pipe.close)
        tracemalloc.start()
        t0 = time.perf_counter()
        one_pipe.run_batch("b-perf-one", rows, rule_version=1, micro_batch_size=16)
        one_shot_ms = (time.perf_counter() - t0) * 1000.0
        _, one_shot_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        seg_pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(seg_pipe.close)
        segments = _split_round_robin(rows, 6)
        tracemalloc.start()
        latencies: list[float] = []
        for idx, seg_rows in enumerate(segments):
            t0 = time.perf_counter()
            seg_pipe.run_segment(
                batch_id="b-perf-seg",
                segment_id=f"seg-{idx}",
                raw_records=seg_rows,
                rule_version=1,
                micro_batch_size=16,
                expected_segments=6,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
        _, seg_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 峰值内存不得上升（实测约 0.8x，留 5% 余量防抖动）
        self.assertLessEqual(seg_peak, one_shot_peak * 1.05)
        # 结算调用时延与整批同阶（实测约 1.0x，宽松上限捕捉算法级回归）
        self.assertLessEqual(latencies[-1], one_shot_ms * 2.0)
        self.assertLessEqual(max(latencies), one_shot_ms * 2.0)


if __name__ == "__main__":
    unittest.main()
