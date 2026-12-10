"""命令行入口：支持 demo、bench、fault-replay、shift-settle 与 serve 五类运维诊断命令。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from corddip_sync.http_api import create_http_server
from corddip_sync.pipeline import CordDipPipeline
from corddip_sync.roll_ledger.contracts import LedgerConflictError


class CordDipRunner:
    """封装命令行子任务执行逻辑，输出结构化 JSON 便于脚本自动化验收。"""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run_demo(self) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=self.db_path)
        try:
            sample = pipe.load_sample_batch()
            ingest_out = pipe.run_batch(
                batch_id=str(sample["batch_id"]),
                raw_records=list(sample["records"]),
                rule_version=int(sample["rule_version"]),
                micro_batch_size=3,
            )
            parity_out = pipe.run_parity_audit(
                raw_records=list(sample["records"]),
                rule_version=int(sample["rule_version"]),
            )
            return {
                "command": "demo",
                "ingest": ingest_out,
                "parity": {
                    "all_equivalent": parity_out["all_equivalent"],
                    "max_weight_drift": parity_out["max_weight_drift"],
                    "max_bias_drift": parity_out["max_bias_drift"],
                    "max_loss_drift": parity_out["max_loss_drift"],
                },
            }
        finally:
            pipe.close()

    def run_bench(self, items: int, batches: int) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=":memory:")
        try:
            report = pipe.audit.run_linear_benchmark(
                items_per_batch=items,
                batch_count=batches,
                rule_version=1,
            )
            return {"command": "bench", "metrics": asdict(report)}
        finally:
            pipe.close()

    def run_fault_replay(self) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=":memory:")
        try:
            sample = pipe.load_sample_batch()
            records = list(sample["records"])
            rule_ver = int(sample["rule_version"])

            # 1. 五态等价验证
            parity = pipe.run_parity_audit(records, rule_version=rule_ver)

            # 2. 极大偏置方差稳定性验证 (1e9 + delta) 与极小尺度 (1e-120)
            huge_vals = [1e9 + 0.1 * i for i in range(1, 9)]
            huge_moments = pipe.norm.compute_cohort_moments("huge_offset_tension", huge_vals)
            tiny_vals = [1e-120 * i for i in range(1, 7)]
            tiny_moments = pipe.norm.compute_cohort_moments("tiny_scale_delta", tiny_vals)

            # 3. 乐观锁冲突回滚无脏态验证
            first = pipe.run_batch("fault-batch-01", records, rule_version=rule_ver, micro_batch_size=2)
            conflict_caught = False
            try:
                pipe.run_batch(
                    "fault-batch-02",
                    records,
                    rule_version=rule_ver,
                    micro_batch_size=2,
                    expected_lock_rev=0,
                )
            except LedgerConflictError:
                conflict_caught = True
            snap_after_conflict = pipe.accum.buffer_snapshot()
            clean_retry = pipe.run_batch(
                "fault-batch-02",
                records,
                rule_version=rule_ver,
                micro_batch_size=2,
                expected_lock_rev=int(first["lock_rev"]),
            )

            return {
                "command": "fault-replay",
                "five_mode_parity": {
                    "all_equivalent": parity["all_equivalent"],
                    "max_weight_drift": parity["max_weight_drift"],
                    "max_loss_drift": parity["max_loss_drift"],
                },
                "extreme_offset_check": {
                    "mean": huge_moments.mean,
                    "variance": round(huge_moments.variance, 8),
                    "expected_variance": 0.0525,
                    "tiny_scale_rescaled": tiny_moments.extreme_scale_rescaled,
                },
                "conflict_rollback_check": {
                    "conflict_caught": conflict_caught,
                    "buffer_cleared_after_conflict": snap_after_conflict.pending_samples == 0,
                    "retry_lock_rev": clean_retry["lock_rev"],
                },
            }
        finally:
            pipe.close()

    def run_serve(self, host: str, port: int) -> None:
        pipe = CordDipPipeline(db_path=self.db_path)
        server = create_http_server(pipe, host=host, port=port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()

    def run_shift_settle(self) -> dict[str, object]:
        """班次分段上报演练：乱序分段、重复复测、坏读数、崩溃续跑与整批对拍。"""
        anchor = CordDipPipeline(db_path=":memory:")
        try:
            sample = anchor.load_sample_batch()
        finally:
            anchor.close()
        rule_ver = int(sample["rule_version"])
        base_rows = [dict(r) for r in sample["records"]]

        # 构造对抗性上报流：精确重复、同号复测（新时间戳不同剥离力）、坏读数
        dup_exact = dict(base_rows[0])
        retest = dict(base_rows[1])
        retest["event_ts"] = int(retest["event_ts"]) + 120
        retest["peel_force_n"] = 130.4
        bad = dict(base_rows[2])
        bad["sample_id"] = "R01-OV2-BAD99"
        bad["peel_force_n"] = float("nan")
        stream = base_rows + [dup_exact, retest, bad]
        # 期望口径：7 个唯一有效读数 + 1 个终结坏读数 = 8
        expected_samples = 8

        seg_count = 4
        segments: list[list[dict[str, object]]] = [[] for _ in range(seg_count)]
        for idx, row in enumerate(stream):
            segments[idx % seg_count].append(row)
        # 乱序到达：2,0,3,1；前两段在进程 A，后两段在进程 B（模拟中断续跑）
        arrival = [2, 0, 3, 1]

        segment_log: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "shift_ledger.sqlite3"
            pipe_a = CordDipPipeline(db_path=db_file)
            try:
                for seg_idx in arrival[:2]:
                    out = pipe_a.run_segment(
                        batch_id="shift-2026-01",
                        segment_id=f"seg-{seg_idx}",
                        raw_records=segments[seg_idx],
                        rule_version=rule_ver,
                        expected_segments=seg_count,
                        expected_samples=expected_samples,
                    )
                    segment_log.append(_segment_log_entry(seg_idx, out))
            finally:
                pipe_a.close()  # 模拟班次上报中断

            pipe_b = CordDipPipeline(db_path=db_file)
            try:
                resumed = pipe_b.session_status("shift-2026-01")
                for seg_idx in arrival[2:]:
                    out = pipe_b.run_segment(
                        batch_id="shift-2026-01",
                        segment_id=f"seg-{seg_idx}",
                        raw_records=segments[seg_idx],
                        rule_version=rule_ver,
                        expected_segments=seg_count,
                        expected_samples=expected_samples,
                    )
                    segment_log.append(_segment_log_entry(seg_idx, out))
                settled_out = out

                # 结算段重试：不得重复结算
                retry_out = pipe_b.run_segment(
                    batch_id="shift-2026-01",
                    segment_id=f"seg-{arrival[-1]}",
                    raw_records=segments[arrival[-1]],
                    rule_version=rule_ver,
                    expected_segments=seg_count,
                    expected_samples=expected_samples,
                )
                # 结算后迟到复测段：忽略且检查点不变
                late_out = pipe_b.run_segment(
                    batch_id="shift-2026-01",
                    segment_id="seg-late-retest",
                    raw_records=[dict(base_rows[3])],
                    rule_version=rule_ver,
                )
                final_status = pipe_b.session_status("shift-2026-01")
                checkpoint_rows = pipe_b.ledger.count_checkpoints(rule_ver)
            finally:
                pipe_b.close()

        # 整批参照：同一上报流一次性提交
        ref = CordDipPipeline(db_path=":memory:")
        try:
            one_shot = ref.run_batch(
                batch_id="shift-2026-01-oneshot",
                raw_records=stream,
                rule_version=rule_ver,
                micro_batch_size=3,
            )
        finally:
            ref.close()

        weight_drift = max(
            abs(settled_out["weights_after"][i] - one_shot["step"]["weights_after"][i])
            for i in range(4)
        )
        bias_drift = abs(settled_out["bias_after"] - one_shot["step"]["bias_after"])
        loss_drift = abs(settled_out["step"]["mean_loss"] - one_shot["step"]["mean_loss"])

        return {
            "command": "shift-settle",
            "arrival_order": arrival,
            "resumed_session_after_interrupt": {
                "received_segments": resumed["received_segments"],
                "unique_valid_samples": resumed["unique_valid_samples"],
                "invalid_terminal_samples": resumed["invalid_terminal_samples"],
            },
            "segment_decisions": segment_log,
            "settle_retry": {
                "replayed_from_receipt": retry_out["replayed_from_receipt"],
                "checkpoint_id": retry_out["checkpoint_id"],
                "same_checkpoint": retry_out["checkpoint_id"] == settled_out["checkpoint_id"],
            },
            "late_retest_after_settle": {
                "late_ignored": late_out["late_ignored"],
                "checkpoint_id": late_out["checkpoint_id"],
            },
            "checkpoint_rows_after_retries": checkpoint_rows,
            "final_session": {
                "status": final_status["status"],
                "unique_valid_samples": final_status["unique_valid_samples"],
                "invalid_terminal_samples": final_status["invalid_terminal_samples"],
                "duplicate_samples": final_status["duplicate_samples"],
                "settle_reason": final_status["settle_reason"],
                "invalid_marks": final_status["invalid_marks"],
            },
            "parity_vs_one_shot": {
                "all_equivalent": weight_drift == 0.0 and bias_drift == 0.0 and loss_drift == 0.0,
                "max_weight_drift": weight_drift,
                "max_bias_drift": bias_drift,
                "max_loss_drift": loss_drift,
                "samples_applied_segmented": settled_out["step"]["samples_applied"],
                "samples_applied_one_shot": one_shot["step"]["samples_applied"],
            },
        }

    def run_shift_bench(self, items: int, segments: int) -> dict[str, object]:
        """分段模式与整批模式的时延、峰值内存对比评测。"""
        pipe = CordDipPipeline(db_path=":memory:")
        try:
            rule = pipe.ledger.fetch_rule_revision(1)
            rows = pipe.audit._synthesize_records(items, rule.watermark_ts, 771)
        finally:
            pipe.close()

        one_shot_pipe = CordDipPipeline(db_path=":memory:")
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            one_shot_pipe.run_batch("bench-oneshot", rows, rule_version=1, micro_batch_size=16)
            one_shot_ms = (time.perf_counter() - t0) * 1000.0
            _, one_shot_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        finally:
            one_shot_pipe.close()

        seg_pipe = CordDipPipeline(db_path=":memory:")
        try:
            seg_lists: list[list[dict[str, object]]] = [[] for _ in range(segments)]
            for idx, row in enumerate(rows):
                seg_lists[idx % segments].append(dict(row))
            tracemalloc.start()
            latencies: list[float] = []
            for idx, seg_rows in enumerate(seg_lists):
                t0 = time.perf_counter()
                seg_pipe.run_segment(
                    batch_id="bench-segmented",
                    segment_id=f"bench-seg-{idx}",
                    raw_records=seg_rows,
                    rule_version=1,
                    micro_batch_size=16,
                    expected_segments=segments,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
            _, seg_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        finally:
            seg_pipe.close()

        return {
            "command": "shift-bench",
            "items": items,
            "segments": segments,
            "one_shot_ms": round(one_shot_ms, 3),
            "one_shot_peak_kb": round(one_shot_peak / 1024.0, 2),
            "segment_max_ms": round(max(latencies), 3),
            "segment_settle_ms": round(latencies[-1], 3),
            "segmented_peak_kb": round(seg_peak / 1024.0, 2),
            "peak_ratio": round(seg_peak / max(1, one_shot_peak), 3),
            "settle_latency_ratio": round(latencies[-1] / max(1e-6, one_shot_ms), 3),
        }


def _segment_log_entry(seg_idx: int, out: dict[str, object]) -> dict[str, object]:
    return {
        "segment_id": f"seg-{seg_idx}",
        "status": out["session"]["status"],
        "settled": out["settlement"]["settled"],
        "release_decision": out["settlement"]["release_decision"],
        "reason": out["settlement"]["reason"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corddip_sync.cli",
        description="尼龙帘子布浸胶热定型粘合剥离力微批梯度累积与数值对齐工具",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("CORDDIP_DB_PATH", ":memory:"),
        help="SQLite 账本文件路径（默认 :memory:）",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="加载样例浸胶批次执行训练与五态对拍")

    bench_p = sub.add_parser("bench", help="运行 O(N) 吞吐、P95 延迟与内存峰值评测")
    bench_p.add_argument("--items", type=int, default=120, help="单批样本数")
    bench_p.add_argument("--batches", type=int, default=8, help="评测批次数")

    sub.add_parser("fault-replay", help="执行五态等价、大偏置方差与乐观锁回滚重放")

    sub.add_parser(
        "shift-settle",
        help="班次分段上报演练：乱序分段、同号复测、坏读数、中断续跑与整批对拍",
    )

    shift_bench_p = sub.add_parser(
        "shift-bench", help="分段模式与整批模式的时延、峰值内存对比评测"
    )
    shift_bench_p.add_argument("--items", type=int, default=240, help="班次样本总数")
    shift_bench_p.add_argument("--segments", type=int, default=6, help="分段数量")

    serve_p = sub.add_parser("serve", help="启动纯标准库 HTTP 诊断服务")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runner = CordDipRunner(db_path=args.db)
    if args.subcommand == "serve":
        runner.run_serve(args.host, args.port)
        return 0
    if args.subcommand == "demo":
        output = runner.run_demo()
    elif args.subcommand == "bench":
        output = runner.run_bench(items=args.items, batches=args.batches)
    elif args.subcommand == "fault-replay":
        output = runner.run_fault_replay()
    elif args.subcommand == "shift-settle":
        output = runner.run_shift_settle()
    elif args.subcommand == "shift-bench":
        output = runner.run_shift_bench(items=args.items, segments=args.segments)
    else:
        raise ValueError(f"unsupported subcommand: {args.subcommand}")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
