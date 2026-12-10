"""M8 班次分段上报会话协调、整批共用训练核心与系统结算裁决服务。

设计要点：
1. `run_training_core` 是一次性批次（pipeline.run_batch）与班次分段会话结算
   共用的同一训练核心，保证两条路径的梯度、裁剪与检查点数值逐位一致。
2. 分段到达的有效读数经接入层统一分类后持久化到账本；结算时按规范键读出
   并重放接入层，吸收会话期间的迟到卷撤回，得到与整批提交相同的有效集。
3. 结算时机由系统依据声明计划（expected_segments / expected_samples）裁决：
   计划齐备即结算，不为复测重复读数等待；坏读数记为终结标记计入完备度，
   不阻塞结算也不参与训练；人工强制结算标记为 provisional 并记录依据。
"""

from __future__ import annotations

from typing import Mapping, Sequence

from corddip_sync.delam_guard.service import DelamGuardService
from corddip_sync.fabric_intake.contracts import DipSampleRecord
from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.oven_reduce.service import OvenReduceService
from corddip_sync.peel_accum.service import PeelAccumService
from corddip_sync.roll_ledger.contracts import (
    BatchSessionState,
    RollCheckpoint,
    SegmentConflictError,
    SegmentReceipt,
)
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import SegmentIngestResult, SettlementDecision, TrainingCoreResult


def run_training_core(
    *,
    norm: LatexNormService,
    reducer: OvenReduceService,
    accum: PeelAccumService,
    guard: DelamGuardService,
    envelope,
    apply_guard_weights: bool = True,
    batch_id: str,
    payload_hash: str,
    commit_to_ledger: bool = True,
    expected_lock_rev: int | None = None,
) -> TrainingCoreResult:
    """整批训练核心：归一化 -> 首遍归约 -> 脱层风控 -> 加权归约累积 -> 检查点提交。

    一次性批次与分段会话结算共用本函数，确保任意切分、乱序上报与整批
    提交的模型参数在浮点末位保持一致。
    """
    bundles = norm.normalize_envelope(envelope)
    state = accum.load_model_state(envelope.rule_version)

    # 第一遍归约生成卷批摘要，由 M5 脱层风控输出降权/隔离映射
    initial_reduction = reducer.reduce_bundles(bundles, state.weights, state.bias)
    verdict = guard.evaluate_rolls(
        roll_summaries=initial_reduction.roll_summaries,
        rule_version=envelope.rule_version,
        persist_quarantine=True,
    )
    weight_overrides = verdict.roll_weight_map if apply_guard_weights else None

    # 第二遍按切片逐批归约并在 M4 中累积，保证微批与全批严格等价
    accum.reset_buffer(envelope.rule_version)
    for bundle in bundles:
        slice_red = reducer.reduce_bundles(
            bundles=[bundle],
            model_weights=state.weights,
            model_bias=state.bias,
            roll_weight_overrides=weight_overrides,
        )
        accum.accumulate_reduction(slice_red, strict_version=True)

    step = accum.apply_accumulated_step(
        batch_id=batch_id,
        payload_hash=payload_hash,
        rule_version=envelope.rule_version,
        commit_to_ledger=commit_to_ledger,
        expected_lock_rev=expected_lock_rev,
    )
    safety = guard.verify_post_step_safety(step, verdict)
    return TrainingCoreResult(envelope=envelope, step=step, verdict=verdict, safety=safety)


def evaluate_settlement(
    session: BatchSessionState,
    *,
    force_settle: bool = False,
) -> SettlementDecision:
    """系统结算裁决：计划齐备即结算，不为复测等待；缺额则继续等待并说明缺口。

    - 声明计划（expected_segments / expected_samples）全部满足 -> 立即结算，
      复测重复读数不再改变结果，无需等待。
    - 生产端宣告末段（final_segment）而计划未齐 -> 结算但标记 provisional。
    - 人工强制（force_settle）-> 立即结算，标记 provisional 并提示误判风险。
    - 其余情况保持 OPEN，依据中列明缺口或缺失的计划声明。
    """
    accounted = session.accounted_samples
    exp_seg = session.expected_segments
    exp_smp = session.expected_samples
    coverage = (
        f"segments={session.received_segments}/{exp_seg if exp_seg is not None else '?'}, "
        f"samples={accounted}/{exp_smp if exp_smp is not None else '?'} "
        f"(valid={session.unique_valid_samples}, "
        f"excluded_invalid={session.invalid_terminal_samples})"
    )

    if force_settle:
        return SettlementDecision(
            should_settle=True,
            reason=(
                f"operator_forced_settlement: {coverage}; "
                "premature settlement may misjudge release"
            ),
            provisional=True,
        )

    missing: list[str] = []
    if exp_seg is not None and session.received_segments < exp_seg:
        missing.append(
            f"segments {session.received_segments}/{exp_seg} not all received"
        )
    if exp_smp is not None and accounted < exp_smp:
        missing.append(
            f"samples {accounted}/{exp_smp} not all accounted "
            f"(valid={session.unique_valid_samples}, "
            f"terminal_invalid={session.invalid_terminal_samples})"
        )
    plan_declared = exp_seg is not None or exp_smp is not None

    if plan_declared and not missing:
        return SettlementDecision(
            should_settle=True,
            reason=(
                f"declared plan complete ({coverage}); outstanding retests are "
                "duplicates and cannot alter weights"
            ),
            provisional=False,
        )
    if session.final_segment_seen:
        if missing:
            return SettlementDecision(
                should_settle=True,
                reason=(
                    f"producer closed stream with incomplete plan ({'; '.join(missing)}); "
                    "provisional judgement"
                ),
                provisional=True,
            )
        return SettlementDecision(
            should_settle=True,
            reason=(
                f"producer declared final segment; settling {accounted} accounted samples"
            ),
            provisional=False,
        )
    if missing:
        return SettlementDecision(
            should_settle=False,
            reason="awaiting completion: " + "; ".join(missing),
        )
    return SettlementDecision(
        should_settle=False,
        reason=(
            "no completion plan declared; awaiting expected_segments/expected_samples "
            "declaration or final_segment marker"
        ),
    )


class ShiftSessionService:
    """协调班次分段上报：段受理、幂等回执、进度恢复与系统结算。"""

    def __init__(
        self,
        ledger: RollLedgerStore,
        intake: FabricIntakeService,
        norm: LatexNormService,
        reducer: OvenReduceService,
        accum: PeelAccumService,
        guard: DelamGuardService,
    ) -> None:
        self._ledger = ledger
        self._intake = intake
        self._norm = norm
        self._reducer = reducer
        self._accum = accum
        self._guard = guard

    def ingest_segment(
        self,
        *,
        batch_id: str,
        segment_id: str,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
        micro_batch_size: int = 3,
        expected_segments: int | None = None,
        expected_samples: int | None = None,
        final_segment: bool = False,
        force_settle: bool = False,
        expected_lock_rev: int | None = None,
    ) -> SegmentIngestResult:
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        if not segment_id:
            raise ValueError("segment_id is required for segmented reporting")
        rule = self._ledger.fetch_rule_revision(rule_version)
        rv = rule.rule_version
        record_list = [dict(r) for r in raw_records]
        payload_hash = RollLedgerStore.compute_segment_payload_hash(
            segment_id, record_list, rv
        )
        # 非正数计划声明视为未声明，避免病态的即时完备
        exp_seg = expected_segments if (expected_segments or 0) > 0 else None
        exp_smp = expected_samples if (expected_samples or 0) > 0 else None

        replayed = False
        late_ignored = False
        receipt = self._ledger.lookup_segment_receipt(batch_id, segment_id)
        if receipt is not None:
            if receipt.payload_hash != payload_hash:
                raise SegmentConflictError(
                    f"segment {batch_id}/{segment_id} payload mismatch: "
                    "retried segment carries different records"
                )
            replayed = True
        else:
            prior = self._ledger.get_batch_session(batch_id)
            if prior is not None and prior.status == "SETTLED":
                # 批次已结算：迟到新段不再改变权重，忽略并返回已结算视图
                late_ignored = True
                receipt = SegmentReceipt(
                    batch_id=batch_id,
                    segment_id=segment_id,
                    rule_version=rv,
                    payload_hash=payload_hash,
                    accepted_records=0,
                    duplicate_records=0,
                    invalid_records=0,
                    padding_records=0,
                )
            else:
                classification = self._intake.classify_records(
                    record_list, rule_version=rv
                )
                valid_dicts = [
                    {**rec.to_payload_dict(), "content_key": rec.content_key()}
                    for rec in classification.valid_records
                ]
                receipt = self._ledger.apply_segment(
                    batch_id=batch_id,
                    segment_id=segment_id,
                    rule_version=rv,
                    payload_hash=payload_hash,
                    valid_records=valid_dicts,
                    invalid_marks=list(classification.invalid_marks),
                    padding_count=classification.padding_count,
                    expected_segments=exp_seg,
                    expected_samples=exp_smp,
                    final_segment=final_segment,
                    prescreen_duplicates=classification.stats.duplicate_dropped,
                )

        session = self._ledger.get_batch_session(batch_id)
        if session is None:  # pragma: no cover - apply_segment 必然已建会话
            raise SegmentConflictError(f"session {batch_id} missing after segment apply")

        if session.status == "SETTLED":
            checkpoint = (
                self._ledger.fetch_checkpoint_by_id(session.settled_checkpoint_id)
                if session.settled_checkpoint_id
                else None
            )
            decision = SettlementDecision(
                should_settle=False,
                reason=session.settle_reason or "batch already settled",
                provisional=session.provisional,
            )
            return SegmentIngestResult(
                batch_id=batch_id, segment_id=segment_id, rule_version=rv,
                replayed_from_receipt=replayed, late_ignored=late_ignored,
                receipt=receipt, session=session, decision=decision,
                settled=True, core=None, checkpoint=checkpoint,
            )

        decision = evaluate_settlement(session, force_settle=force_settle)
        if not decision.should_settle:
            return SegmentIngestResult(
                batch_id=batch_id, segment_id=segment_id, rule_version=rv,
                replayed_from_receipt=replayed, late_ignored=False,
                receipt=receipt, session=session, decision=decision,
                settled=False, core=None, checkpoint=None,
            )

        core, checkpoint = self._settle(
            session,
            micro_batch_size=micro_batch_size,
            expected_lock_rev=expected_lock_rev,
            decision=decision,
        )
        refreshed = self._ledger.get_batch_session(batch_id) or session
        return SegmentIngestResult(
            batch_id=batch_id, segment_id=segment_id, rule_version=rv,
            replayed_from_receipt=replayed, late_ignored=False,
            receipt=receipt, session=refreshed, decision=decision,
            settled=True, core=core, checkpoint=checkpoint,
        )

    def session_status(self, batch_id: str) -> dict[str, object]:
        session = self._ledger.get_batch_session(batch_id)
        if session is None:
            raise KeyError(f"batch session not found: {batch_id}")
        marks = self._ledger.list_session_invalid_marks(batch_id)
        return {
            "batch_id": session.batch_id,
            "rule_version": session.rule_version,
            "status": session.status,
            "expected_segments": session.expected_segments,
            "expected_samples": session.expected_samples,
            "received_segments": session.received_segments,
            "unique_valid_samples": session.unique_valid_samples,
            "invalid_terminal_samples": session.invalid_terminal_samples,
            "duplicate_samples": session.duplicate_samples,
            "accounted_samples": session.accounted_samples,
            "final_segment_seen": session.final_segment_seen,
            "settled_checkpoint_id": session.settled_checkpoint_id,
            "settle_reason": session.settle_reason,
            "provisional": session.provisional,
            "invalid_marks": [
                {"sample_id": sid, "reason": reason} for sid, reason in marks
            ],
        }

    def _settle(
        self,
        session: BatchSessionState,
        *,
        micro_batch_size: int,
        expected_lock_rev: int | None,
        decision: SettlementDecision,
    ) -> tuple[TrainingCoreResult | None, RollCheckpoint | None]:
        """执行结算：从账本重放有效读数集，走与整批相同的训练核心。

        幂等保障：批次级 replay token 命中时直接回收原检查点并自愈会话
        状态，重试不会重复结算；乐观锁冲突向上抛出，会话保持 OPEN，
        由段重放路径在重试时重新驱动结算。
        """
        batch_id = session.batch_id
        rv = session.rule_version
        # 轻量元组流式读出并直接物化为记录对象，避免大字典驻留抬高峰值内存
        rows = self._ledger.load_session_record_rows(batch_id)
        records = [
            DipSampleRecord(
                sample_id=str(row[0]),
                roll_id=str(row[1]),
                oven_id=str(row[2]),
                cord_grade=str(row[3]),
                event_ts=int(row[4]),
                rfl_solids_pct=float(row[5]),
                stretch_tension_n=float(row[6]),
                oven_zone_temp_c=float(row[7]),
                dwell_time_sec=float(row[8]),
                peel_force_n=float(row[9]),
                slot_mask=1,
                rule_version=rv,
            )
            for row in rows
        ]
        del rows
        payload_hash = RollLedgerStore.compute_record_set_hash(
            [rec.content_key() for rec in records]
        )

        existing = self._ledger.lookup_replay(batch_id)
        if existing is not None and existing.payload_hash == payload_hash:
            checkpoint = self._ledger.fetch_checkpoint_by_id(existing.checkpoint_id)
            self._ledger.mark_session_settled(
                batch_id, existing.checkpoint_id, decision.reason, decision.provisional
            )
            return None, checkpoint

        # 结算时重放接入层：与整批完全相同的过滤、同号去重与切片，
        # 并吸收会话期间登记的迟到卷撤回
        envelope = self._intake.ingest_batch(
            batch_id=batch_id,
            raw_records=records,
            rule_version=rv,
            micro_batch_size=micro_batch_size,
        )
        del records  # 包络已持有规范记录，释放中间态以降低结算峰值内存
        core = run_training_core(
            norm=self._norm,
            reducer=self._reducer,
            accum=self._accum,
            guard=self._guard,
            envelope=envelope,
            apply_guard_weights=True,
            batch_id=batch_id,
            payload_hash=payload_hash,
            commit_to_ledger=True,
            expected_lock_rev=expected_lock_rev,
        )
        self._ledger.mark_session_settled(
            batch_id, core.step.checkpoint_id, decision.reason, decision.provisional
        )
        checkpoint = self._ledger.fetch_checkpoint_by_id(core.step.checkpoint_id)
        return core, checkpoint
