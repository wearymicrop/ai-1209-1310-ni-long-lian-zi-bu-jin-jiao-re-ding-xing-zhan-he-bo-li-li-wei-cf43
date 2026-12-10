"""顶层编排管线：串联 M6 账本与 M1-M5/M7/M8 执行完整浸胶微批训练、分段会话与对账。"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

from corddip_sync.adhesion_audit.service import AdhesionAuditService
from corddip_sync.delam_guard.service import DelamGuardService
from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.oven_reduce.service import OvenReduceService
from corddip_sync.peel_accum.service import PeelAccumService
from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore
from corddip_sync.shift_session.contracts import SegmentIngestResult
from corddip_sync.shift_session.service import ShiftSessionService, run_training_core


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class CordDipPipeline:
    """编排尼龙帘子布浸胶采样接入、版本化缩放、精确归约、脱层隔离与检查点提交。"""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> None:
        self.ledger = RollLedgerStore(db_path=db_path)
        self.intake = FabricIntakeService(self.ledger)
        self.norm = LatexNormService(self.ledger)
        self.reducer = OvenReduceService()
        self.accum = PeelAccumService(self.ledger)
        self.guard = DelamGuardService(self.ledger)
        self.audit = AdhesionAuditService(
            ledger=self.ledger,
            intake=self.intake,
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
        )
        self.session = ShiftSessionService(
            ledger=self.ledger,
            intake=self.intake,
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
            guard=self.guard,
        )
        self._policy_path: Path | None = None
        if policy_path is not None:
            self._policy_path = Path(policy_path)
            self.ledger.load_policy_file(self._policy_path)
        else:
            candidate = default_data_dir() / "corddip_policy.json"
            if candidate.is_file():
                self._policy_path = candidate
                self.ledger.load_policy_file(candidate)

    def close(self) -> None:
        self.ledger.close()

    def register_rule(self, rule: DipRuleRevision) -> DipRuleRevision:
        stored = self.ledger.upsert_rule_revision(rule)
        self.accum.ensure_version_epoch(stored.rule_version)
        return stored

    def run_batch(
        self,
        batch_id: str,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
        micro_batch_size: int = 3,
        apply_guard_weights: bool = True,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        self.accum.ensure_version_epoch(rule.rule_version)
        record_list = [dict(r) for r in raw_records]
        payload_hash = self.ledger.compute_payload_hash(record_list, rule.rule_version)

        # 幂等检测：相同 batch_id 与 payload 直接返回原提交检查点
        existing = self.ledger.lookup_replay(batch_id)
        if existing is not None and existing.payload_hash == payload_hash:
            step = self.accum.apply_accumulated_step(
                batch_id=batch_id,
                payload_hash=payload_hash,
                rule_version=rule.rule_version,
                commit_to_ledger=True,
            )
            return {
                "batch_id": batch_id,
                "rule_version": rule.rule_version,
                "replayed_from_receipt": True,
                "checkpoint_id": step.checkpoint_id,
                "lock_rev": step.lock_rev,
                "weights_after": list(step.weights_after),
                "bias_after": step.bias_after,
            }

        if self.ledger.get_batch_session(batch_id) is not None:
            raise ValueError(
                f"batch_id {batch_id} is managed by a segmented session; "
                "submit segments via the same ingest interface with segment_id"
            )

        envelope = self.intake.ingest_batch(
            batch_id=batch_id,
            raw_records=record_list,
            rule_version=rule.rule_version,
            micro_batch_size=micro_batch_size,
        )
        core = run_training_core(
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
            guard=self.guard,
            envelope=envelope,
            apply_guard_weights=apply_guard_weights,
            batch_id=batch_id,
            payload_hash=payload_hash,
            commit_to_ledger=True,
            expected_lock_rev=expected_lock_rev,
        )
        step = core.step
        verdict = core.verdict
        safety = core.safety
        recon = self.audit.reconcile_batch(envelope, step, verdict)

        return {
            "batch_id": batch_id,
            "rule_version": rule.rule_version,
            "replayed_from_receipt": step.replayed_from_receipt,
            "checkpoint_id": step.checkpoint_id,
            "lock_rev": step.lock_rev,
            "step_count": step.step_count,
            "intake_stats": asdict(envelope.stats),
            "step": asdict(step),
            "guard": {
                "quarantined_rolls": list(verdict.quarantined_rolls),
                "downweighted_rolls": list(verdict.downweighted_rolls),
                "protected_high_tenacity_rolls": list(verdict.protected_high_tenacity_rolls),
                "batch_safe_to_release": verdict.batch_safe_to_release,
            },
            "safety": safety,
            "reconciliation": asdict(recon),
        }

    def run_segment(
        self,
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
    ) -> dict[str, object]:
        """班次分段上报入口：沿用接入语义，由系统裁决是否结算并给出依据。"""
        rule = self.ledger.fetch_rule_revision(rule_version)
        self.accum.ensure_version_epoch(rule.rule_version)
        result = self.session.ingest_segment(
            batch_id=batch_id,
            segment_id=segment_id,
            raw_records=raw_records,
            rule_version=rule.rule_version,
            micro_batch_size=micro_batch_size,
            expected_segments=expected_segments,
            expected_samples=expected_samples,
            final_segment=final_segment,
            force_settle=force_settle,
            expected_lock_rev=expected_lock_rev,
        )
        return self._segment_response(result)

    def _segment_response(self, result: SegmentIngestResult) -> dict[str, object]:
        session = result.session
        response: dict[str, object] = {
            "batch_id": result.batch_id,
            "segment_id": result.segment_id,
            "rule_version": result.rule_version,
            "mode": "segmented",
            "replayed_from_receipt": result.replayed_from_receipt,
            "late_ignored": result.late_ignored,
            "segment": {
                "accepted_records": result.receipt.accepted_records,
                "duplicate_records": result.receipt.duplicate_records,
                "invalid_records": result.receipt.invalid_records,
                "padding_records": result.receipt.padding_records,
            },
            "session": {
                "status": session.status,
                "received_segments": session.received_segments,
                "unique_valid_samples": session.unique_valid_samples,
                "invalid_terminal_samples": session.invalid_terminal_samples,
                "duplicate_samples": session.duplicate_samples,
                "accounted_samples": session.accounted_samples,
                "expected_segments": session.expected_segments,
                "expected_samples": session.expected_samples,
                "final_segment_seen": session.final_segment_seen,
            },
            "settlement": {
                "settled": result.settled,
                "provisional": result.decision.provisional if result.settled else session.provisional,
                "reason": result.decision.reason,
                "release_decision": "evaluated" if result.settled else "deferred",
            },
        }
        checkpoint = result.checkpoint
        if checkpoint is not None:
            response["checkpoint_id"] = checkpoint.checkpoint_id
            response["lock_rev"] = checkpoint.lock_rev
            response["step_count"] = checkpoint.step_count
            response["weights_after"] = list(checkpoint.weights)
            response["bias_after"] = checkpoint.bias
        core = result.core
        if core is not None:
            verdict = core.verdict
            response["intake_stats"] = asdict(core.envelope.stats)
            response["step"] = asdict(core.step)
            response["guard"] = {
                "quarantined_rolls": list(verdict.quarantined_rolls),
                "downweighted_rolls": list(verdict.downweighted_rolls),
                "protected_high_tenacity_rolls": list(verdict.protected_high_tenacity_rolls),
                "batch_safe_to_release": verdict.batch_safe_to_release,
            }
            response["safety"] = core.safety
            response["reconciliation"] = asdict(
                self.audit.reconcile_batch(core.envelope, core.step, verdict)
            )
        return response

    def session_status(self, batch_id: str) -> dict[str, object]:
        return self.session.session_status(batch_id)

    def run_segmented_parity(
        self,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
        segment_count: int = 3,
        seed: int = 202612,
    ) -> dict[str, object]:
        """分段乱序上报与整批提交的逐位对拍：权重、偏置与损失须完全一致。"""
        rule = self.ledger.fetch_rule_revision(rule_version)
        rows = [dict(r) for r in raw_records]
        rng = random.Random(seed)

        ref_pipe = CordDipPipeline(db_path=":memory:", policy_path=self._policy_path)
        seg_pipe = CordDipPipeline(db_path=":memory:", policy_path=self._policy_path)
        try:
            # 自定义规则（非策略文件来源）同步注入对拍实例，保证初始状态一致
            ref_pipe.register_rule(rule)
            seg_pipe.register_rule(rule)
            one_shot = ref_pipe.run_batch(
                batch_id="parity-oneshot",
                raw_records=rows,
                rule_version=rule.rule_version,
                micro_batch_size=3,
            )

            shuffled = [dict(r) for r in rows]
            rng.shuffle(shuffled)
            segments: list[list[dict[str, object]]] = [[] for _ in range(max(1, segment_count))]
            for idx, row in enumerate(shuffled):
                segments[idx % len(segments)].append(row)
            order = list(range(len(segments)))
            rng.shuffle(order)

            settled: dict[str, object] | None = None
            for out_idx, seg_idx in enumerate(order):
                out = seg_pipe.run_segment(
                    batch_id="parity-segmented",
                    segment_id=f"seg-{seg_idx:03d}",
                    raw_records=segments[seg_idx],
                    rule_version=rule.rule_version,
                    micro_batch_size=3,
                    expected_segments=len(segments),
                    final_segment=out_idx == len(order) - 1,
                )
                if out["settlement"]["settled"]:
                    settled = out
            if settled is None:
                raise RuntimeError("segmented parity run did not settle")

            weight_drift = max(
                abs(settled["weights_after"][i] - one_shot["step"]["weights_after"][i])  # type: ignore[index]
                for i in range(4)
            )
            bias_drift = abs(settled["bias_after"] - one_shot["step"]["bias_after"])  # type: ignore[operator]
            loss_drift = abs(
                settled["step"]["mean_loss"] - one_shot["step"]["mean_loss"]  # type: ignore[index]
            )
            return {
                "rule_version": rule.rule_version,
                "segment_count": len(segments),
                "all_equivalent": weight_drift == 0.0 and bias_drift == 0.0 and loss_drift == 0.0,
                "max_weight_drift": weight_drift,
                "max_bias_drift": bias_drift,
                "max_loss_drift": loss_drift,
                "one_shot_samples_applied": one_shot["step"]["samples_applied"],  # type: ignore[index]
                "segmented_samples_applied": settled["step"]["samples_applied"],  # type: ignore[index]
                "settle_reason": settled["settlement"]["reason"],  # type: ignore[index]
            }
        finally:
            ref_pipe.close()
            seg_pipe.close()

    def run_parity_audit(
        self,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        report = self.audit.run_five_mode_parity(raw_records, rule.rule_version)
        return asdict(report)

    def retract_roll(
        self,
        roll_id: str,
        rule_version: int | None = None,
        reason: str = "late_delamination_retraction",
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        ok = self.guard.retract_delaminated_roll(roll_id, rule.rule_version, reason=reason)
        self.accum.reset_buffer(rule.rule_version)
        return {
            "roll_id": roll_id,
            "rule_version": rule.rule_version,
            "retracted": ok,
            "reason": reason,
        }

    def ledger_status(self, rule_version: int | None = None) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        ckpt = self.ledger.latest_checkpoint(rule.rule_version)
        quarantined = self.ledger.list_quarantined(rule.rule_version)
        journal = self.ledger.list_journal(limit=10)
        open_sessions = self.ledger.list_open_sessions(rule.rule_version)
        return {
            "rule_version": rule.rule_version,
            "policy_id": rule.policy_id,
            "watermark_ts": rule.watermark_ts,
            "latest_checkpoint": None if ckpt is None else asdict(ckpt),
            "quarantined_rolls": [asdict(q) for q in quarantined],
            "recent_journal_count": len(journal),
            "open_sessions": [s.batch_id for s in open_sessions],
        }

    def load_sample_batch(self, batch_path: str | Path | None = None) -> dict[str, object]:
        target = Path(batch_path) if batch_path else default_data_dir() / "corddip_batches.json"
        return json.loads(target.read_text(encoding="utf-8"))
