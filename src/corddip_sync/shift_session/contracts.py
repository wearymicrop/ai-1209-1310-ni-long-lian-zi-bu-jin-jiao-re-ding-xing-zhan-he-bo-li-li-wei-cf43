"""M8 班次分段上报会话与共用训练核心契约定义。"""

from __future__ import annotations

from dataclasses import dataclass

from corddip_sync.delam_guard.contracts import DelamGuardVerdict
from corddip_sync.fabric_intake.contracts import IntakeBatchEnvelope
from corddip_sync.peel_accum.contracts import AccumulatedStepResult
from corddip_sync.roll_ledger.contracts import (
    BatchSessionState,
    RollCheckpoint,
    SegmentReceipt,
)


@dataclass(frozen=True, slots=True)
class SettlementDecision:
    """系统对班次批次是否结算的裁决与依据。"""

    should_settle: bool
    reason: str
    provisional: bool = False


@dataclass(frozen=True, slots=True)
class TrainingCoreResult:
    """整批训练核心输出：包络、步进结果、风控裁决与放行结论。"""

    envelope: IntakeBatchEnvelope
    step: AccumulatedStepResult
    verdict: DelamGuardVerdict
    safety: dict[str, object]


@dataclass(frozen=True, slots=True)
class SegmentIngestResult:
    """单个上报分段的受理结果：段回执、会话进度、结算裁决与（如结算的）检查点。"""

    batch_id: str
    segment_id: str
    rule_version: int
    replayed_from_receipt: bool
    late_ignored: bool
    receipt: SegmentReceipt
    session: BatchSessionState
    decision: SettlementDecision
    settled: bool
    core: TrainingCoreResult | None
    checkpoint: RollCheckpoint | None
