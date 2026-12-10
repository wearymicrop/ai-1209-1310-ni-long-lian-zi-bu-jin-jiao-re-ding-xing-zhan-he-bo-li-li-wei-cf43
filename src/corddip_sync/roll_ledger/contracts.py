"""M6 账本模块数据结构与异常契约。"""

from __future__ import annotations

from dataclasses import dataclass, field


class LedgerConflictError(RuntimeError):
    """乐观锁版本号或规则代次冲突异常。"""

    def __init__(self, key: str, expected_rev: int, actual_rev: int) -> None:
        self.key = key
        self.expected_rev = expected_rev
        self.actual_rev = actual_rev
        super().__init__(
            f"ledger conflict on {key}: expected rev={expected_rev}, actual rev={actual_rev}"
        )


class SegmentConflictError(ValueError):
    """分段会话状态冲突：段号重放载荷不一致、规则版本漂移或批次已结算。"""


@dataclass(frozen=True, slots=True)
class DipRuleRevision:
    """浸胶工艺规则版本记录。"""

    rule_version: int
    policy_id: str
    watermark_ts: int
    lookback_window_sec: int
    feature_anchors: dict[str, dict[str, float]]
    gradient_clip_l2: float
    learning_rate: float
    min_safe_peel_n: float
    delam_z_threshold: float
    high_tenacity_codes: tuple[str, ...]

    def anchor_pair(self, field_name: str) -> tuple[float, float]:
        spec = self.feature_anchors.get(field_name, {})
        return (float(spec.get("center", 0.0)), float(spec.get("scale", 1.0)))


@dataclass(frozen=True, slots=True)
class RollCheckpoint:
    """已提交微批参数检查点快照。"""

    checkpoint_id: str
    rule_version: int
    lock_rev: int
    step_count: int
    weights: tuple[float, ...]
    bias: float
    sample_total: int
    batch_digest: str
    active: bool = True


@dataclass(frozen=True, slots=True)
class ReplayReceipt:
    """批次幂等提交回执。"""

    batch_id: str
    rule_version: int
    payload_hash: str
    checkpoint_id: str
    status: str


@dataclass(frozen=True, slots=True)
class QuarantinedRollEntry:
    """脱层离群隔离卷记录。"""

    roll_id: str
    oven_id: str
    rule_version: int
    reason: str
    penalty_weight: float
    retracted: bool = False


@dataclass(frozen=True, slots=True)
class AuditJournalRow:
    """账本操作审计日志条目。"""

    event_id: int
    event_kind: str
    rule_version: int
    ref_key: str
    detail: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchSessionState:
    """班次分段上报会话的持久化进度状态。"""

    batch_id: str
    rule_version: int
    status: str  # OPEN | SETTLED
    expected_segments: int | None
    expected_samples: int | None
    received_segments: int
    unique_valid_samples: int
    invalid_terminal_samples: int
    duplicate_samples: int
    final_segment_seen: bool
    settled_checkpoint_id: str | None
    settle_reason: str | None
    provisional: bool
    updated_seq: int

    @property
    def accounted_samples(self) -> int:
        """已落账的唯一有效读数与终结坏读数之和（结算完备度口径）。"""
        return self.unique_valid_samples + self.invalid_terminal_samples


@dataclass(frozen=True, slots=True)
class SegmentReceipt:
    """单个上报分段的幂等回执与分类计数。"""

    batch_id: str
    segment_id: str
    rule_version: int
    payload_hash: str
    accepted_records: int
    duplicate_records: int
    invalid_records: int
    padding_records: int
