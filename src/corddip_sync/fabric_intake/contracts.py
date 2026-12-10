"""M1 浸胶微批接入数据结构契约。"""

from __future__ import annotations

import json
from dataclasses import dataclass

FEATURE_KEYS = (
    "rfl_solids_pct",
    "stretch_tension_n",
    "oven_zone_temp_c",
    "dwell_time_sec",
)


@dataclass(frozen=True, slots=True)
class DipSampleRecord:
    """单条浸胶热定型工况采样记录。"""

    sample_id: str
    roll_id: str
    oven_id: str
    cord_grade: str
    event_ts: int
    rfl_solids_pct: float
    stretch_tension_n: float
    oven_zone_temp_c: float
    dwell_time_sec: float
    peel_force_n: float
    slot_mask: int = 1
    rule_version: int = 1

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.oven_id, self.roll_id, self.sample_id)

    def raw_vector(self) -> tuple[float, float, float, float]:
        return (
            self.rfl_solids_pct,
            self.stretch_tension_n,
            self.oven_zone_temp_c,
            self.dwell_time_sec,
        )

    def content_key(self) -> str:
        """训练相关字段的规范序列化，用于同号复测去重的确定性比较。"""
        return json.dumps(
            {
                "sample_id": self.sample_id,
                "roll_id": self.roll_id,
                "oven_id": self.oven_id,
                "cord_grade": self.cord_grade,
                "event_ts": self.event_ts,
                "rfl_solids_pct": self.rfl_solids_pct,
                "stretch_tension_n": self.stretch_tension_n,
                "oven_zone_temp_c": self.oven_zone_temp_c,
                "dwell_time_sec": self.dwell_time_sec,
                "peel_force_n": self.peel_force_n,
                "slot_mask": self.slot_mask,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def dedup_rank(self) -> tuple[int, str]:
        """同号多条有效读数的去重秩（小者胜出），与上报顺序无关。

        以事件时间戳较新的复测读数为准；时间戳并列时取内容规范键较小者。
        """
        return (-self.event_ts, self.content_key())

    def to_payload_dict(self) -> dict[str, object]:
        """还原为可再次通过接入层 coerce 的原始字典（值经 SQLite REAL 无损往返）。"""
        return {
            "sample_id": self.sample_id,
            "roll_id": self.roll_id,
            "oven_id": self.oven_id,
            "cord_grade": self.cord_grade,
            "event_ts": self.event_ts,
            "rfl_solids_pct": self.rfl_solids_pct,
            "stretch_tension_n": self.stretch_tension_n,
            "oven_zone_temp_c": self.oven_zone_temp_c,
            "dwell_time_sec": self.dwell_time_sec,
            "peel_force_n": self.peel_force_n,
            "slot_mask": self.slot_mask,
        }


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """按固定微批宽度切分后的有效采样切片。"""

    slice_index: int
    rule_version: int
    watermark_ts: int
    records: tuple[DipSampleRecord, ...]
    padded_slots: int = 0


@dataclass(frozen=True, slots=True)
class IntakeStats:
    """接入阶段掩码、时间窗、撤回过滤与同号去重统计。"""

    total_seen: int
    valid_kept: int
    masked_padding: int
    future_dropped: int
    expired_dropped: int
    retracted_dropped: int
    non_finite_dropped: int
    duplicate_dropped: int = 0


@dataclass(frozen=True, slots=True)
class RecordClassification:
    """接入层对一批原始记录的确定性分类结果。

    `valid_records` 为同号去重后的有效读数（规范键排序）；
    `invalid_marks` 为终结坏读数标记（sample_id, 原因），不计入训练但计入结算完备度。
    """

    valid_records: tuple[DipSampleRecord, ...]
    invalid_marks: tuple[tuple[str, str], ...]
    padding_count: int
    stats: IntakeStats


@dataclass(frozen=True, slots=True)
class IntakeBatchEnvelope:
    """接入模块向归一化与归约阶段输出的规范批次包。"""

    batch_id: str
    rule_version: int
    watermark_ts: int
    slices: tuple[MicroBatchSlice, ...]
    stats: IntakeStats
