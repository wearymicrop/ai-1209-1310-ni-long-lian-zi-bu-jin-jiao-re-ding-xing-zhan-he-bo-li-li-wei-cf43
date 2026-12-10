"""多烘箱帘子布浸胶微批接入、换卷空位掩码、同号去重与时间窗裁剪门面。"""

from .contracts import (
    DipSampleRecord,
    IntakeBatchEnvelope,
    IntakeStats,
    MicroBatchSlice,
    RecordClassification,
)
from .service import FabricIntakeService

__all__ = [
    "DipSampleRecord",
    "FabricIntakeService",
    "IntakeBatchEnvelope",
    "IntakeStats",
    "MicroBatchSlice",
    "RecordClassification",
]
