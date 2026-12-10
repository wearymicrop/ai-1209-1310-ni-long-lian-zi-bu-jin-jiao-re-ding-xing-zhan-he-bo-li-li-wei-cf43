"""M6 基于 SQLite WAL 的规则版本、检查点、幂等回执与撤回账本。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .contracts import (
    AuditJournalRow,
    BatchSessionState,
    DipRuleRevision,
    LedgerConflictError,
    QuarantinedRollEntry,
    ReplayReceipt,
    RollCheckpoint,
    SegmentConflictError,
    SegmentReceipt,
)


class RollLedgerStore:
    """管理浸胶热定型规则版本、检查点快照、幂等令牌及迟到撤回。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._init_schema()

    def _configure_wal(self) -> None:
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dip_rule_revisions (
                rule_version INTEGER PRIMARY KEY, policy_id TEXT NOT NULL, watermark_ts INTEGER NOT NULL,
                lookback_window_sec INTEGER NOT NULL, feature_anchors_json TEXT NOT NULL,
                gradient_clip_l2 REAL NOT NULL, learning_rate REAL NOT NULL,
                min_safe_peel_n REAL NOT NULL, delam_z_threshold REAL NOT NULL, high_tenacity_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS roll_checkpoints (
                checkpoint_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, lock_rev INTEGER NOT NULL,
                step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
                sample_total INTEGER NOT NULL, batch_digest TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS replay_tokens (
                batch_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, payload_hash TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quarantined_rolls (
                roll_id TEXT NOT NULL, oven_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
                reason TEXT NOT NULL, penalty_weight REAL NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (roll_id, rule_version)
            );
            CREATE TABLE IF NOT EXISTS audit_journal (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_kind TEXT NOT NULL,
                rule_version INTEGER NOT NULL, ref_key TEXT NOT NULL, detail_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_sessions (
                batch_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, status TEXT NOT NULL,
                expected_segments INTEGER, expected_samples INTEGER,
                received_segments INTEGER NOT NULL DEFAULT 0,
                unique_valid_samples INTEGER NOT NULL DEFAULT 0,
                invalid_terminal_samples INTEGER NOT NULL DEFAULT 0,
                duplicate_samples INTEGER NOT NULL DEFAULT 0,
                final_segment_seen INTEGER NOT NULL DEFAULT 0,
                settled_checkpoint_id TEXT, settle_reason TEXT,
                provisional INTEGER NOT NULL DEFAULT 0,
                updated_seq INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS batch_segment_receipts (
                batch_id TEXT NOT NULL, segment_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
                payload_hash TEXT NOT NULL, accepted_records INTEGER NOT NULL,
                duplicate_records INTEGER NOT NULL, invalid_records INTEGER NOT NULL,
                padding_records INTEGER NOT NULL,
                PRIMARY KEY (batch_id, segment_id)
            );
            CREATE TABLE IF NOT EXISTS batch_segment_records (
                batch_id TEXT NOT NULL, sample_id TEXT NOT NULL,
                roll_id TEXT NOT NULL, oven_id TEXT NOT NULL, cord_grade TEXT NOT NULL,
                event_ts INTEGER NOT NULL, rfl_solids_pct REAL NOT NULL,
                stretch_tension_n REAL NOT NULL, oven_zone_temp_c REAL NOT NULL,
                dwell_time_sec REAL NOT NULL, peel_force_n REAL NOT NULL,
                content_key TEXT NOT NULL,
                PRIMARY KEY (batch_id, sample_id)
            );
            CREATE TABLE IF NOT EXISTS batch_invalid_marks (
                batch_id TEXT NOT NULL, sample_id TEXT NOT NULL, reason TEXT NOT NULL,
                PRIMARY KEY (batch_id, sample_id)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert_rule_revision(self, rule: DipRuleRevision) -> DipRuleRevision:
        with self._conn:
            self._conn.execute(
                """INSERT INTO dip_rule_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_version) DO UPDATE SET
                    policy_id=excluded.policy_id, watermark_ts=excluded.watermark_ts,
                    lookback_window_sec=excluded.lookback_window_sec,
                    feature_anchors_json=excluded.feature_anchors_json,
                    gradient_clip_l2=excluded.gradient_clip_l2, learning_rate=excluded.learning_rate,
                    min_safe_peel_n=excluded.min_safe_peel_n, delam_z_threshold=excluded.delam_z_threshold,
                    high_tenacity_json=excluded.high_tenacity_json""",
                (
                    rule.rule_version, rule.policy_id, rule.watermark_ts, rule.lookback_window_sec,
                    json.dumps(rule.feature_anchors, sort_keys=True), rule.gradient_clip_l2,
                    rule.learning_rate, rule.min_safe_peel_n, rule.delam_z_threshold,
                    json.dumps(list(rule.high_tenacity_codes)),
                ),
            )
            self._append_journal("RULE_UPSERT", rule.rule_version, rule.policy_id, {"watermark_ts": rule.watermark_ts})
        return rule

    def fetch_rule_revision(self, rule_version: int | None = None) -> DipRuleRevision:
        sql = (
            "SELECT * FROM dip_rule_revisions ORDER BY rule_version DESC LIMIT 1"
            if rule_version is None
            else "SELECT * FROM dip_rule_revisions WHERE rule_version = ?"
        )
        row = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchone()
        if row is None:
            raise KeyError(f"dip rule revision not found: {rule_version}")
        return DipRuleRevision(
            rule_version=int(row["rule_version"]), policy_id=str(row["policy_id"]),
            watermark_ts=int(row["watermark_ts"]), lookback_window_sec=int(row["lookback_window_sec"]),
            feature_anchors=json.loads(row["feature_anchors_json"]),
            gradient_clip_l2=float(row["gradient_clip_l2"]), learning_rate=float(row["learning_rate"]),
            min_safe_peel_n=float(row["min_safe_peel_n"]), delam_z_threshold=float(row["delam_z_threshold"]),
            high_tenacity_codes=tuple(json.loads(row["high_tenacity_json"])),
        )

    def load_policy_file(self, policy_path: str | Path) -> DipRuleRevision:
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        return self.upsert_rule_revision(
            DipRuleRevision(
                rule_version=int(raw["rule_version"]), policy_id=str(raw["policy_id"]),
                watermark_ts=int(raw["watermark_ts"]), lookback_window_sec=int(raw["lookback_window_sec"]),
                feature_anchors=dict(raw["feature_anchors"]), gradient_clip_l2=float(raw["gradient_clip_l2"]),
                learning_rate=float(raw["learning_rate"]), min_safe_peel_n=float(raw["min_safe_peel_n"]),
                delam_z_threshold=float(raw["delam_z_threshold"]),
                high_tenacity_codes=tuple(raw["high_tenacity_codes"]),
            )
        )

    def latest_checkpoint(self, rule_version: int) -> RollCheckpoint | None:
        row = self._conn.execute(
            "SELECT * FROM roll_checkpoints WHERE rule_version = ? AND active = 1 "
            "ORDER BY lock_rev DESC, step_count DESC LIMIT 1",
            (rule_version,),
        ).fetchone()
        return None if row is None else self._row_to_checkpoint(row)

    def commit_checkpoint(
        self,
        checkpoint: RollCheckpoint,
        expected_lock_rev: int,
        batch_id: str | None = None,
        payload_hash: str | None = None,
    ) -> RollCheckpoint:
        with self._conn:
            current = self.latest_checkpoint(checkpoint.rule_version)
            actual_rev = 0 if current is None else current.lock_rev
            if actual_rev != expected_lock_rev:
                raise LedgerConflictError(f"rule_version={checkpoint.rule_version}", expected_lock_rev, actual_rev)
            stored = RollCheckpoint(
                checkpoint_id=checkpoint.checkpoint_id, rule_version=checkpoint.rule_version,
                lock_rev=actual_rev + 1, step_count=checkpoint.step_count, weights=checkpoint.weights,
                bias=checkpoint.bias, sample_total=checkpoint.sample_total,
                batch_digest=checkpoint.batch_digest, active=True,
            )
            self._conn.execute(
                "INSERT INTO roll_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    stored.checkpoint_id, stored.rule_version, stored.lock_rev, stored.step_count,
                    json.dumps(list(stored.weights)), stored.bias, stored.sample_total, stored.batch_digest,
                ),
            )
            if batch_id and payload_hash:
                self._conn.execute(
                    "INSERT OR REPLACE INTO replay_tokens VALUES (?, ?, ?, ?, 'COMMITTED')",
                    (batch_id, stored.rule_version, payload_hash, stored.checkpoint_id),
                )
            self._append_journal(
                "CHECKPOINT_COMMIT", stored.rule_version, stored.checkpoint_id,
                {"lock_rev": stored.lock_rev, "step_count": stored.step_count},
            )
        return stored

    def lookup_replay(self, batch_id: str) -> ReplayReceipt | None:
        row = self._conn.execute("SELECT * FROM replay_tokens WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return ReplayReceipt(
            batch_id=str(row["batch_id"]), rule_version=int(row["rule_version"]),
            payload_hash=str(row["payload_hash"]), checkpoint_id=str(row["checkpoint_id"]),
            status=str(row["status"]),
        )

    def fetch_checkpoint_by_id(self, checkpoint_id: str) -> RollCheckpoint | None:
        row = self._conn.execute(
            "SELECT * FROM roll_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
        ).fetchone()
        return None if row is None else self._row_to_checkpoint(row)

    # ------------------------------------------------------------------
    # 班次分段会话：进度、段回执、有效读数与坏读数标记的持久化
    # ------------------------------------------------------------------

    def get_batch_session(self, batch_id: str) -> BatchSessionState | None:
        row = self._conn.execute(
            "SELECT * FROM batch_sessions WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        return None if row is None else self._row_to_session(row)

    def list_open_sessions(self, rule_version: int | None = None) -> list[BatchSessionState]:
        sql = "SELECT * FROM batch_sessions WHERE status = 'OPEN'"
        params: tuple[object, ...] = ()
        if rule_version is not None:
            sql += " AND rule_version = ?"
            params = (rule_version,)
        sql += " ORDER BY batch_id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_session(r) for r in rows]

    def lookup_segment_receipt(self, batch_id: str, segment_id: str) -> SegmentReceipt | None:
        row = self._conn.execute(
            "SELECT * FROM batch_segment_receipts WHERE batch_id = ? AND segment_id = ?",
            (batch_id, segment_id),
        ).fetchone()
        return None if row is None else self._row_to_segment_receipt(row)

    def apply_segment(
        self,
        *,
        batch_id: str,
        segment_id: str,
        rule_version: int,
        payload_hash: str,
        valid_records: list[dict[str, object]],
        invalid_marks: list[tuple[str, str]],
        padding_count: int,
        expected_segments: int | None,
        expected_samples: int | None,
        final_segment: bool,
        prescreen_duplicates: int = 0,
    ) -> SegmentReceipt:
        """单事务落盘一个上报分段：会话开启/校验、段回执、记录去重与进度计数。

        同号复测去重规则（与上报顺序无关）：保留 event_ts 较大者，
        并列时保留 content_key 较小者；坏读数仅登记终结标记，不写训练记录。
        `prescreen_duplicates` 为接入层在段内已剔除的同号重复读数计数，
        一并计入会话重复统计。
        """
        valid_delta = 0
        invalid_added = 0
        invalid_removed = 0
        duplicate_delta = prescreen_duplicates
        with self._conn:
            row = self._conn.execute(
                "SELECT * FROM batch_sessions WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    """INSERT INTO batch_sessions
                    (batch_id, rule_version, status, expected_segments, expected_samples,
                     received_segments, unique_valid_samples, invalid_terminal_samples,
                     duplicate_samples, final_segment_seen, provisional, updated_seq)
                    VALUES (?, ?, 'OPEN', ?, ?, 0, 0, 0, 0, 0, 0, 0)""",
                    (batch_id, rule_version, expected_segments, expected_samples),
                )
                self._append_journal(
                    "SESSION_OPEN", rule_version, batch_id,
                    {"expected_segments": expected_segments, "expected_samples": expected_samples},
                )
            else:
                if int(row["rule_version"]) != rule_version:
                    raise SegmentConflictError(
                        f"session {batch_id} bound to rule_version={row['rule_version']}, "
                        f"got segment rule_version={rule_version}"
                    )
                if str(row["status"]) != "OPEN":
                    raise SegmentConflictError(
                        f"session {batch_id} already {row['status']}; segment {segment_id} rejected"
                    )
            try:
                self._conn.execute(
                    """INSERT INTO batch_segment_receipts
                    (batch_id, segment_id, rule_version, payload_hash, accepted_records,
                     duplicate_records, invalid_records, padding_records)
                    VALUES (?, ?, ?, ?, 0, 0, 0, 0)""",
                    (batch_id, segment_id, rule_version, payload_hash),
                )
            except sqlite3.IntegrityError as exc:
                raise SegmentConflictError(
                    f"segment {batch_id}/{segment_id} already applied"
                ) from exc

            for rec in valid_records:
                sample_id = str(rec["sample_id"])
                exists = self._conn.execute(
                    "SELECT 1 FROM batch_segment_records WHERE batch_id = ? AND sample_id = ?",
                    (batch_id, sample_id),
                ).fetchone()
                if exists is not None:
                    duplicate_delta += 1
                else:
                    cur = self._conn.execute(
                        "DELETE FROM batch_invalid_marks WHERE batch_id = ? AND sample_id = ?",
                        (batch_id, sample_id),
                    )
                    invalid_removed += cur.rowcount
                    valid_delta += 1
                # 条件 upsert：仅当新读数去重秩更优（event_ts 更大或 content_key 更小）时替换
                self._conn.execute(
                    """INSERT INTO batch_segment_records
                    (batch_id, sample_id, roll_id, oven_id, cord_grade, event_ts,
                     rfl_solids_pct, stretch_tension_n, oven_zone_temp_c, dwell_time_sec,
                     peel_force_n, content_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(batch_id, sample_id) DO UPDATE SET
                        roll_id=excluded.roll_id, oven_id=excluded.oven_id,
                        cord_grade=excluded.cord_grade, event_ts=excluded.event_ts,
                        rfl_solids_pct=excluded.rfl_solids_pct,
                        stretch_tension_n=excluded.stretch_tension_n,
                        oven_zone_temp_c=excluded.oven_zone_temp_c,
                        dwell_time_sec=excluded.dwell_time_sec,
                        peel_force_n=excluded.peel_force_n,
                        content_key=excluded.content_key
                    WHERE excluded.event_ts > batch_segment_records.event_ts
                       OR (excluded.event_ts = batch_segment_records.event_ts
                           AND excluded.content_key < batch_segment_records.content_key)""",
                    (
                        batch_id, sample_id, str(rec["roll_id"]), str(rec["oven_id"]),
                        str(rec["cord_grade"]), int(rec["event_ts"]),
                        float(rec["rfl_solids_pct"]), float(rec["stretch_tension_n"]),
                        float(rec["oven_zone_temp_c"]), float(rec["dwell_time_sec"]),
                        float(rec["peel_force_n"]), str(rec["content_key"]),
                    ),
                )

            for sample_id, reason in invalid_marks:
                trained = self._conn.execute(
                    "SELECT 1 FROM batch_segment_records WHERE batch_id = ? AND sample_id = ?",
                    (batch_id, sample_id),
                ).fetchone()
                if trained is not None:
                    # 同号已有有效读数，坏读数复测直接忽略
                    duplicate_delta += 1
                    continue
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO batch_invalid_marks (batch_id, sample_id, reason) "
                    "VALUES (?, ?, ?)",
                    (batch_id, sample_id, reason),
                )
                if cur.rowcount:
                    invalid_added += 1
                else:
                    duplicate_delta += 1

            self._conn.execute(
                """UPDATE batch_sessions SET
                    received_segments = received_segments + 1,
                    unique_valid_samples = unique_valid_samples + ?,
                    invalid_terminal_samples = invalid_terminal_samples + ?,
                    duplicate_samples = duplicate_samples + ?,
                    expected_segments = COALESCE(?, expected_segments),
                    expected_samples = COALESCE(?, expected_samples),
                    final_segment_seen = MAX(final_segment_seen, ?),
                    updated_seq = updated_seq + 1
                WHERE batch_id = ?""",
                (
                    valid_delta, invalid_added - invalid_removed, duplicate_delta,
                    expected_segments, expected_samples, 1 if final_segment else 0, batch_id,
                ),
            )
            self._conn.execute(
                """UPDATE batch_segment_receipts SET accepted_records = ?, duplicate_records = ?,
                    invalid_records = ?, padding_records = ?
                WHERE batch_id = ? AND segment_id = ?""",
                (valid_delta, duplicate_delta, invalid_added, padding_count, batch_id, segment_id),
            )
            self._append_journal(
                "SEGMENT_APPLY", rule_version, f"{batch_id}/{segment_id}",
                {
                    "accepted": valid_delta, "duplicates": duplicate_delta,
                    "invalid_new": invalid_added, "invalid_replaced": invalid_removed,
                    "padding": padding_count, "final_segment": bool(final_segment),
                },
            )
        return SegmentReceipt(
            batch_id=batch_id, segment_id=segment_id, rule_version=rule_version,
            payload_hash=payload_hash, accepted_records=valid_delta,
            duplicate_records=duplicate_delta, invalid_records=invalid_added,
            padding_records=padding_count,
        )

    def load_session_record_rows(self, batch_id: str) -> list[tuple[object, ...]]:
        """按规范键顺序流出会话已落账的全部唯一有效读数（轻量元组，供结算重放）。

        返回列序：(sample_id, roll_id, oven_id, cord_grade, event_ts,
        rfl_solids_pct, stretch_tension_n, oven_zone_temp_c, dwell_time_sec,
        peel_force_n)。以元组替代字典，避免结算阶段的大对象驻留。
        """
        cursor = self._conn.execute(
            """SELECT sample_id, roll_id, oven_id, cord_grade, event_ts,
                     rfl_solids_pct, stretch_tension_n, oven_zone_temp_c,
                     dwell_time_sec, peel_force_n
            FROM batch_segment_records WHERE batch_id = ?
            ORDER BY oven_id ASC, roll_id ASC, sample_id ASC""",
            (batch_id,),
        )
        return [tuple(row) for row in cursor]

    @staticmethod
    def compute_record_set_hash(content_keys: list[str]) -> str:
        """由有效读数内容规范键序列计算批次载荷哈希（与上报切分、顺序无关）。"""
        canonical = json.dumps(sorted(content_keys), separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def list_session_invalid_marks(self, batch_id: str) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT sample_id, reason FROM batch_invalid_marks WHERE batch_id = ? "
            "ORDER BY sample_id ASC",
            (batch_id,),
        ).fetchall()
        return [(str(r["sample_id"]), str(r["reason"])) for r in rows]

    def mark_session_settled(
        self,
        batch_id: str,
        checkpoint_id: str,
        settle_reason: str,
        provisional: bool,
    ) -> None:
        with self._conn:
            row = self._conn.execute(
                "SELECT rule_version FROM batch_sessions WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return
            self._conn.execute(
                """UPDATE batch_sessions SET status = 'SETTLED', settled_checkpoint_id = ?,
                    settle_reason = ?, provisional = ?, updated_seq = updated_seq + 1
                WHERE batch_id = ?""",
                (checkpoint_id, settle_reason, 1 if provisional else 0, batch_id),
            )
            self._append_journal(
                "BATCH_SETTLE",
                int(row["rule_version"]),
                batch_id,
                {"checkpoint_id": checkpoint_id, "provisional": provisional},
            )

    def count_checkpoints(self, rule_version: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM roll_checkpoints WHERE rule_version = ?",
            (rule_version,),
        ).fetchone()
        return int(row["n"])

    def record_quarantine(self, entry: QuarantinedRollEntry) -> QuarantinedRollEntry:
        with self._conn:
            self._conn.execute(
                """INSERT INTO quarantined_rolls VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(roll_id, rule_version) DO UPDATE SET
                    oven_id=excluded.oven_id, reason=excluded.reason,
                    penalty_weight=excluded.penalty_weight, retracted=excluded.retracted""",
                (entry.roll_id, entry.oven_id, entry.rule_version, entry.reason,
                 entry.penalty_weight, 1 if entry.retracted else 0),
            )
            self._append_journal(
                "ROLL_QUARANTINE", entry.rule_version, entry.roll_id,
                {"reason": entry.reason, "penalty_weight": entry.penalty_weight},
            )
        return entry

    def retract_roll_shard(self, roll_id: str, rule_version: int, reason: str) -> bool:
        with self._conn:
            self._conn.execute(
                """INSERT INTO quarantined_rolls VALUES (?, 'RETRACTED', ?, ?, 0.0, 1)
                ON CONFLICT(roll_id, rule_version) DO UPDATE SET
                    reason=excluded.reason, penalty_weight=0.0, retracted=1""",
                (roll_id, rule_version, reason),
            )
            self._conn.execute(
                "UPDATE roll_checkpoints SET active = 0 WHERE rule_version = ? AND active = 1",
                (rule_version,),
            )
            self._append_journal("ROLL_RETRACT", rule_version, roll_id, {"reason": reason})
        return True

    def is_roll_retracted(self, roll_id: str, rule_version: int) -> bool:
        row = self._conn.execute(
            "SELECT retracted FROM quarantined_rolls WHERE roll_id = ? AND rule_version = ?",
            (roll_id, rule_version),
        ).fetchone()
        return bool(row and int(row["retracted"]) == 1)

    def list_quarantined(self, rule_version: int) -> list[QuarantinedRollEntry]:
        rows = self._conn.execute(
            "SELECT * FROM quarantined_rolls WHERE rule_version = ? ORDER BY roll_id ASC",
            (rule_version,),
        ).fetchall()
        return [
            QuarantinedRollEntry(
                roll_id=str(r["roll_id"]), oven_id=str(r["oven_id"]),
                rule_version=int(r["rule_version"]), reason=str(r["reason"]),
                penalty_weight=float(r["penalty_weight"]), retracted=bool(r["retracted"]),
            )
            for r in rows
        ]

    def list_journal(self, limit: int = 30) -> list[AuditJournalRow]:
        rows = self._conn.execute(
            "SELECT * FROM audit_journal ORDER BY event_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            AuditJournalRow(
                event_id=int(r["event_id"]), event_kind=str(r["event_kind"]),
                rule_version=int(r["rule_version"]), ref_key=str(r["ref_key"]),
                detail=json.loads(r["detail_json"]),
            )
            for r in rows
        ]

    @staticmethod
    def compute_payload_hash(records: list[dict[str, object]], rule_version: int) -> str:
        canonical = json.dumps(
            {"rule_version": rule_version, "records": records},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def compute_segment_payload_hash(
        segment_id: str,
        records: list[dict[str, object]],
        rule_version: int,
    ) -> str:
        canonical = json.dumps(
            {"segment_id": segment_id, "rule_version": rule_version, "records": records},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def _append_journal(
        self,
        event_kind: str,
        rule_version: int,
        ref_key: str,
        detail: dict[str, object],
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO audit_journal (event_kind, rule_version, ref_key, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (event_kind, rule_version, ref_key, json.dumps(detail, sort_keys=True)),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> RollCheckpoint:
        return RollCheckpoint(
            checkpoint_id=str(row["checkpoint_id"]),
            rule_version=int(row["rule_version"]),
            lock_rev=int(row["lock_rev"]),
            step_count=int(row["step_count"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            sample_total=int(row["sample_total"]),
            batch_digest=str(row["batch_digest"]),
            active=bool(row["active"]),
        )

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> BatchSessionState:
        return BatchSessionState(
            batch_id=str(row["batch_id"]),
            rule_version=int(row["rule_version"]),
            status=str(row["status"]),
            expected_segments=(
                None if row["expected_segments"] is None else int(row["expected_segments"])
            ),
            expected_samples=(
                None if row["expected_samples"] is None else int(row["expected_samples"])
            ),
            received_segments=int(row["received_segments"]),
            unique_valid_samples=int(row["unique_valid_samples"]),
            invalid_terminal_samples=int(row["invalid_terminal_samples"]),
            duplicate_samples=int(row["duplicate_samples"]),
            final_segment_seen=bool(row["final_segment_seen"]),
            settled_checkpoint_id=(
                None if row["settled_checkpoint_id"] is None else str(row["settled_checkpoint_id"])
            ),
            settle_reason=None if row["settle_reason"] is None else str(row["settle_reason"]),
            provisional=bool(row["provisional"]),
            updated_seq=int(row["updated_seq"]),
        )

    @staticmethod
    def _row_to_segment_receipt(row: sqlite3.Row) -> SegmentReceipt:
        return SegmentReceipt(
            batch_id=str(row["batch_id"]),
            segment_id=str(row["segment_id"]),
            rule_version=int(row["rule_version"]),
            payload_hash=str(row["payload_hash"]),
            accepted_records=int(row["accepted_records"]),
            duplicate_records=int(row["duplicate_records"]),
            invalid_records=int(row["invalid_records"]),
            padding_records=int(row["padding_records"]),
        )
