"""
SQLite storage. One connection, one lock, explicit transactions.

The service layer wraps each business operation in `db.transaction()` so a
proposal, its payment record and its audit entry are written together or not
at all. Swap this file for Postgres later without touching the engine.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS mandates (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, user_id TEXT NOT NULL,
    category TEXT NOT NULL, max_total REAL NOT NULL, allowed_merchants TEXT,
    party_size INTEGER, auto_approve_under REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL, expires_at REAL
);
CREATE TABLE IF NOT EXISTS proposals (
    id TEXT PRIMARY KEY, mandate_id TEXT NOT NULL REFERENCES mandates(id),
    agent_id TEXT NOT NULL, merchant TEXT NOT NULL, category TEXT NOT NULL,
    amount REAL NOT NULL, rationale TEXT NOT NULL DEFAULT '', party_size INTEGER,
    created_at REAL NOT NULL, verdict TEXT NOT NULL, reasons TEXT NOT NULL,
    risk REAL NOT NULL, ml_risk REAL NOT NULL DEFAULT 0,
    intent_drift REAL NOT NULL DEFAULT 0, intent_flags TEXT NOT NULL DEFAULT '[]',
    risk_disagreement REAL NOT NULL DEFAULT 0, disagreement_type TEXT NOT NULL DEFAULT 'aligned',
    risk_drivers TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL, receipt TEXT, decided_at REAL,
    reviewer TEXT, audit_id INTEGER, decision_audit_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_proposals_mandate ON proposals(mandate_id, created_at);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, event TEXT NOT NULL,
    prev_hash TEXT NOT NULL, hash TEXT NOT NULL
);
"""

_PROPOSAL_EXTRA_COLUMNS = {
    "ml_risk": "REAL NOT NULL DEFAULT 0",
    "intent_drift": "REAL NOT NULL DEFAULT 0",
    "intent_flags": "TEXT NOT NULL DEFAULT '[]'",
    "risk_disagreement": "REAL NOT NULL DEFAULT 0",
    "disagreement_type": "TEXT NOT NULL DEFAULT 'aligned'",
    "risk_drivers": "TEXT NOT NULL DEFAULT '[]'",
}


class Database:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self._migrate_proposals()
        self.lock = threading.RLock()

    def _migrate_proposals(self) -> None:
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(proposals)").fetchall()}
        for col, spec in _PROPOSAL_EXTRA_COLUMNS.items():
            if col not in existing:
                self.conn.execute(f"ALTER TABLE proposals ADD COLUMN {col} {spec}")

    @contextmanager
    def transaction(self):
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    # ---- mandates ---------------------------------------------------------
    def insert_mandate(self, m: dict) -> None:
        self.conn.execute(
            "INSERT INTO mandates VALUES (:id,:title,:user_id,:category,:max_total,"
            ":allowed_merchants,:party_size,:auto_approve_under,:created_at,:expires_at)",
            {**m, "allowed_merchants": json.dumps(m["allowed_merchants"])
             if m["allowed_merchants"] is not None else None},
        )

    @staticmethod
    def _mandate(row) -> dict:
        d = dict(row)
        d["allowed_merchants"] = json.loads(d["allowed_merchants"]) if d["allowed_merchants"] else None
        return d

    def get_mandate(self, mandate_id: str) -> Optional[dict]:
        with self.lock:
            row = self.conn.execute("SELECT * FROM mandates WHERE id=?", (mandate_id,)).fetchone()
        return self._mandate(row) if row else None

    def list_mandates(self) -> list:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM mandates ORDER BY created_at DESC").fetchall()
        return [self._mandate(r) for r in rows]

    def count_mandates(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM mandates").fetchone()[0]

    # ---- proposals --------------------------------------------------------
    def insert_proposal(self, p: dict) -> None:
        payload = {
            **p,
            "reasons": json.dumps(p["reasons"]),
            "intent_flags": json.dumps(p.get("intent_flags", [])),
            "risk_drivers": json.dumps(p.get("risk_drivers", [])),
        }
        self.conn.execute(
            "INSERT INTO proposals (id, mandate_id, agent_id, merchant, category, amount, "
            "rationale, party_size, created_at, verdict, reasons, risk, ml_risk, intent_drift, "
            "intent_flags, risk_disagreement, disagreement_type, risk_drivers, status, receipt, "
            "decided_at, reviewer, audit_id, decision_audit_id) "
            "VALUES (:id,:mandate_id,:agent_id,:merchant,:category,:amount,:rationale,:party_size,"
            ":created_at,:verdict,:reasons,:risk,:ml_risk,:intent_drift,:intent_flags,"
            ":risk_disagreement,:disagreement_type,:risk_drivers,:status,:receipt,:decided_at,"
            ":reviewer,:audit_id,:decision_audit_id)",
            payload,
        )

    @staticmethod
    def _proposal(row) -> dict:
        d = dict(row)
        d["reasons"] = json.loads(d["reasons"])
        d["intent_flags"] = json.loads(d.get("intent_flags") or "[]")
        d["risk_drivers"] = json.loads(d.get("risk_drivers") or "[]")
        return d

    def get_proposal(self, proposal_id: str) -> Optional[dict]:
        with self.lock:
            row = self.conn.execute("SELECT * FROM proposals WHERE id=?", (proposal_id,)).fetchone()
        return self._proposal(row) if row else None

    def update_proposal(self, proposal_id: str, **fields) -> None:
        cols = ", ".join(f"{k}=:{k}" for k in fields)
        self.conn.execute(f"UPDATE proposals SET {cols} WHERE id=:_id", {**fields, "_id": proposal_id})

    def list_proposals(self, mandate_id: str, status: Optional[str] = None, limit: int = 100) -> list:
        sql, args = "SELECT * FROM proposals WHERE mandate_id=?", [mandate_id]
        if status:
            sql += " AND status=?"
            args.append(status)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [self._proposal(r) for r in rows]

    def spend_totals(self, mandate_id: str) -> tuple:
        """(paid, held-for-review) for one mandate."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT status, COALESCE(SUM(amount),0) FROM proposals "
                "WHERE mandate_id=? AND status IN ('executed','pending') GROUP BY status",
                (mandate_id,),
            ).fetchall()
        t = {r[0]: r[1] for r in rows}
        return round(t.get("executed", 0.0), 2), round(t.get("pending", 0.0), 2)

    def active_proposals_since(self, mandate_id: str, since: float) -> list:
        with self.lock:
            rows = self.conn.execute(
                "SELECT merchant, amount, created_at FROM proposals WHERE mandate_id=? "
                "AND status IN ('executed','pending') AND created_at>=?",
                (mandate_id, since),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, mandate_id: Optional[str]) -> dict:
        sql = "SELECT status, COUNT(*), COALESCE(SUM(amount),0) FROM proposals"
        args: list = []
        if mandate_id:
            sql += " WHERE mandate_id=?"
            args.append(mandate_id)
        sql += " GROUP BY status"
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}

    # ---- audit ------------------------------------------------------------
    def last_audit_hash(self) -> Optional[str]:
        with self.lock:
            row = self.conn.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def insert_audit(self, ts: float, event_json: str, prev_hash: str, hash_: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO audit (ts, event, prev_hash, hash) VALUES (?,?,?,?)",
            (ts, event_json, prev_hash, hash_),
        )
        return cur.lastrowid

    def audit_rows(self, limit: Optional[int] = None, newest_first: bool = False) -> list:
        sql = "SELECT * FROM audit ORDER BY id " + ("DESC" if newest_first else "ASC")
        args: list = []
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def tamper_audit(self, audit_id: int, event_json: str) -> None:
        """Demo only: rewrite history so the chain visibly breaks."""
        with self.lock:
            self.conn.execute("UPDATE audit SET event=? WHERE id=?", (event_json, audit_id))

    def reset(self) -> None:
        with self.transaction():
            for table in ("audit", "proposals", "mandates"):
                self.conn.execute(f"DELETE FROM {table}")
            self.conn.execute("DELETE FROM sqlite_sequence WHERE name='audit'")
