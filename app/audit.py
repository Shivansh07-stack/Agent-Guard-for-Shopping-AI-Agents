"""
Tamper-evident audit ledger.

Every entry stores the hash of the entry before it, and its own hash covers
(previous hash, timestamp, event). Change anything in history and every hash
after it stops matching, so verify() can point at the exact first bad entry.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Callable

from .db import Database
from .schemas import VerifyResult

GENESIS = "0" * 64


def digest(prev: str, ts: float, event: dict) -> str:
    canonical = json.dumps({"prev": prev, "ts": ts, "event": event},
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class Ledger:
    def __init__(self, db: Database, clock: Callable[[], float] = time.time):
        self.db = db
        self.clock = clock

    def append(self, event: dict) -> int:
        """Call inside a db.transaction() so the chain can't fork."""
        prev = self.db.last_audit_hash() or GENESIS
        ts = self.clock()
        return self.db.insert_audit(ts, json.dumps(event, sort_keys=True), prev, digest(prev, ts, event))

    def verify(self) -> VerifyResult:
        prev, checked = GENESIS, 0
        for row in self.db.audit_rows():
            event = json.loads(row["event"])
            ok = row["prev_hash"] == prev and row["hash"] == digest(prev, row["ts"], event)
            if not ok:
                return VerifyResult(valid=False, checked=checked, broken_at=row["id"])
            prev, checked = row["hash"], checked + 1
        return VerifyResult(valid=True, checked=checked)
