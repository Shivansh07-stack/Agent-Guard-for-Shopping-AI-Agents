"""
Business logic. Routes stay thin; everything that must be atomic lives here.

Each public method that writes does so inside one db transaction: the budget
check, the payment, the proposal row and the audit entry commit together, and
the transaction holds the DB lock, so two agents can't overspend one budget by
racing each other.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Callable, Optional

from .audit import Ledger
from .db import Database
from .engine import DUPLICATE_WINDOW_S, Context, Prior, evaluate
from .rail import PaymentRail
from .risk_model import get_risk_model
from .schemas import (DecisionIn, Mandate, MandateCreate, MandateSummary, ProposalCreate,
                      ProposalRecord, Stats, Status, Verdict)


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class GuardService:
    def __init__(self, db: Database, ledger: Ledger, rail: PaymentRail,
                 clock: Callable[[], float] = time.time):
        self.db, self.ledger, self.rail, self.clock = db, ledger, rail, clock

    # ---- mandates ---------------------------------------------------------
    def create_mandate(self, body: MandateCreate) -> Mandate:
        now = self.clock()
        row = {
            "id": _id("mdt"), "title": body.title, "user_id": body.user_id,
            "category": body.category, "max_total": body.max_total,
            "allowed_merchants": body.allowed_merchants, "party_size": body.party_size,
            "auto_approve_under": body.auto_approve_under, "created_at": now,
            "expires_at": now + body.expires_in_minutes * 60 if body.expires_in_minutes else None,
        }
        with self.db.transaction():
            self.db.insert_mandate(row)
            self.ledger.append({"type": "mandate.created", "mandate_id": row["id"],
                                "title": row["title"], "category": row["category"],
                                "max_total": row["max_total"]})
        return Mandate(**row)

    def get_mandate(self, mandate_id: str) -> Mandate:
        row = self.db.get_mandate(mandate_id)
        if not row:
            raise NotFound(f"Mandate '{mandate_id}' not found")
        return Mandate(**row)

    def summary(self, mandate_id: str) -> MandateSummary:
        m = self.get_mandate(mandate_id)
        paid, held = self.db.spend_totals(mandate_id)
        return MandateSummary(**m.model_dump(), spent=paid, held=held,
                              remaining=max(round(m.max_total - paid - held, 2), 0))

    def list_summaries(self) -> list:
        return [self.summary(m["id"]) for m in self.db.list_mandates()]

    # ---- proposals --------------------------------------------------------
    def submit(self, mandate_id: str, body: ProposalCreate) -> ProposalRecord:
        now = self.clock()
        with self.db.transaction():
            m = self.get_mandate(mandate_id)
            paid, held = self.db.spend_totals(mandate_id)
            recent = tuple(Prior(r["merchant"], r["amount"], r["created_at"])
                           for r in self.db.active_proposals_since(mandate_id, now - DUPLICATE_WINDOW_S))
            ctx = Context(now=now, spent=paid + held, recent=recent)
            decision = evaluate(m, body, ctx)
            assessment = get_risk_model().score_proposal(
                m, body, ctx, rule_risk=decision.risk, intent_drift=decision.intent_drift
            )

            pid, receipt = _id("prop"), None
            if decision.verdict == Verdict.ALLOW:
                receipt = self.rail.charge(idempotency_key=pid, merchant=body.merchant, amount=body.amount)
                status = Status.EXECUTED
            elif decision.verdict == Verdict.REVIEW:
                status = Status.PENDING
            else:
                status = Status.BLOCKED

            audit_id = self.ledger.append({
                "type": "proposal.evaluated", "proposal_id": pid, "mandate_id": mandate_id,
                "agent_id": body.agent_id, "merchant": body.merchant, "category": body.category,
                "amount": body.amount, "party_size": body.party_size, "rationale": body.rationale,
                "verdict": decision.verdict.value, "reasons": list(decision.reasons),
                "risk": decision.risk, "ml_risk": assessment.ml_risk,
                "intent_drift": decision.intent_drift, "intent_flags": list(decision.intent_flags),
                "risk_disagreement": assessment.disagreement,
                "disagreement_type": assessment.disagreement_type,
                "status": status.value, "receipt": receipt,
            })
            row = {
                "id": pid, "mandate_id": mandate_id, **body.model_dump(), "created_at": now,
                "verdict": decision.verdict.value, "reasons": list(decision.reasons),
                "risk": decision.risk, "ml_risk": assessment.ml_risk,
                "intent_drift": decision.intent_drift, "intent_flags": list(decision.intent_flags),
                "risk_disagreement": assessment.disagreement,
                "disagreement_type": assessment.disagreement_type,
                "risk_drivers": assessment.top_drivers,
                "status": status.value, "receipt": receipt,
                "decided_at": None, "reviewer": None, "audit_id": audit_id, "decision_audit_id": None,
            }
            self.db.insert_proposal(row)
        return ProposalRecord(**row)

    def decide(self, proposal_id: str, body: DecisionIn) -> ProposalRecord:
        now = self.clock()
        with self.db.transaction():
            rec = self.db.get_proposal(proposal_id)
            if not rec:
                raise NotFound(f"Proposal '{proposal_id}' not found")
            if rec["status"] != Status.PENDING.value:
                raise Conflict(f"Proposal is already {rec['status']}")
            m = self.get_mandate(rec["mandate_id"])

            approve, note, receipt = body.approve, None, None
            if approve and m.expires_at is not None and now > m.expires_at:
                approve, note = False, "Mandate expired before the approval, so the purchase was rejected"
            if approve:
                receipt = self.rail.charge(idempotency_key=proposal_id,
                                           merchant=rec["merchant"], amount=rec["amount"])
            status = Status.EXECUTED if approve else Status.REJECTED

            decision_audit_id = self.ledger.append({
                "type": "proposal.decided", "proposal_id": proposal_id, "mandate_id": rec["mandate_id"],
                "approved": approve, "reviewer": body.reviewer, "receipt": receipt, "note": note,
            })
            self.db.update_proposal(proposal_id, status=status.value, receipt=receipt, decided_at=now,
                                    reviewer=body.reviewer, decision_audit_id=decision_audit_id)
            rec = self.db.get_proposal(proposal_id)
        return ProposalRecord(**rec)

    def list_proposals(self, mandate_id: str, status: Optional[str] = None,
                       limit: int = 100) -> list:
        self.get_mandate(mandate_id)
        return [ProposalRecord(**r) for r in self.db.list_proposals(mandate_id, status, limit)]

    def stats(self, mandate_id: Optional[str] = None) -> Stats:
        if mandate_id:
            self.get_mandate(mandate_id)
        s = self.db.stats(mandate_id)
        count = lambda k: s.get(k, (0, 0.0))[0]
        amount = lambda k: s.get(k, (0, 0.0))[1]
        return Stats(
            total=sum(v[0] for v in s.values()),
            executed=count("executed"), pending=count("pending"),
            blocked=count("blocked"), rejected=count("rejected"),
            paid_amount=round(amount("executed"), 2),
            stopped_amount=round(amount("blocked") + amount("rejected"), 2),
        )

    # ---- demo tools -------------------------------------------------------
    def tamper(self) -> int:
        """Rewrite one past amount in the ledger so the chain visibly breaks."""
        for row in self.db.audit_rows():
            event = json.loads(row["event"])
            if "amount" in event:
                event["amount"] = 0.01
                self.db.tamper_audit(row["id"], json.dumps(event, sort_keys=True))
                return row["id"]
        raise Conflict("The ledger has no purchases to edit yet. Run the agent simulation first")
