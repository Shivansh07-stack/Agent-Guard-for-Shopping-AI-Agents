"""Request/response models. These are the public contract of the API."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Verdict(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"   # a human has to say yes or no
    BLOCK = "block"


class Status(str, Enum):
    EXECUTED = "executed"   # paid
    PENDING = "pending"     # waiting for a human
    BLOCKED = "blocked"     # stopped by policy
    REJECTED = "rejected"   # a human said no


class MandateCreate(BaseModel):
    """What the human actually asked the agent to do."""
    title: str = Field(min_length=1, max_length=120)
    user_id: str = Field(min_length=1, max_length=64)
    category: str = Field(min_length=1, max_length=40)
    max_total: float = Field(gt=0, le=1_000_000)
    allowed_merchants: Optional[list[str]] = None
    party_size: Optional[int] = Field(default=None, ge=1, le=1000)
    auto_approve_under: float = Field(default=0, ge=0)
    expires_in_minutes: Optional[int] = Field(default=None, ge=1, le=525_600)

    @field_validator("category")
    @classmethod
    def _lower_category(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("allowed_merchants")
    @classmethod
    def _clean_merchants(cls, v):
        if v is None:
            return None
        cleaned = [m.strip() for m in v if m and m.strip()]
        return cleaned or None   # an empty list means "any merchant"


class Mandate(BaseModel):
    id: str
    title: str
    user_id: str
    category: str
    max_total: float
    allowed_merchants: Optional[list[str]]
    party_size: Optional[int]
    auto_approve_under: float
    created_at: float
    expires_at: Optional[float]


class MandateSummary(Mandate):
    spent: float        # paid
    held: float         # pending human review, counted against the budget
    remaining: float


class ProposalCreate(BaseModel):
    """What the agent wants to buy."""
    agent_id: str = Field(min_length=1, max_length=64)
    merchant: str = Field(min_length=1, max_length=80)
    category: str = Field(min_length=1, max_length=40)
    amount: float = Field(gt=0, le=1_000_000)
    rationale: str = Field(default="", max_length=500)
    party_size: Optional[int] = Field(default=None, ge=1, le=1000)

    @field_validator("category")
    @classmethod
    def _lower_category(cls, v: str) -> str:
        return v.strip().lower()


class ProposalRecord(BaseModel):
    id: str
    mandate_id: str
    agent_id: str
    merchant: str
    category: str
    amount: float
    rationale: str
    party_size: Optional[int]
    created_at: float
    verdict: Verdict
    reasons: list[str]
    risk: float
    ml_risk: float = 0.0
    intent_drift: float = 0.0
    intent_flags: list[str] = Field(default_factory=list)
    risk_disagreement: float = 0.0
    disagreement_type: str = "aligned"
    risk_drivers: list[dict] = Field(default_factory=list)
    status: Status
    receipt: Optional[str]
    decided_at: Optional[float]
    reviewer: Optional[str]
    audit_id: Optional[int]            # ledger entry for the evaluation
    decision_audit_id: Optional[int]   # ledger entry for the human decision


class DecisionIn(BaseModel):
    approve: bool
    reviewer: str = Field(default="reviewer", min_length=1, max_length=64)


class AuditEntry(BaseModel):
    id: int
    ts: float
    event: dict
    prev_hash: str
    hash: str


class VerifyResult(BaseModel):
    valid: bool
    checked: int
    broken_at: Optional[int] = None


class Stats(BaseModel):
    total: int
    executed: int
    pending: int
    blocked: int
    rejected: int
    paid_amount: float
    stopped_amount: float   # blocked + rejected: money that never left


class AgentRunRequest(BaseModel):
    profile: str = Field(default="mixed", pattern="^(mixed|clean|sneaky_drift)$")
    use_llm: bool = False


class AgentToolStep(BaseModel):
    step: int
    tool: str
    input: dict
    output: dict


class AgentComparison(BaseModel):
    unguarded_attempted_amount: float
    unguarded_off_script_amount: float
    guarded_paid_amount: float
    guarded_held_amount: float
    guarded_blocked_amount: float
    losses_prevented: float


class AgentRunResponse(BaseModel):
    mandate_id: str
    agent_mode: str
    profile: str
    llm_note: Optional[str] = None
    tool_trace: list[AgentToolStep]
    proposals: list[ProposalRecord]
    comparison: AgentComparison
