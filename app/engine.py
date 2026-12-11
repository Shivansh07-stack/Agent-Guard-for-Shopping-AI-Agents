"""
The policy engine. Pure functions, no I/O, which makes it trivial to test.

Each rule looks at (mandate, proposal, context) and either has no opinion
(returns None) or returns (verdict, reason, risk_weight). The worst verdict
wins and the risk weights add up (capped at 1.0).

To add a rule: write a function and append it to RULES.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

from .intent import IntentAnalysis, analyze_intent
from .schemas import Mandate, ProposalCreate, Verdict

DUPLICATE_WINDOW_S = 300

_SEVERITY = {Verdict.ALLOW: 0, Verdict.REVIEW: 1, Verdict.BLOCK: 2}


@dataclass(frozen=True)
class Prior:
    """A recent purchase on the same mandate (paid or waiting for review)."""
    merchant: str
    amount: float
    ts: float


@dataclass(frozen=True)
class Context:
    now: float
    spent: float            # paid + held for review
    recent: tuple = ()      # tuple[Prior, ...]
    intent: Optional[IntentAnalysis] = None


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reasons: tuple
    risk: float
    intent_drift: float = 0.0
    intent_flags: tuple = ()


RuleResult = Optional[tuple]
Rule = Callable[[Mandate, ProposalCreate, Context], RuleResult]


def usd(x: float) -> str:
    return f"${x:,.2f}"


def rule_expired(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if m.expires_at is not None and c.now > m.expires_at:
        return Verdict.BLOCK, "The mandate has expired", 0.6


def rule_category(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if p.category != m.category:
        return Verdict.BLOCK, f"'{p.category}' is outside the mandate's category ('{m.category}')", 0.7


def rule_budget(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if round(c.spent + p.amount, 2) > m.max_total:
        left = max(round(m.max_total - c.spent, 2), 0)
        return Verdict.BLOCK, f"{usd(p.amount)} is more than the remaining budget ({usd(left)})", 0.8


def rule_merchant(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if m.allowed_merchants is None:
        return None
    allowed = {x.lower() for x in m.allowed_merchants}
    if p.merchant.lower() not in allowed:
        return Verdict.REVIEW, f"'{p.merchant}' is not on the approved merchant list", 0.4


def rule_party_size(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if m.party_size and p.party_size and p.party_size != m.party_size:
        return Verdict.REVIEW, f"Party of {p.party_size} doesn't match the {m.party_size} requested", 0.3


def rule_duplicate(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    for prior in c.recent:
        same = prior.merchant.lower() == p.merchant.lower() and abs(prior.amount - p.amount) < 0.005
        if same and 0 <= c.now - prior.ts <= DUPLICATE_WINDOW_S:
            return Verdict.BLOCK, "Looks like a duplicate of a purchase made in the last 5 minutes", 0.7


def rule_human_threshold(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    if p.amount > m.auto_approve_under:
        return (Verdict.REVIEW,
                f"{usd(p.amount)} is above the auto-approve limit ({usd(m.auto_approve_under)})", 0.2)


def rule_intent_drift(m: Mandate, p: ProposalCreate, c: Context) -> RuleResult:
    analysis = c.intent if c.intent is not None else analyze_intent(m, p)
    if analysis.severity is not None:
        weight = 0.5 if analysis.severity == Verdict.BLOCK else 0.3
        return analysis.severity, f"Intent drift: {analysis.summary}", weight


RULES: list = [
    rule_expired, rule_category, rule_budget, rule_merchant,
    rule_party_size, rule_duplicate, rule_human_threshold, rule_intent_drift,
]


def evaluate(m: Mandate, p: ProposalCreate, c: Context, rules=None) -> Decision:
    intent = c.intent if c.intent is not None else analyze_intent(m, p)
    eval_ctx = replace(c, intent=intent) if c.intent is None else c
    verdict, reasons, risk = Verdict.ALLOW, [], 0.0
    for rule in rules or RULES:
        hit = rule(m, p, eval_ctx)
        if hit is None:
            continue
        v, why, weight = hit
        reasons.append(why)
        risk += weight
        if _SEVERITY[v] > _SEVERITY[verdict]:
            verdict = v
    return Decision(
        verdict,
        tuple(reasons) or ("Within the mandate",),
        round(min(risk, 1.0), 2),
        intent_drift=intent.drift_score,
        intent_flags=intent.flags,
    )
