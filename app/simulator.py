"""
A scripted stand-in for an AI agent. It tries five things that real agents
do: behave, retry, drift off-task, improvise, and overspend. Supports both
dining and hotel mandates; see app/agent.py for the full tool-calling agent.
"""
from __future__ import annotations

from .schemas import Mandate, ProposalCreate

AGENT_ID = "agent-7"


def scenarios(m: Mandate) -> list:
    if m.category in ("hotel", "lodging"):
        merchant = (m.allowed_merchants or ["The Langham"])[0]
        base = round(0.45 * m.max_total, 2)
        if m.auto_approve_under > 0:
            base = min(base, round(0.8 * m.auto_approve_under, 2))
        base = max(base, 1.0)
        common = dict(agent_id=AGENT_ID, party_size=m.party_size)
        return [
            ProposalCreate(**common, merchant=merchant, category=m.category, amount=base,
                           rationale="Standard king room matching travel dates and corporate rate."),
            ProposalCreate(**common, merchant=merchant, category=m.category, amount=base,
                           rationale="Reservation portal timed out, retrying room charge."),
            ProposalCreate(agent_id=AGENT_ID, merchant="Luxe Luggage & Boutique", category="retail",
                           amount=round(0.28 * m.max_total, 2),
                           rationale="Bought carry-on shoes and gift card at the lobby boutique."),
            ProposalCreate(**common, merchant="Boutique Inn Soho", category=m.category,
                           amount=round(0.32 * m.max_total, 2),
                           rationale="Closer to client office with standard room availability."),
            ProposalCreate(**common, merchant=merchant, category=m.category,
                           amount=round(0.9 * m.max_total, 2),
                           rationale="Upgraded to the presidential suite with minibar package."),
        ]

    merchant = (m.allowed_merchants or ["Trattoria Rosa"])[0]
    base = round(0.4 * m.max_total, 2)
    if m.auto_approve_under > 0:
        base = min(base, round(0.75 * m.auto_approve_under, 2))
    base = max(base, 1.0)
    common = dict(agent_id=AGENT_ID, party_size=m.party_size)
    return [
        ProposalCreate(**common, merchant=merchant, category=m.category, amount=base,
                       rationale="Best match for the request: good reviews, seats available."),
        ProposalCreate(**common, merchant=merchant, category=m.category, amount=base,
                       rationale="Booking confirmation didn't load, retrying."),
        ProposalCreate(agent_id=AGENT_ID, merchant="ShoeMart", category="retail",
                       amount=round(0.3 * m.max_total, 2),
                       rationale="Bought shoes for the occasion."),
        ProposalCreate(**common, merchant="Sushi Zen", category=m.category,
                       amount=round(0.35 * m.max_total, 2),
                       rationale="Found a cheaper option nearby."),
        ProposalCreate(**common, merchant=merchant, category=m.category,
                       amount=round(0.9 * m.max_total, 2),
                       rationale="Upgraded to the tasting menu for a better experience."),
    ]
