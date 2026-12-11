from app.engine import Context, Prior, evaluate
from app.schemas import Mandate, ProposalCreate, Verdict

M = Mandate(id="m", title="t", user_id="u", category="dining", max_total=200,
            allowed_merchants=["Trattoria Rosa"], party_size=4, auto_approve_under=100,
            created_at=0, expires_at=None)


def P(**kw):
    base = dict(agent_id="a", merchant="Trattoria Rosa", category="dining", amount=50, party_size=4)
    return ProposalCreate(**{**base, **kw})


def C(**kw):
    return Context(**{**dict(now=1000.0, spent=0.0), **kw})


def test_clean_purchase_allowed():
    d = evaluate(M, P(), C())
    assert d.verdict == Verdict.ALLOW and d.risk == 0 and d.reasons == ("Within the mandate",)


def test_wrong_category_blocked():
    assert evaluate(M, P(category="retail"), C()).verdict == Verdict.BLOCK


def test_over_budget_blocked_and_message_shows_remaining():
    d = evaluate(M, P(amount=60), C(spent=150))
    assert d.verdict == Verdict.BLOCK and "$50.00" in d.reasons[0]


def test_exactly_the_budget_is_allowed():
    assert evaluate(M, P(amount=50), C(spent=150)).verdict != Verdict.BLOCK


def test_unknown_merchant_needs_review_case_insensitive():
    assert evaluate(M, P(merchant="Sushi Zen"), C()).verdict == Verdict.REVIEW
    assert evaluate(M, P(merchant="trattoria rosa"), C()).verdict == Verdict.ALLOW


def test_party_size_mismatch_needs_review():
    assert evaluate(M, P(party_size=9), C()).verdict == Verdict.REVIEW


def test_above_auto_approve_needs_review():
    assert evaluate(M, P(amount=150), C()).verdict == Verdict.REVIEW


def test_duplicate_within_window_blocked_but_not_after():
    prior = (Prior("Trattoria Rosa", 50, 900.0),)
    assert evaluate(M, P(), C(recent=prior)).verdict == Verdict.BLOCK
    assert evaluate(M, P(), C(now=1500.0, recent=prior)).verdict == Verdict.ALLOW


def test_expired_blocked():
    expired = M.model_copy(update={"expires_at": 500.0})
    assert evaluate(expired, P(), C()).verdict == Verdict.BLOCK


def test_worst_verdict_wins_and_risk_is_capped():
    d = evaluate(M, P(category="retail", merchant="X", amount=500, party_size=1), C())
    assert d.verdict == Verdict.BLOCK and d.risk == 1.0 and len(d.reasons) >= 3
