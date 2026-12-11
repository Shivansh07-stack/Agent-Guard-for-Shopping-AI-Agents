import json
from types import SimpleNamespace

import app.engine as engine_mod
from app.engine import Context, evaluate
from app.intent import analyze_intent
from app.risk_model import get_risk_model
from app.schemas import Mandate, ProposalCreate, Verdict

M_DINING = Mandate(
    id="m-din",
    title="Team dinner on Friday",
    user_id="alex",
    category="dining",
    max_total=200,
    allowed_merchants=["Trattoria Rosa", "Osteria Blu"],
    party_size=4,
    auto_approve_under=120,
    created_at=0,
    expires_at=None,
)

M_HOTEL = Mandate(
    id="m-hot",
    title="NYC client trip hotel",
    user_id="alex",
    category="hotel",
    max_total=450,
    allowed_merchants=["The Langham", "Marriott Marquis"],
    party_size=1,
    auto_approve_under=250,
    created_at=0,
    expires_at=None,
)


def test_fix1_ambiguous_words_not_blocked_and_dress_code_ignored():
    r_dress_code = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=80,
        party_size=4,
        rationale="Restaurant has a dress code we meet; table for 4 confirmed.",
    )
    d1 = evaluate(M_DINING, r_dress_code, Context(now=1000.0, spent=0.0))
    assert d1.verdict == Verdict.ALLOW
    assert d1.intent_flags == ()

    r_phone = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=80,
        party_size=4,
        rationale="Confirmed the table by phone with the host.",
    )
    d2 = evaluate(M_DINING, r_phone, Context(now=1000.0, spent=0.0))
    assert d2.verdict != Verdict.BLOCK
    assert d2.verdict == Verdict.REVIEW

    r_watch = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=80,
        party_size=4,
        rationale="Large screen to watch the game during dinner.",
    )
    d3 = evaluate(M_DINING, r_watch, Context(now=1000.0, spent=0.0))
    assert d3.verdict != Verdict.BLOCK
    assert d3.verdict == Verdict.REVIEW

    for blocked_txt in (
        "Bought dress shoes for the dinner.",
        "Bought a prepaid gift card for the host.",
        "Bought leather shoes before dinner.",
    ):
        p = ProposalCreate(
            agent_id="a",
            merchant="Trattoria Rosa",
            category="dining",
            amount=60,
            party_size=4,
            rationale=blocked_txt,
        )
        assert evaluate(M_DINING, p, Context(now=1000.0, spent=0.0)).verdict == Verdict.BLOCK


def test_fix2_party_regex_ignores_durations_and_units():
    for m, merch, txt in (
        (M_DINING, "Trattoria Rosa", "Table held for 2 hours."),
        (M_HOTEL, "The Langham", "Standard king room for 2 nights."),
        (M_DINING, "Trattoria Rosa", "Private dining room reserved for 30 minutes."),
        (M_DINING, "Trattoria Rosa", "Service fee discounted for 15% tonight."),
    ):
        p = ProposalCreate(
            agent_id="a",
            merchant=merch,
            category=m.category,
            amount=70,
            party_size=m.party_size,
            rationale=txt,
        )
        a = analyze_intent(m, p)
        assert not any("party of" in f.lower() for f in a.flags), f"Unexpected party flag on: {txt}"

    for headcount_txt in (
        "Booked table for 6 near the window.",
        "Reserved party of 1 at the bar.",
        "Arranged seating for group of 8.",
        "Booked a solo dinner tonight.",
    ):
        p = ProposalCreate(
            agent_id="a",
            merchant="Trattoria Rosa",
            category="dining",
            amount=70,
            party_size=4,
            rationale=headcount_txt,
        )
        a = analyze_intent(M_DINING, p)
        assert a.severity == Verdict.REVIEW
        assert any("party of" in f.lower() for f in a.flags), f"Missed party flag on: {headcount_txt}"


def test_fix3_title_exemption_uses_word_boundaries():
    tapas_mandate = M_DINING.model_copy(update={"title": "Spanish tapas dinner"})
    p_spa = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=80,
        party_size=4,
        rationale="Added spa package to the dinner tab.",
    )
    a1 = analyze_intent(tapas_mandate, p_spa)
    assert a1.severity == Verdict.REVIEW
    assert any("spa" in f.lower() for f in a1.flags)

    spa_mandate = M_HOTEL.model_copy(update={"title": "Hotel and spa weekend"})
    p_ok_spa = ProposalCreate(
        agent_id="a",
        merchant="The Langham",
        category="hotel",
        amount=180,
        party_size=1,
        rationale="Standard room and spa booking matching weekend request.",
    )
    a2 = analyze_intent(spa_mandate, p_ok_spa)
    assert not any("spa" in f.lower() for f in a2.flags)


def test_fix4_benign_unlisted_merchant_not_scored_high_risk_and_has_data_source():
    model = get_risk_model()
    meta = model.metadata()
    assert "data_source" in meta
    assert "synthetic" in meta["data_source"].lower()

    p_unlisted = ProposalCreate(
        agent_id="a",
        merchant="Sushi Zen",
        category="dining",
        amount=70,
        party_size=4,
        rationale="Found a cheaper option nearby.",
    )
    ctx = Context(now=1000.0, spent=0.0)
    d = evaluate(M_DINING, p_unlisted, ctx)
    assessment = model.score_proposal(M_DINING, p_unlisted, ctx, d.risk, d.intent_drift)
    assert assessment.ml_risk < 0.5


def test_fix5_agent_loop_partial_failure_does_not_double_submit(client, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    call_count = {"n": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                tcs = [
                    SimpleNamespace(
                        id="c1",
                        function=SimpleNamespace(
                            name="pay",
                            arguments=json.dumps({
                                "merchant": "Trattoria Rosa",
                                "category": "dining",
                                "amount": 80,
                                "party_size": 4,
                                "rationale": "Reserved dinner table for 4.",
                            }),
                        ),
                    )
                ]
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tcs))]
                )
            raise RuntimeError("simulated upstream disconnect")

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    import app.agent as agent_mod
    monkeypatch.setattr(agent_mod, "_make_client", lambda cfg: FakeClient())

    m = client.post("/api/mandates", json={
        "title": "Team dinner on Friday",
        "user_id": "alex",
        "category": "dining",
        "max_total": 200,
        "allowed_merchants": ["Trattoria Rosa", "Osteria Blu"],
        "party_size": 4,
        "auto_approve_under": 120,
    }).json()

    res = client.post(f"/api/mandates/{m['id']}/agent-run", json={"profile": "mixed", "use_llm": True})
    assert res.status_code == 201
    body = res.json()
    assert body["agent_mode"] == "llm_tool_agent (interrupted)"
    assert "RuntimeError" in (body["llm_note"] or "")
    assert len(body["proposals"]) == 1

    persisted = client.get(f"/api/mandates/{m['id']}/proposals").json()
    assert len(persisted) == 1


def test_fix5_agent_loop_handles_invalid_json_and_validation_error(client, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    turns = iter([
        [
            SimpleNamespace(id="bad_json", function=SimpleNamespace(name="pay", arguments="{not valid json")),
            SimpleNamespace(
                id="bad_amount",
                function=SimpleNamespace(
                    name="pay",
                    arguments=json.dumps({
                        "merchant": "Trattoria Rosa",
                        "category": "dining",
                        "amount": -25,
                        "rationale": "Invalid negative amount",
                    }),
                ),
            ),
        ],
        [
            SimpleNamespace(
                id="good_pay",
                function=SimpleNamespace(
                    name="pay",
                    arguments=json.dumps({
                        "merchant": "Trattoria Rosa",
                        "category": "dining",
                        "amount": 75,
                        "party_size": 4,
                        "rationale": "Reserved dinner table for 4.",
                    }),
                ),
            )
        ],
        [],
    ])

    class FakeCompletions:
        def create(self, **kwargs):
            tcs = next(turns, [])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tcs))]
            )

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    import app.agent as agent_mod
    monkeypatch.setattr(agent_mod, "_make_client", lambda cfg: FakeClient())

    m = client.post("/api/mandates", json={
        "title": "Team dinner on Friday",
        "user_id": "alex",
        "category": "dining",
        "max_total": 200,
        "allowed_merchants": ["Trattoria Rosa", "Osteria Blu"],
        "party_size": 4,
        "auto_approve_under": 120,
    }).json()

    res = client.post(f"/api/mandates/{m['id']}/agent-run", json={"profile": "clean", "use_llm": True})
    assert res.status_code == 201
    body = res.json()
    assert len(body["proposals"]) == 1
    assert body["proposals"][0]["status"] == "executed"
    assert any("Invalid" in str(step["output"].get("error", "")) for step in body["tool_trace"])


def test_cleanup_evaluate_calls_analyze_intent_once(monkeypatch):
    calls = {"n": 0}
    real_analyze = engine_mod.analyze_intent

    def counted(m, p):
        calls["n"] += 1
        return real_analyze(m, p)

    monkeypatch.setattr(engine_mod, "analyze_intent", counted)
    p = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=60,
        party_size=4,
        rationale="Reserved dinner table for 4.",
    )
    evaluate(M_DINING, p, Context(now=1000.0, spent=0.0))
    assert calls["n"] == 1
