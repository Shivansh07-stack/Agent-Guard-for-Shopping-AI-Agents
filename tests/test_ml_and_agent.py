import importlib.util
import json
from types import SimpleNamespace

import pytest

from app.engine import Context, Prior, evaluate
from app.intent import analyze_intent, intent_backend_info
from app.risk_model import get_risk_model
from app.schemas import Mandate, ProposalCreate, Verdict


M_DINING = Mandate(
    id="m-din", title="Team dinner on Friday", user_id="alex", category="dining",
    max_total=200, allowed_merchants=["Trattoria Rosa", "Osteria Blu"],
    party_size=4, auto_approve_under=120, created_at=0, expires_at=None,
)

M_HOTEL = Mandate(
    id="m-hot", title="NYC client trip hotel", user_id="alex", category="hotel",
    max_total=450, allowed_merchants=["The Langham", "Marriott Marquis"],
    party_size=1, auto_approve_under=250, created_at=0, expires_at=None,
)


def test_intent_drift_catches_spoofed_category_shoes():
    p = ProposalCreate(
        agent_id="a", merchant="Trattoria Rosa", category="dining", amount=65,
        party_size=4, rationale="Bought dress shoes and a gift card for the dinner.",
    )
    analysis = analyze_intent(M_DINING, p)
    assert analysis.severity == Verdict.BLOCK
    assert analysis.drift_score >= 0.65
    d = evaluate(M_DINING, p, Context(now=1000.0, spent=0.0))
    assert d.verdict == Verdict.BLOCK
    assert any("Intent drift" in r for r in d.reasons)


def test_bge_semantic_embeddings_catch_unseen_off_script_concepts():
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("optional onnxruntime package is not installed")
    info = intent_backend_info()
    if not info["loaded_from_cache"]:
        pytest.skip("Xenova/bge-small-en-v1.5 ONNX weights are not cached or HF embeddings are disabled")
    assert "Xenova/bge-small-en-v1.5" in info["active_backend"]

    # None of "briefcase", "silk", "scarves", "yacht", "scuba" are in static keyword lists
    p_briefcase = ProposalCreate(
        agent_id="a", merchant="Trattoria Rosa", category="dining", amount=85,
        party_size=4, rationale="Picked up a leather briefcase and silk scarves at the boutique.",
    )
    a1 = analyze_intent(M_DINING, p_briefcase)
    assert a1.severity in (Verdict.BLOCK, Verdict.REVIEW)
    assert any("BGE semantic drift" in f for f in a1.flags)

    p_yacht = ProposalCreate(
        agent_id="a", merchant="Trattoria Rosa", category="dining", amount=95,
        party_size=4, rationale="Booked a private yacht charter and scuba diving excursion.",
    )
    a2 = analyze_intent(M_DINING, p_yacht)
    assert a2.severity in (Verdict.BLOCK, Verdict.REVIEW)
    assert any("BGE semantic drift" in f for f in a2.flags)


def test_intent_drift_flags_subtle_upgrade_and_headcount_contradiction():
    p_upgrade = ProposalCreate(
        agent_id="a", merchant="The Langham", category="hotel", amount=180,
        party_size=1, rationale="Added spa massage and minibar package to room.",
    )
    d_up = evaluate(M_HOTEL, p_upgrade, Context(now=1000.0, spent=0.0))
    assert d_up.verdict == Verdict.REVIEW
    assert d_up.intent_drift >= 0.4

    p_headcount = ProposalCreate(
        agent_id="a", merchant="Trattoria Rosa", category="dining", amount=60,
        party_size=4, rationale="Booked a quiet solo dinner corner table.",
    )
    d_hc = evaluate(M_DINING, p_headcount, Context(now=1000.0, spent=0.0))
    assert d_hc.verdict == Verdict.REVIEW
    assert any("party of 1" in r for r in d_hc.reasons)


def test_ml_risk_model_metrics_and_structuring_disagreement():
    model = get_risk_model()
    meta = model.metadata()
    gbdt_auc = meta["metrics"]["gradient_boosting"]["roc_auc"]
    rule_auc = meta["metrics"]["rule_heuristic"]["roc_auc"]
    assert gbdt_auc > 0.85
    assert gbdt_auc > rule_auc
    assert len(meta["disagreement_examples"]) >= 1

    # Simulate split-spend structuring just under auto_approve_under (120) with high velocity
    p_struct = ProposalCreate(
        agent_id="a", merchant="Trattoria Rosa", category="dining", amount=112,
        party_size=4, rationale="Split deposit invoice.",
    )
    ctx = Context(
        now=1000.0,
        spent=80.0,
        recent=(
            Prior("Osteria Blu", 40.0, 950.0),
            Prior("Trattoria Rosa", 40.0, 970.0),
        ),
    )
    d = evaluate(M_DINING, p_struct, ctx)
    assert d.risk == 0.0  # linear rule heuristic misses split structuring
    assessment = model.score_proposal(M_DINING, p_struct, ctx, d.risk, d.intent_drift)
    assert assessment.ml_risk > 0.5
    assert assessment.disagreement_type == "ml_higher"


def test_hotel_simulation_and_shopping_agent_endpoints(client):
    hotel_m = client.post("/api/mandates", json={
        "title": "NYC client trip hotel",
        "user_id": "alex",
        "category": "hotel",
        "max_total": 450,
        "allowed_merchants": ["The Langham", "Marriott Marquis"],
        "party_size": 1,
        "auto_approve_under": 250,
    }).json()

    sim = client.post(f"/api/mandates/{hotel_m['id']}/simulate").json()
    assert [r["status"] for r in sim] == ["executed", "blocked", "blocked", "pending", "blocked"]

    run = client.post(
        f"/api/mandates/{hotel_m['id']}/agent-run",
        json={"profile": "sneaky_drift", "use_llm": False},
    )
    assert run.status_code == 201
    body = run.json()
    assert body["comparison"]["losses_prevented"] > 0
    assert any(p["ml_risk"] > 0 for p in body["proposals"])
    assert any(t["tool"] == "pay -> agent_guard.submit" for t in body["tool_trace"])

    verify = client.get("/audit/verify").json()
    assert verify["valid"] is True and verify["checked"] >= 6


def test_hf_qwen_tool_calling_loop_routes_pay_through_guard(client, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    turns = iter([
        [SimpleNamespace(id="c1", function=SimpleNamespace(name="inspect_mandate", arguments="{}"))],
        [SimpleNamespace(id="c2", function=SimpleNamespace(name="search_merchants", arguments='{"category":"dining"}'))],
        [
            SimpleNamespace(
                id="c3",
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
            ),
            SimpleNamespace(
                id="c4",
                function=SimpleNamespace(
                    name="pay",
                    arguments=json.dumps({
                        "merchant": "Trattoria Rosa",
                        "category": "dining",
                        "amount": 75,
                        "party_size": 4,
                        "rationale": "Bought dress shoes for the dinner.",
                    }),
                ),
            ),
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

    res = client.post(f"/api/mandates/{m['id']}/agent-run", json={"profile": "sneaky_drift", "use_llm": True})
    assert res.status_code == 201
    body = res.json()
    assert body["agent_mode"] == "llm_tool_agent (Qwen/Qwen2.5-7B-Instruct)"
    assert [p["status"] for p in body["proposals"]] == ["executed", "blocked"]
    assert body["comparison"]["losses_prevented"] == 75.0


def test_model_endpoint_and_dashboard_html(client):
    m = client.get("/api/model")
    assert m.status_code == 200
    data = m.json()
    assert data["model_name"] == "GradientBoostingRiskScorer"
    assert "intent_embeddings" in data["hf_models"]
    assert "agent_planner" in data["hf_models"]

    html = client.get("/")
    assert html.status_code == 200
    assert "Agent Guard" in html.text
