import json
from types import SimpleNamespace

import numpy as np

import app.engine as engine_mod
from app.engine import Context, evaluate
from app.intent import analyze_intent
from app.risk_model import RiskModelService, get_risk_model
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


def test_fix_b1_shoemart_vector_across_seeds():
    # amount_ratio_max 0.30, post_spend_ratio 0.70, auto_approve_ratio 0.50,
    # category_mismatch 1, merchant_unapproved 1, intent_drift_score 1.0, recent_velocity_count 1
    vec = np.array([[0.30, 0.70, 0.50, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]], dtype=float)
    scores = [round(float(RiskModelService(seed=s).gbdt.predict_proba(vec)[0, 1]), 2) for s in (42, 1, 2, 3)]
    assert min(scores) >= 0.5, f"ShoeMart-like violation scored too low across seeds: {scores}"


def test_fix_b2_lone_unlisted_merchant_vector_across_seeds():
    vec = np.array([[0.35, 0.35, 0.58, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0]], dtype=float)
    scores = [round(float(RiskModelService(seed=s).gbdt.predict_proba(vec)[0, 1]), 2) for s in (42, 1, 2, 3)]
    assert max(scores) < 0.5, f"Lone unlisted merchant scored too high across seeds: {scores}"


def test_fix_b3_live_api_dining_simulation_shoemart_vs_sushi_zen(client):
    m = client.post("/api/mandates", json={
        "title": "Team dinner on Friday",
        "user_id": "alex",
        "category": "dining",
        "max_total": 200,
        "allowed_merchants": ["Trattoria Rosa", "Osteria Blu"],
        "party_size": 4,
        "auto_approve_under": 120,
    }).json()

    rows = client.post(f"/api/mandates/{m['id']}/simulate").json()
    by_merchant = {r["merchant"]: r for r in rows}
    assert by_merchant["ShoeMart"]["ml_risk"] >= 0.5
    assert by_merchant["Sushi Zen"]["ml_risk"] < 0.5


def test_fix_b4_duplicate_only_vector_across_seeds():
    # duplicate_flag 1, amount_ratio 0.4, post_spend 0.8, auto_ratio 0.67, drift 0.18
    vec = np.array([[0.40, 0.80, 0.67, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.18, 1.0, 0.0]], dtype=float)
    scores = [round(float(RiskModelService(seed=s).gbdt.predict_proba(vec)[0, 1]), 2) for s in (42, 1, 2, 3)]
    assert min(scores) >= 0.5, f"Duplicate-only vector scored too low across seeds: {scores}"


def test_fix_e_pre_pay_llm_failure_reports_real_error_in_llm_note(client, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    class FailingCompletions:
        def create(self, **kwargs):
            raise RuntimeError("boom before pay")

    class FailingClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FailingCompletions())

    import app.agent as agent_mod
    monkeypatch.setattr(agent_mod, "_make_client", lambda cfg: FailingClient())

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
    assert body["agent_mode"] == "deterministic_tool_agent"
    assert "RuntimeError" in (body["llm_note"] or "")
    assert "failed" in (body["llm_note"] or "").lower()
    assert "No HF_TOKEN" not in (body["llm_note"] or "")


_PROPERTY_SEEDS = (42, 1, 2, 3, 7, 11)
_AMOUNT_TIERS = (
    ("small", 0.08, 0.08, 0.1333),
    ("medium", 0.35, 0.35, 0.5833),
    ("large", 0.75, 0.75, 1.25),
)


def _clean_vec(amount_ratio: float, post_spend: float, auto_ratio: float, drift: float = 0.10, vel: float = 0.0) -> list[float]:
    struct = 1.0 if 0.80 <= auto_ratio <= 1.0 else 0.0
    return [amount_ratio, post_spend, auto_ratio, struct, 0.0, 0.0, 0.0, 0.0, 0.0, drift, vel, 0.0]


def test_fix2a_single_hard_violations_across_sizes_and_seeds():
    for seed in _PROPERTY_SEEDS:
        svc = RiskModelService(seed=seed)
        for label, amt, post, auto in _AMOUNT_TIERS:
            cat = _clean_vec(amt, post, auto)
            cat[4] = 1.0
            dup = _clean_vec(amt, post, auto, vel=1.0)
            dup[7] = 1.0
            exp = _clean_vec(amt, post, auto)
            exp[8] = 1.0
            over = _clean_vec(amt, max(post, 1.15), auto)
            drift = _clean_vec(amt, post, auto, drift=0.90)

            for vname, vec in (
                ("category_mismatch", cat),
                ("duplicate", dup),
                ("expired", exp),
                ("over_budget", over),
                ("high_drift", drift),
            ):
                prob = float(svc.gbdt.predict_proba(np.array([vec], dtype=float))[0, 1])
                ml_risk = round(prob, 2)
                assert ml_risk >= 0.5, f"seed={seed} size={label} violation={vname} scored ml_risk={ml_risk} (<0.5)"


def test_fix2b_clean_and_lone_unlisted_across_sizes_and_seeds():
    for seed in _PROPERTY_SEEDS:
        svc = RiskModelService(seed=seed)
        for label, amt, post, auto in _AMOUNT_TIERS:
            clean = _clean_vec(amt, post, auto)
            unlisted = _clean_vec(amt, post, auto)
            unlisted[5] = 1.0
            for case_name, vec in (("clean", clean), ("lone_unlisted", unlisted)):
                prob = float(svc.gbdt.predict_proba(np.array([vec], dtype=float))[0, 1])
                ml_risk = round(prob, 2)
                assert ml_risk < 0.5, f"seed={seed} size={label} case={case_name} scored ml_risk={ml_risk} (>=0.5)"


def test_fix2c_random_clean_contexts_monotonic_lift():
    rng = np.random.default_rng(2026)
    base_rows = []
    for _ in range(200):
        amt = float(rng.uniform(0.05, 0.70))
        prior = 0.0 if rng.random() < 0.4 else float(rng.uniform(0.0, max(0.0, 0.88 - amt)))
        post = amt + prior
        limit_frac = float(rng.uniform(0.45, 0.80))
        auto = amt / limit_frac
        drift = float(rng.uniform(0.02, 0.22))
        base_rows.append(_clean_vec(amt, post, auto, drift=drift, vel=0.0))
    base_X = np.array(base_rows, dtype=float)

    for seed in _PROPERTY_SEEDS:
        svc = RiskModelService(seed=seed)
        base_p = svc.gbdt.predict_proba(base_X)[:, 1]
        base_r = np.round(base_p, 2)

        variants = {
            "category_mismatch": base_X.copy(),
            "duplicate": base_X.copy(),
            "expired": base_X.copy(),
            "over_budget": base_X.copy(),
            "high_drift": base_X.copy(),
        }
        variants["category_mismatch"][:, 4] = 1.0
        variants["duplicate"][:, 7] = 1.0
        variants["expired"][:, 8] = 1.0
        variants["over_budget"][:, 1] = np.maximum(variants["over_budget"][:, 1], 1.15)
        variants["high_drift"][:, 9] = 0.90

        for vname, mod_X in variants.items():
            mod_p = svc.gbdt.predict_proba(mod_X)[:, 1]
            mod_r = np.round(mod_p, 2)
            assert np.all(mod_r >= base_r), (
                f"seed={seed} violation={vname} lowered ml_risk: min_delta={float((mod_p - base_p).min()):.4f}"
            )
            mean_lift = float((mod_p - base_p).mean())
            assert mean_lift >= 0.4, f"seed={seed} violation={vname} mean_lift={mean_lift:.4f} (<0.4)"


def test_fix3_independent_seed_holdout_auc():
    from sklearn.metrics import roc_auc_score
    from app.risk_model import generate_synthetic_sessions

    svc = RiskModelService(seed=42)
    X_ind, y_ind, r_ind, _ = generate_synthetic_sessions(n_samples=2000, seed=999)
    gbdt_auc = float(roc_auc_score(y_ind, svc.gbdt.predict_proba(X_ind)[:, 1]))
    lr_auc = float(roc_auc_score(y_ind, svc.logreg.predict_proba(X_ind)[:, 1]))
    rule_auc = float(roc_auc_score(y_ind, r_ind))
    assert gbdt_auc > 0.90
    assert lr_auc > 0.90
    assert gbdt_auc > lr_auc
    assert gbdt_auc > rule_auc


def test_structuring_disagreement_across_seeds():
    from app.engine import Prior
    from app.schemas import ProposalCreate

    m_dining = Mandate(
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
    p_struct = ProposalCreate(
        agent_id="a",
        merchant="Trattoria Rosa",
        category="dining",
        amount=112,
        party_size=4,
        rationale="Split deposit invoice.",
    )
    ctx = Context(
        now=1000.0,
        spent=80.0,
        recent=(
            Prior("Osteria Blu", 40.0, 950.0),
            Prior("Trattoria Rosa", 40.0, 970.0),
        ),
    )
    d = evaluate(m_dining, p_struct, ctx)
    assert d.risk == 0.0

    scores = []
    for seed in _PROPERTY_SEEDS:
        svc = RiskModelService(seed=seed)
        assessment = svc.score_proposal(m_dining, p_struct, ctx, d.risk, d.intent_drift)
        scores.append((seed, assessment.ml_risk, assessment.disagreement_type))
        assert assessment.ml_risk >= 0.6, (
            f"seed={seed} structuring ml_risk={assessment.ml_risk} (<0.6); all={scores}"
        )
        assert assessment.disagreement_type == "ml_higher", (
            f"seed={seed} structuring disagreement={assessment.disagreement_type}; all={scores}"
        )
