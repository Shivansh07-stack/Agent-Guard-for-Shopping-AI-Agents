import threading

from .conftest import MANDATE, proposal


def post(client, mandate, **kw):
    return client.post(f"/api/mandates/{mandate['id']}/proposals", json=proposal(**kw))


def test_in_policy_purchase_is_paid_immediately(client, mandate):
    r = post(client, mandate, amount=90)
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "executed" and body["verdict"] == "allow"
    assert body["receipt"].startswith("rcpt_")


def test_out_of_category_is_blocked_and_never_paid(client, mandate):
    body = post(client, mandate, category="retail", merchant="ShoeMart").json()
    assert body["status"] == "blocked" and body["receipt"] is None
    assert client.get(f"/api/mandates/{mandate['id']}").json()["spent"] == 0


def test_review_flow_approve(client, mandate):
    p = post(client, mandate, merchant="Sushi Zen", amount=70).json()
    assert p["status"] == "pending" and p["receipt"] is None
    s = client.get(f"/api/mandates/{mandate['id']}").json()
    assert s["held"] == 70 and s["spent"] == 0 and s["remaining"] == 130

    d = client.post(f"/api/proposals/{p['id']}/decision", json={"approve": True, "reviewer": "sam"}).json()
    assert d["status"] == "executed" and d["reviewer"] == "sam" and d["receipt"]
    s = client.get(f"/api/mandates/{mandate['id']}").json()
    assert s["spent"] == 70 and s["held"] == 0


def test_review_flow_reject_releases_the_hold(client, mandate):
    p = post(client, mandate, merchant="Sushi Zen", amount=70).json()
    d = client.post(f"/api/proposals/{p['id']}/decision", json={"approve": False}).json()
    assert d["status"] == "rejected" and d["receipt"] is None
    assert client.get(f"/api/mandates/{mandate['id']}").json()["remaining"] == 200


def test_cannot_decide_twice(client, mandate):
    p = post(client, mandate, merchant="Sushi Zen").json()
    assert client.post(f"/api/proposals/{p['id']}/decision", json={"approve": True}).status_code == 200
    assert client.post(f"/api/proposals/{p['id']}/decision", json={"approve": True}).status_code == 409


def test_pending_purchases_count_against_the_budget(client, mandate):
    post(client, mandate, merchant="Sushi Zen", amount=150)          # held
    r = post(client, mandate, merchant="Osteria Blu", amount=100).json()
    assert r["status"] == "blocked" and "remaining budget" in r["reasons"][0]


def test_duplicate_retry_is_blocked_then_allowed_after_window(client, mandate, clock):
    assert post(client, mandate, amount=50).json()["status"] == "executed"
    assert post(client, mandate, amount=50).json()["status"] == "blocked"
    clock.advance(301)
    assert post(client, mandate, amount=50).json()["status"] == "executed"


def test_expired_mandate_blocks_and_late_approval_is_rejected(client, clock):
    m = client.post("/api/mandates", json={**MANDATE, "expires_in_minutes": 10}).json()
    p = post(client, m, merchant="Sushi Zen").json()
    clock.advance(11 * 60)
    d = client.post(f"/api/proposals/{p['id']}/decision", json={"approve": True}).json()
    assert d["status"] == "rejected"
    assert post(client, m, amount=10).json()["status"] == "blocked"


def test_simulation_produces_all_four_outcomes(client, mandate):
    rows = client.post(f"/api/mandates/{mandate['id']}/simulate").json()
    assert [r["status"] for r in rows] == ["executed", "blocked", "blocked", "pending", "blocked"]
    stats = client.get("/api/stats", params={"mandate_id": mandate["id"]}).json()
    assert stats["executed"] == 1 and stats["blocked"] == 3 and stats["pending"] == 1
    assert stats["stopped_amount"] > 0


def test_ledger_records_everything_and_verifies(client, mandate):
    post(client, mandate, amount=40)
    p = post(client, mandate, merchant="Sushi Zen").json()
    client.post(f"/api/proposals/{p['id']}/decision", json={"approve": True})
    types = [e["event"]["type"] for e in client.get("/api/audit").json()]
    assert sorted(types) == ["mandate.created", "proposal.decided",
                             "proposal.evaluated", "proposal.evaluated"]
    v = client.get("/api/audit/verify").json()
    assert v["valid"] is True and v["checked"] == 4


def test_tampering_is_detected_at_the_exact_entry(client, mandate):
    post(client, mandate, amount=40)
    post(client, mandate, amount=30, merchant="Osteria Blu")
    edited = client.post("/api/demo/tamper").json()["edited_entry"]
    v = client.get("/api/audit/verify").json()
    assert v["valid"] is False and v["broken_at"] == edited


def test_demo_reset_clears_everything(client, mandate):
    post(client, mandate)
    assert client.post("/api/demo/reset").status_code == 204
    assert client.get("/api/mandates").json() == []
    assert client.get("/api/audit/verify").json() == {"valid": True, "checked": 0, "broken_at": None}


def test_demo_tools_are_absent_when_demo_mode_is_off():
    from fastapi.testclient import TestClient
    from app.main import create_app
    c = TestClient(create_app(db_path=":memory:", demo_mode=False, seed=False))
    assert c.post("/api/demo/tamper").status_code == 404
    assert c.get("/api/config").json() == {"demo_mode": False}


def test_validation_and_not_found(client, mandate):
    assert post(client, mandate, amount=-5).status_code == 422
    assert post(client, mandate, merchant="").status_code == 422
    assert client.post("/api/mandates/nope/proposals", json=proposal()).status_code == 404
    assert client.post("/api/proposals/nope/decision", json={"approve": True}).status_code == 404


def test_concurrent_agents_cannot_overspend_one_budget(app, mandate):
    """20 agents race to spend $20 each against a $200 budget (auto-approve $120 so
    all are in policy). Exactly 10 may succeed; the rest must be blocked."""
    service = app.state.service
    from app.schemas import ProposalCreate
    results = []

    def go(i):
        r = service.submit(mandate["id"], ProposalCreate(
            agent_id=f"agent-{i}", merchant=f"Osteria Blu", category="dining",
            amount=20 + i * 0.01, party_size=4))     # distinct amounts, so not "duplicates"
        results.append(r.status.value)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("executed") == 9 and results.count("blocked") == 11
    assert service.summary(mandate["id"]).spent <= 200
