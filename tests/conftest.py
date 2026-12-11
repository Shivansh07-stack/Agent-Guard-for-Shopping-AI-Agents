import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class Clock:
    """Controllable time so duplicate-window and expiry tests are deterministic."""
    def __init__(self, t=1_700_000_000.0):
        self.t = t
    def __call__(self):
        self.t += 0.001   # strictly increasing, so ordering is stable
        return self.t
    def advance(self, seconds):
        self.t += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def app(clock):
    return create_app(db_path=":memory:", demo_mode=True, seed=False, clock=clock)


@pytest.fixture
def client(app):
    return TestClient(app)


MANDATE = dict(title="Dinner", user_id="alex", category="dining", max_total=200,
               allowed_merchants=["Trattoria Rosa", "Osteria Blu"], party_size=4,
               auto_approve_under=120)


@pytest.fixture
def mandate(client):
    return client.post("/api/mandates", json=MANDATE).json()


def proposal(**kw):
    base = dict(agent_id="agent-7", merchant="Trattoria Rosa", category="dining",
                amount=50, party_size=4, rationale="test")
    return {**base, **kw}
