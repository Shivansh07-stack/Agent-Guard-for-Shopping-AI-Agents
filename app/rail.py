"""
Payment rail interface.

This is where a real integration (a card network's agent-commerce API, a
tokenized credential vault, etc.) would plug in. MockPaymentRail is a stand-in:
it moves no money and touches no real payment data.
"""
from __future__ import annotations

import hashlib
from typing import Protocol


class PaymentError(Exception):
    pass


class PaymentRail(Protocol):
    def charge(self, *, idempotency_key: str, merchant: str, amount: float) -> str:
        """Charge and return a receipt id. Same key must give the same receipt."""
        ...


class MockPaymentRail:
    def charge(self, *, idempotency_key: str, merchant: str, amount: float) -> str:
        return "rcpt_" + hashlib.sha1(idempotency_key.encode()).hexdigest()[:10]
