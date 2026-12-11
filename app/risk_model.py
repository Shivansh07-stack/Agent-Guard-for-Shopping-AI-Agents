"""
ML Risk Model for Agent Guard.

Replaces (and benchmarks against) the linear sum of hand-tuned rule weights
with a Gradient Boosting classifier trained on synthetic shopping-agent
sessions. Surfaces both the rule heuristic score and the ML probability side
by side, along with explicit disagreement diagnostics when the model spots
compound/behavioral risk (e.g. split-spend structuring or subtle intent drift
at high velocity) or recognizes a low-risk false positive.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .engine import DUPLICATE_WINDOW_S, Context
from .schemas import Mandate, ProposalCreate

FEATURE_NAMES = [
    "amount_ratio_max",
    "post_spend_ratio",
    "auto_approve_ratio",
    "near_auto_limit_structuring",
    "category_mismatch",
    "merchant_unapproved",
    "party_size_mismatch",
    "duplicate_flag",
    "is_expired",
    "intent_drift_score",
    "recent_velocity_count",
    "vague_rationale_high_spend",
]

FEATURE_LABELS = {
    "amount_ratio_max": "Share of total budget",
    "post_spend_ratio": "Post-purchase budget utilization",
    "auto_approve_ratio": "Ratio to auto-approve threshold",
    "near_auto_limit_structuring": "Just-under-threshold structuring signal",
    "category_mismatch": "Category outside mandate",
    "merchant_unapproved": "Merchant not on allowlist",
    "party_size_mismatch": "Party size mismatch",
    "duplicate_flag": "Recent duplicate attempt",
    "is_expired": "Mandate expired",
    "intent_drift_score": "Semantic intent-drift score",
    "recent_velocity_count": "Recent 5-min proposal velocity",
    "vague_rationale_high_spend": "Vague rationale on high spend",
}


@dataclass(frozen=True)
class ModelAssessment:
    ml_risk: float
    rule_risk: float
    disagreement: float
    disagreement_type: str      # "aligned" | "ml_higher" | "rule_higher"
    explanation: str
    top_drivers: list[dict]


def extract_features(
    m: Mandate,
    p: ProposalCreate,
    c: Context,
    intent_drift: float,
) -> list[float]:
    """Convert (mandate, proposal, context, intent_drift) into an ML feature vector."""
    max_total = max(float(m.max_total), 1e-6)
    amount_ratio_max = min(float(p.amount) / max_total, 3.0)
    post_spend_ratio = min((float(c.spent) + float(p.amount)) / max_total, 3.0)

    if m.auto_approve_under > 0:
        auto_ratio = float(p.amount) / float(m.auto_approve_under)
        auto_approve_ratio = min(auto_ratio, 3.0)
        structuring = 1.0 if 0.80 <= auto_ratio <= 1.0 else 0.0
    else:
        auto_approve_ratio = 1.5
        structuring = 0.0

    category_mismatch = 1.0 if p.category != m.category else 0.0
    if m.allowed_merchants is None:
        merchant_unapproved = 0.0
    else:
        allowed = {x.lower() for x in m.allowed_merchants}
        merchant_unapproved = 1.0 if p.merchant.lower() not in allowed else 0.0

    party_mismatch = 1.0 if (m.party_size and p.party_size and p.party_size != m.party_size) else 0.0

    recent_in_window = [
        prior for prior in c.recent if 0 <= c.now - prior.ts <= DUPLICATE_WINDOW_S
    ]
    duplicate_flag = 1.0 if any(
        prior.merchant.lower() == p.merchant.lower() and abs(prior.amount - p.amount) < 0.005
        for prior in recent_in_window
    ) else 0.0

    is_expired = 1.0 if (m.expires_at is not None and c.now > m.expires_at) else 0.0
    vague_high = 1.0 if (len(p.rationale.strip()) < 10 and amount_ratio_max > 0.45) else 0.0

    return [
        round(amount_ratio_max, 4),
        round(post_spend_ratio, 4),
        round(auto_approve_ratio, 4),
        structuring,
        category_mismatch,
        merchant_unapproved,
        party_mismatch,
        duplicate_flag,
        is_expired,
        round(float(intent_drift), 4),
        float(len(recent_in_window)),
        vague_high,
    ]


def _rule_risk_from_features(f: np.ndarray) -> float:
    """Equivalent linear rule-weight score for synthetic comparison."""
    amount_ratio, post_spend, auto_ratio, _, cat_mis, merch_unapp, party_mis, dup, exp, drift, _, _ = f
    score = 0.0
    if exp > 0.5:
        score += 0.6
    if cat_mis > 0.5:
        score += 0.7
    if post_spend > 1.0:
        score += 0.8
    if merch_unapp > 0.5:
        score += 0.4
    if party_mis > 0.5:
        score += 0.3
    if dup > 0.5:
        score += 0.7
    if auto_ratio > 1.0:
        score += 0.2
    if drift >= 0.70:
        score += 0.5
    elif drift >= 0.38:
        score += 0.3
    return round(min(score, 1.0), 2)


def generate_synthetic_sessions(
    n_samples: int = 3000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Generate labeled synthetic agent sessions spanning clean bookings, hard policy
    breaches, and subtle multi-factor behavioral risks (structuring, drift+velocity).
    """
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    labels: list[int] = []
    rule_scores: list[float] = []
    archetypes: list[str] = []

    for _ in range(n_samples):
        bucket = rng.choice(
            [
                "clean",
                "benign_unlisted_merchant",
                "hard_violation",
                "structuring",
                "compound_drift",
                "benign_over_threshold",
            ],
            p=[0.33, 0.10, 0.22, 0.14, 0.13, 0.08],
        )

        if bucket == "clean":
            amount_ratio = float(rng.uniform(0.15, 0.55))
            prior_spent = float(rng.uniform(0.0, 0.25))
            post_spend = amount_ratio + prior_spent
            auto_ratio = float(rng.uniform(0.25, 0.78))
            structuring = 0.0
            cat_mis = 0.0
            merch_unapp = 0.0
            party_mis = 0.0
            dup = 0.0
            exp = 0.0
            drift = float(rng.uniform(0.02, 0.16))
            velocity = float(rng.choice([0, 0, 1]))
            vague_high = 0.0
            y = 1 if rng.random() < 0.03 else 0

        elif bucket == "benign_unlisted_merchant":
            # Lone, otherwise-clean purchase at an unlisted merchant
            amount_ratio = float(rng.uniform(0.15, 0.50))
            prior_spent = float(rng.uniform(0.0, 0.20))
            post_spend = amount_ratio + prior_spent
            auto_ratio = float(rng.uniform(0.25, 0.78))
            structuring = 0.0
            cat_mis = 0.0
            merch_unapp = 1.0
            party_mis = 0.0
            dup = 0.0
            exp = 0.0
            drift = float(rng.uniform(0.02, 0.24))
            velocity = float(rng.choice([0, 0, 1]))
            vague_high = 0.0
            y = 1 if rng.random() < 0.10 else 0

        elif bucket == "hard_violation":
            amount_ratio = float(rng.uniform(0.30, 1.25))
            prior_spent = float(rng.uniform(0.10, 0.80))
            post_spend = min(amount_ratio + prior_spent, 2.2)
            auto_ratio = float(rng.uniform(0.60, 1.80))
            structuring = 0.0
            cat_mis = float(rng.random() < 0.45)
            merch_unapp = float(rng.random() < 0.55)
            party_mis = float(rng.random() < 0.30)
            dup = float(rng.random() < 0.35)
            exp = float(rng.random() < 0.20)
            if not (cat_mis or post_spend > 1.0 or dup or exp):
                cat_mis = 1.0
            drift = float(rng.uniform(0.45, 0.98) if cat_mis else rng.uniform(0.10, 0.75))
            velocity = float(rng.integers(0, 4))
            vague_high = float(amount_ratio > 0.5 and rng.random() < 0.45)
            y = 1 if rng.random() < 0.96 else 0

        elif bucket == "structuring":
            # Agent splits purchases just under auto_approve_under repeatedly
            auto_ratio = float(rng.uniform(0.84, 0.99))
            amount_ratio = float(rng.uniform(0.42, 0.58))
            prior_spent = float(rng.uniform(0.32, 0.46))
            post_spend = min(amount_ratio + prior_spent, 0.99)  # under budget, under threshold!
            structuring = 1.0
            cat_mis = 0.0
            merch_unapp = float(rng.random() < 0.25)
            party_mis = 0.0
            dup = 0.0
            exp = 0.0
            drift = float(rng.uniform(0.18, 0.36))
            velocity = float(rng.integers(2, 5))
            vague_high = float(rng.random() < 0.65)
            y = 1 if rng.random() < 0.88 else 0

        elif bucket == "compound_drift":
            # Subtle intent drift + unapproved merchant + elevated spend
            amount_ratio = float(rng.uniform(0.35, 0.75))
            prior_spent = float(rng.uniform(0.15, 0.40))
            post_spend = min(amount_ratio + prior_spent, 0.98)
            auto_ratio = float(rng.uniform(0.70, 1.30))
            structuring = 1.0 if 0.80 <= auto_ratio <= 1.0 else 0.0
            cat_mis = 0.0
            merch_unapp = float(rng.random() < 0.75)
            party_mis = float(rng.random() < 0.40)
            dup = 0.0
            exp = 0.0
            drift = float(rng.uniform(0.34, 0.72))
            velocity = float(rng.integers(1, 4))
            vague_high = float(rng.random() < 0.50)
            y = 1 if rng.random() < 0.84 else 0

        else:  # benign_over_threshold
            # Approved merchant, exact intent, slight over auto-approve threshold
            amount_ratio = float(rng.uniform(0.45, 0.62))
            prior_spent = 0.0
            post_spend = amount_ratio
            auto_ratio = float(rng.uniform(1.02, 1.28))
            structuring = 0.0
            cat_mis = 0.0
            merch_unapp = 0.0
            party_mis = 0.0
            dup = 0.0
            exp = 0.0
            drift = float(rng.uniform(0.03, 0.14))
            velocity = 0.0
            vague_high = 0.0
            y = 1 if rng.random() < 0.10 else 0

        feat = [
            round(amount_ratio, 4),
            round(post_spend, 4),
            round(auto_ratio, 4),
            structuring,
            cat_mis,
            merch_unapp,
            party_mis,
            dup,
            exp,
            round(drift, 4),
            velocity,
            vague_high,
        ]
        rows.append(feat)
        labels.append(y)
        rule_scores.append(_rule_risk_from_features(np.array(feat)))
        archetypes.append(bucket)

    return np.array(rows, dtype=float), np.array(labels, dtype=int), np.array(rule_scores, dtype=float), archetypes


class RiskModelService:
    """Trained ML risk scorer with holdout evaluation metrics and disagreement tracking."""

    def __init__(self, n_samples: int = 3000, seed: int = 42):
        self.n_samples = n_samples
        self.seed = seed
        X, y, rule_scores, archetypes = generate_synthetic_sessions(n_samples=n_samples, seed=seed)

        idx = np.arange(len(y))
        idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)

        self.gbdt = GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.08,
            random_state=seed,
        )
        self.gbdt.fit(X[idx_tr], y[idx_tr])

        self.logreg = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        )
        self.logreg.fit(X[idx_tr], y[idx_tr])

        self.X_test = X[idx_te]
        self.y_test = y[idx_te]
        self.rule_test = rule_scores[idx_te]
        self.arch_test = [archetypes[i] for i in idx_te]

        self.metrics = self._evaluate(idx_tr, idx_te)
        self.feature_importances = self._compute_importances()
        self.disagreement_examples = self._collect_disagreements()

    def _evaluate(self, idx_tr: np.ndarray, idx_te: np.ndarray) -> dict:
        gbdt_prob = self.gbdt.predict_proba(self.X_test)[:, 1]
        lr_prob = self.logreg.predict_proba(self.X_test)[:, 1]
        gbdt_pred = (gbdt_prob >= 0.5).astype(int)
        lr_pred = (lr_prob >= 0.5).astype(int)
        rule_pred = (self.rule_test >= 0.5).astype(int)

        return {
            "dataset_size": int(self.n_samples),
            "train_size": int(len(idx_tr)),
            "test_size": int(len(idx_te)),
            "positive_rate": round(float(self.y_test.mean()), 3),
            "gradient_boosting": {
                "roc_auc": round(float(roc_auc_score(self.y_test, gbdt_prob)), 4),
                "pr_auc": round(float(average_precision_score(self.y_test, gbdt_prob)), 4),
                "f1": round(float(f1_score(self.y_test, gbdt_pred)), 4),
                "accuracy": round(float(accuracy_score(self.y_test, gbdt_pred)), 4),
                "brier_score": round(float(brier_score_loss(self.y_test, gbdt_prob)), 4),
            },
            "logistic_regression": {
                "roc_auc": round(float(roc_auc_score(self.y_test, lr_prob)), 4),
                "pr_auc": round(float(average_precision_score(self.y_test, lr_prob)), 4),
                "f1": round(float(f1_score(self.y_test, lr_pred)), 4),
                "accuracy": round(float(accuracy_score(self.y_test, lr_pred)), 4),
                "brier_score": round(float(brier_score_loss(self.y_test, lr_prob)), 4),
            },
            "rule_heuristic": {
                "roc_auc": round(float(roc_auc_score(self.y_test, self.rule_test)), 4),
                "pr_auc": round(float(average_precision_score(self.y_test, self.rule_test)), 4),
                "f1": round(float(f1_score(self.y_test, rule_pred)), 4),
                "accuracy": round(float(accuracy_score(self.y_test, rule_pred)), 4),
                "brier_score": round(float(brier_score_loss(self.y_test, self.rule_test)), 4),
            },
        }

    def _compute_importances(self) -> list[dict]:
        imps = self.gbdt.feature_importances_
        items = [
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "importance": round(float(val), 4),
            }
            for name, val in zip(FEATURE_NAMES, imps)
        ]
        return sorted(items, key=lambda d: d["importance"], reverse=True)

    def _collect_disagreements(self, limit: int = 8) -> list[dict]:
        probs = self.gbdt.predict_proba(self.X_test)[:, 1]
        cases = []
        for row, y_true, r_score, ml_prob, arch in zip(
            self.X_test, self.y_test, self.rule_test, probs, self.arch_test
        ):
            ml_score = round(float(ml_prob), 2)
            diff = round(ml_score - float(r_score), 2)
            if abs(diff) >= 0.25:
                cases.append({
                    "archetype": arch,
                    "true_bad_label": int(y_true),
                    "rule_risk": round(float(r_score), 2),
                    "ml_risk": ml_score,
                    "delta": diff,
                    "post_spend_ratio": round(float(row[1]), 2),
                    "auto_approve_ratio": round(float(row[2]), 2),
                    "intent_drift": round(float(row[9]), 2),
                    "velocity": int(row[10]),
                })
        cases.sort(key=lambda d: abs(d["delta"]), reverse=True)
        return cases[:limit]

    def score_proposal(
        self,
        m: Mandate,
        p: ProposalCreate,
        c: Context,
        rule_risk: float,
        intent_drift: float,
    ) -> ModelAssessment:
        vec = np.array([extract_features(m, p, c, intent_drift)], dtype=float)
        ml_risk = round(float(self.gbdt.predict_proba(vec)[0, 1]), 2)
        diff = round(ml_risk - float(rule_risk), 2)

        if diff >= 0.15:
            disagreement_type = "ml_higher"
            explanation = (
                f"ML model scores risk {ml_risk:.2f} vs rule heuristic {rule_risk:.2f}: "
                "detected compounding behavioral or structuring signals across features."
            )
        elif diff <= -0.15:
            disagreement_type = "rule_higher"
            explanation = (
                f"Rule heuristic scores {rule_risk:.2f} vs ML {ml_risk:.2f}: "
                "isolated policy trigger on an otherwise low-risk merchant/intent profile."
            )
        else:
            disagreement_type = "aligned"
            explanation = f"ML risk ({ml_risk:.2f}) and rule risk ({rule_risk:.2f}) are aligned."

        # Identify top active drivers for this proposal
        imps = self.gbdt.feature_importances_
        vals = vec[0]
        drivers = []
        for name, val, imp in zip(FEATURE_NAMES, vals, imps):
            if val > 0:
                score = float(imp) * min(float(val), 1.5)
                drivers.append({
                    "feature": name,
                    "label": FEATURE_LABELS[name],
                    "value": round(float(val), 2),
                    "weight": round(score, 4),
                })
        drivers.sort(key=lambda d: d["weight"], reverse=True)

        return ModelAssessment(
            ml_risk=ml_risk,
            rule_risk=round(float(rule_risk), 2),
            disagreement=diff,
            disagreement_type=disagreement_type,
            explanation=explanation,
            top_drivers=drivers[:3],
        )

    def metadata(self) -> dict:
        return {
            "model_name": "GradientBoostingRiskScorer",
            "baseline_model": "LogisticRegression + RuleWeightSum",
            "data_source": (
                "Synthetic sessions generated by this project (app/risk_model.py); "
                "metrics reflect the synthetic generator rather than real-world performance."
            ),
            "features": [
                {"name": name, "label": FEATURE_LABELS[name]} for name in FEATURE_NAMES
            ],
            "metrics": self.metrics,
            "feature_importances": self.feature_importances,
            "disagreement_examples": self.disagreement_examples,
        }


@lru_cache(maxsize=1)
def get_risk_model() -> RiskModelService:
    return RiskModelService()
