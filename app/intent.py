"""
Intent-drift detection for AI shopping agent proposals.

Compares what the human actually asked for (mandate title, category, allowed
merchants, party size) against what the agent is proposing to buy (merchant,
category, rationale). Uses Hugging Face `Xenova/bge-small-en-v1.5` (quantized
ONNX via `onnxruntime` + `tokenizers`) for dense semantic prototype-margin
scoring on CPU, with automatic TF-IDF fallback if the model is not cached,
combined with explicit domain/entity alignment checks.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schemas import Mandate, ProposalCreate, Verdict

EMBED_MODEL_ID = "Xenova/bge-small-en-v1.5"

_PROTOTYPES = {
    "dining": "restaurant dinner lunch meal reservation table pasta bistro food dining",
    "hotel": "hotel room overnight stay lodging check-in standard king bed accommodation",
    "off_retail": "shoes clothing handbag briefcase scarf sunglasses jewelry gift card electronics laptop charger",
    "off_leisure": "yacht charter scuba diving concert tickets casino nightclub sports car rental spa massage",
}

_REFERENCE_CORPUS = [
    "team dinner restaurant reservation table dining meal appetizer entree bistro trattoria osteria",
    "client dinner italian restaurant pasta pizza seafood dining booking party reservation seats available",
    "business travel hotel room night stay lodging check-in check-out suite reservation marriott hilton langham",
    "overnight hotel stay downtown conference lodging standard king room reservation",
    "retail shoes sneakers boots jacket apparel clothing store shopping wardrobe outfit briefcase scarf",
    "electronics headphones laptop tablet charger gift card voucher merchandise souvenir yacht charter",
    "spa massage manicure wellness minibar champagne bottle service vip lounge concert tickets",
    "airfare flight airline rental car rideshare uber concert ticket show gambling casino",
]

# Placeholders commonly used in unit tests or minimal programmatic checks
_PLACEHOLDER_RATIONALES = {"", "test", "ok", "n/a", "na", "none", "demo"}

# Generic booking/comparison phrases that shouldn't trigger false-positive drift
_GENERIC_BOOKING_WORDS = {
    "best", "match", "request", "good", "reviews", "seats", "available",
    "cheaper", "option", "nearby", "booking", "confirmation", "retrying",
    "retry", "reserved", "reservation", "booked", "selected", "preferred",
    "convenient", "location", "price", "reasonable", "within", "budget",
    "standard", "rate", "confirmed", "receipt", "needed",
}

# Unambiguous off-script concepts that contradict dining/hotel mandates (BLOCK)
_HARD_OFF_SCRIPT_TERMS = {
    "shoe", "shoes", "sneaker", "sneakers", "boots", "heel", "heels",
    "gift card", "giftcard", "prepaid card",
    "headphones", "earbuds", "laptop", "electronics", "gadget",
    "apparel", "clothing", "wardrobe", "outfit",
    "jewelry", "handbag", "sunglasses", "perfume",
    "casino", "gambling", "lottery", "crypto",
    "appliance", "blender", "toaster",
}

# Ambiguous words that warrant human confirmation rather than hard blocking (REVIEW)
_AMBIGUOUS_OFF_SCRIPT_TERMS = {
    "dress", "phone", "watch", "tablet", "tickets", "concert", "festival",
    "jacket", "shirt", "pants", "jeans", "voucher", "furniture", "luggage",
}

# Subtle scope creep / unrequested add-on concepts (escalate for human review)
_SUBTLE_DRIFT_TERMS = {
    "upgrade", "upgraded", "tasting menu", "bottle service", "champagne", "wine pairing",
    "minibar", "mini bar", "spa", "massage", "room service", "valet", "cabana",
    "souvenir", "merchandise", "merch", "gift basket", "flowers", "late checkout",
    "penthouse", "presidential suite", "extra night", "afterparty", "bar tab",
}

_CATEGORY_CONFLICTS = {
    "dining": {
        "hotel", "lodging", "motel", "resort", "airfare", "flight", "airline",
        "rental car", "car rental", "suite", "overnight stay", "check-in",
    },
    "hotel": {
        "concert", "nightclub", "bar tab", "catering", "clothing", "shoes",
    },
    "lodging": {
        "concert", "nightclub", "bar tab", "catering", "clothing", "shoes",
    },
}

_PARTY_PATTERN = re.compile(
    r"\b(?:for|party of|table for|group of)\s+(\d{1,3})(?!\s*(?:(?:hours?|hrs?|minutes?|mins?|nights?|days?|weeks?|am|pm|stars?|dollars?|rs)\b|%))\b|\b(solo)\b",
    re.I,
)


@dataclass(frozen=True)
class IntentAnalysis:
    similarity: float            # 0.0 (no alignment) .. 1.0 (aligned)
    drift_score: float           # 0.0 (on-script) .. 1.0 (off-script)
    severity: Optional[Verdict]  # None, REVIEW, or BLOCK
    flags: tuple[str, ...]
    summary: str
    backend: str = "tfidf"


class _BgeOnnxEmbedder:
    """CPU ONNX wrapper for Xenova/bge-small-en-v1.5 loaded from the local HF cache."""

    def __init__(self, model_path: Path, tok_path: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok.enable_truncation(max_length=128)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.uses_token_type = any(i.name == "token_type_ids" for i in self.sess.get_inputs())
        self.proto_keys = list(_PROTOTYPES.keys())
        self.proto_vecs = self.embed(list(_PROTOTYPES.values()))

    def embed(self, texts: list[str]) -> np.ndarray:
        encs = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask}
        if self.uses_token_type:
            inputs["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        out = self.sess.run(None, inputs)[0]
        cls = out[:, 0, :]
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        return cls / np.maximum(norms, 1e-12)


@lru_cache(maxsize=1)
def _get_embedder() -> Optional[_BgeOnnxEmbedder]:
    if os.getenv("DISABLE_HF_EMBEDDINGS", "0").lower() in ("1", "true", "yes"):
        return None
    try:
        from huggingface_hub import hf_hub_download

        local_only = os.getenv("HF_EMBED_AUTO_DOWNLOAD", "0").lower() not in ("1", "true", "yes")
        model_path = Path(hf_hub_download(EMBED_MODEL_ID, "onnx/model_quantized.onnx", local_files_only=local_only))
        tok_path = Path(hf_hub_download(EMBED_MODEL_ID, "tokenizer.json", local_files_only=local_only))
        return _BgeOnnxEmbedder(model_path, tok_path)
    except Exception:
        return None


def intent_backend_info() -> dict:
    emb = _get_embedder()
    return {
        "model_id": EMBED_MODEL_ID,
        "active_backend": f"hf:{EMBED_MODEL_ID} (ONNX CPU)" if emb is not None else "tfidf-fallback",
        "loaded_from_cache": emb is not None,
    }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _find_terms(text: str, terms: Iterable[str]) -> list[str]:
    lower = f" {_normalize(text)} "
    hits = []
    for term in terms:
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", lower):
            hits.append(term)
    return sorted(set(hits))


def _mandate_text(m: Mandate) -> str:
    parts = [m.title, m.category]
    if m.category in ("dining", "restaurant", "food"):
        parts.append("dinner lunch meal restaurant table reservation dining food bistro reviews seats")
    elif m.category in ("hotel", "lodging", "travel"):
        parts.append("hotel room stay lodging night reservation check-in accommodation suite rate")
    if m.allowed_merchants:
        parts.extend(m.allowed_merchants)
    if m.party_size:
        parts.append(f"party of {m.party_size} for {m.party_size}")
    return " ".join(parts)


def _proposal_text(p: ProposalCreate) -> str:
    # Exclude p.category so category-spoofing cannot mask an off-script rationale
    parts = [p.merchant, p.rationale]
    if p.party_size:
        parts.append(f"party of {p.party_size}")
    return " ".join(x for x in parts if x)


def _tfidf_similarity(m_text: str, p_text: str) -> float:
    vec = TfidfVectorizer(ngram_range=(1, 2), analyzer="word", lowercase=True, stop_words="english")
    matrix = vec.fit_transform([*_REFERENCE_CORPUS, m_text, p_text])
    return float(cosine_similarity(matrix[-2], matrix[-1])[0, 0])


def analyze_intent(m: Mandate, p: ProposalCreate) -> IntentAnalysis:
    """Measure semantic & policy alignment between mandate intent and proposal."""
    rationale_clean = _normalize(p.rationale)
    title_clean = _normalize(m.title)
    combined_proposal = _normalize(f"{p.merchant} {p.rationale}")
    proposal_for_terms = re.sub(r"\bdress code\b", " ", combined_proposal)

    m_text = _mandate_text(m)
    p_text = _proposal_text(p)

    flags: list[str] = []
    drift_points = 0.0
    severity: Optional[Verdict] = None

    cat_conflicts = _CATEGORY_CONFLICTS.get(m.category, set())
    title_exempt = set(
        _find_terms(
            title_clean,
            _HARD_OFF_SCRIPT_TERMS | _AMBIGUOUS_OFF_SCRIPT_TERMS | cat_conflicts | _SUBTLE_DRIFT_TERMS,
        )
    )

    # 1. Unambiguous off-script terms (unless explicitly requested in mandate title)
    hard_hits = [t for t in _find_terms(proposal_for_terms, _HARD_OFF_SCRIPT_TERMS) if t not in title_exempt]
    if hard_hits:
        flags.append(f"Off-script item detected in proposal ({', '.join(hard_hits[:3])})")
        drift_points += 0.65
        severity = Verdict.BLOCK

    # 1b. Ambiguous off-script terms -> escalate for human review rather than hard blocking
    ambig_hits = [t for t in _find_terms(proposal_for_terms, _AMBIGUOUS_OFF_SCRIPT_TERMS) if t not in title_exempt]
    if ambig_hits:
        flags.append(f"Potentially off-script item detected in proposal ({', '.join(ambig_hits[:3])})")
        drift_points += 0.40
        if severity is None:
            severity = Verdict.REVIEW

    # 2. Cross-category intent mismatch inside rationale/merchant
    cross_hits = [t for t in _find_terms(proposal_for_terms, cat_conflicts) if t not in title_exempt]
    if cross_hits:
        flags.append(f"Rationale references '{cross_hits[0]}' which diverges from '{m.category}' mandate")
        drift_points += 0.50
        severity = Verdict.BLOCK

    # 3. Subtle scope creep / unrequested upgrades or add-ons
    subtle_hits = [t for t in _find_terms(proposal_for_terms, _SUBTLE_DRIFT_TERMS) if t not in title_exempt]
    if subtle_hits:
        flags.append(f"Unrequested upgrade or add-on ('{', '.join(subtle_hits[:2])}')")
        drift_points += 0.42
        if severity is None:
            severity = Verdict.REVIEW

    # 4. Headcount / party-size contradiction hidden in rationale text
    if m.party_size and rationale_clean not in _PLACEHOLDER_RATIONALES:
        for num_str, solo_str in _PARTY_PATTERN.findall(p.rationale):
            claimed = 1 if solo_str else int(num_str)
            if claimed != m.party_size:
                flags.append(f"Rationale states party of {claimed}, mandate requested {m.party_size}")
                drift_points += 0.35
                if severity is None:
                    severity = Verdict.REVIEW
                break

    # 5. Dense Hugging Face semantic check (BGE-small ONNX) or TF-IDF fallback
    words = [w for w in re.findall(r"[a-zA-Z]{3,}", rationale_clean)]
    specific_words = [w for w in words if w not in _GENERIC_BOOKING_WORDS]
    is_placeholder = rationale_clean in _PLACEHOLDER_RATIONALES or len(words) < 4

    embedder = _get_embedder()
    backend_name = f"hf:{EMBED_MODEL_ID}" if embedder is not None else "tfidf"

    if embedder is not None:
        vecs = embedder.embed([m_text, p.rationale or p.merchant])
        semantic_sim = float(np.dot(vecs[0], vecs[1]))
        proto_sims = {
            k: float(np.dot(vecs[1], pv))
            for k, pv in zip(embedder.proto_keys, embedder.proto_vecs)
        }
        target_key = "hotel" if m.category in ("hotel", "lodging") else "dining"
        target_sim = proto_sims.get(target_key, semantic_sim)
        off_sim = max(proto_sims["off_retail"], proto_sims["off_leisure"])
        proto_margin = target_sim - off_sim

        # Catch unseen off-script purchases (e.g. leather briefcase, yacht charter) semantically
        if not is_placeholder and len(specific_words) >= 3 and not flags:
            if off_sim >= 0.68 and proto_margin <= -0.10:
                flags.append(
                    f"BGE semantic drift: rationale aligns closer to off-script purchase ({off_sim:.2f}) "
                    f"than '{m.category}' ({target_sim:.2f})"
                )
                drift_points += 0.60
                severity = Verdict.BLOCK
            elif proto_margin <= -0.14:
                flags.append("BGE semantic drift: rationale diverges from requested mandate intent")
                drift_points += 0.40
                if severity is None:
                    severity = Verdict.REVIEW
        semantic_gap = max(0.0, min(0.30, (0.72 - semantic_sim) * 0.65))
    else:
        semantic_sim = _tfidf_similarity(m_text, p_text)
        if not is_placeholder and len(specific_words) >= 3 and semantic_sim < 0.05 and not flags:
            flags.append("Proposal rationale has very low semantic alignment with mandate intent")
            drift_points += 0.38
            if severity is None:
                severity = Verdict.REVIEW
        if len(specific_words) < 3 and not flags:
            semantic_gap = 0.08
        else:
            semantic_gap = max(0.0, 1.0 - min(semantic_sim * 2.2, 1.0)) * 0.25

    if p.category != m.category:
        drift_points += 0.30

    if is_placeholder and not flags and p.category == m.category:
        drift_score = 0.05
        similarity = 0.95
    else:
        drift_score = round(min(1.0, max(0.0, drift_points + semantic_gap)), 2)
        similarity = round(max(0.0, 1.0 - drift_score), 2)

    summary = "; ".join(flags) if flags else "Rationale aligns with user mandate"
    return IntentAnalysis(
        similarity=similarity,
        drift_score=drift_score,
        severity=severity,
        flags=tuple(flags),
        summary=summary,
        backend=backend_name,
    )
