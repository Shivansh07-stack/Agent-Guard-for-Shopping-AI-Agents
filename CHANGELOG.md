# Changelog

## Guardrails, ML Calibration, Agent Safety, & Packaging Fixes

- **Intent drift term severity & `"dress code"` handling ([`app/intent.py`](app/intent.py)):**
  Split `_HARD_OFF_SCRIPT_TERMS` (`BLOCK`) from ambiguous terms (`_AMBIGUOUS_OFF_SCRIPT_TERMS` → `REVIEW`: `dress`, `phone`, `watch`, `tablet`, `tickets`, `concert`, `festival`, `jacket`, `shirt`, `pants`, `jeans`, `voucher`, `furniture`, `luggage`) and ignored the exact phrase `"dress code"` so legitimate rationales are not blocked outright.
- **Party-size duration lookahead ([`app/intent.py`](app/intent.py)):**
  Added a negative lookahead to `_PARTY_PATTERN` for time, currency, rating, and percentage units (`hours`, `hrs`, `minutes`, `mins`, `nights`, `days`, `weeks`, `am`, `pm`, `stars`, `dollars`, `rs`, `%`) so `"for 2 hours"` or `"for 2 nights"` no longer trigger false party-size mismatches.
- **Word-boundary title exemption ([`app/intent.py`](app/intent.py)):**
  Replaced substring checks (`t not in title_clean`) with word-boundary matching via `_find_terms` so titles like `"Spanish tapas dinner"` do not silently exempt `"spa"`.
- **Unlisted merchant ML calibration & `data_source` disclosure ([`app/risk_model.py`](app/risk_model.py), [`app/static/app.js`](app/static/app.js)):**
  Added a `benign_unlisted_merchant` archetype (10% of synthetic sessions, low positive label rate) so an otherwise-clean unlisted merchant (e.g., `Sushi Zen $70`) scores `ml_risk < 0.5` instead of inheriting a spurious high-risk penalty. Added a `data_source` disclosure field to `RiskModelService.metadata()` and rendered it in the dashboard's model panel.
- **Partial-failure & validation safety in agent tool loop ([`app/agent.py`](app/agent.py)):**
  Extracted `_make_client(cfg)`, wrapped `json.loads` and `ProposalCreate` validation inside `try/except` blocks returning tool `{"error": ...}` feedback to the model, and returned `"llm_tool_agent (interrupted)"` with partial trace/proposals when an error occurs after at least one `pay` call was submitted (preventing duplicate scripted fallback charges).
- **Optional dependency isolation & split requirements ([`tests/test_ml_and_agent.py`](tests/test_ml_and_agent.py), `requirements*.txt`):**
  Split optional ML (`requirements-ml.txt`) and LLM (`requirements-llm.txt`) packages out of `requirements.txt`. Updated `test_bge_semantic_embeddings_catch_unseen_off_script_concepts` to skip cleanly when `onnxruntime` or cached weights are absent, and updated `test_hf_qwen_tool_calling_loop_routes_pay_through_guard` to use `_make_client` instead of importing `openai`.
- **Cleanups ([`app/main.py`](app/main.py), [`app/engine.py`](app/engine.py), [`app/agent.py`](app/agent.py), [`README.md`](README.md), `.gitignore`):**
  Warmed up `get_risk_model()` and `intent_backend_info()` inside `create_app`; avoided duplicate `analyze_intent()` calls per `evaluate()` via `Context.intent`; updated default Anthropic model label to `claude-haiku-5-5`; removed stray root note file and `data/` artifacts while adding `.gitignore`; updated `README.md` quickstart and added a `Limitations` section.
