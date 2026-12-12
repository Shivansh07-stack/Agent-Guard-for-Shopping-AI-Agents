# Agent Guard — Trust Layer for AI Shopping Agents

A fast, inspectable **trust & guardrail layer** for AI shopping agents (booking dinners or hotels). Every purchase proposal an agent emits passes through deterministic spending policies, semantic intent-drift detection, a trained ML risk scorer, optional human-in-the-loop approval, and a tamper-evident SHA-256 hash-chained audit ledger.

> **Disclaimer:** All merchants, prices, receipts, and `MockPaymentRail` (`app/rail.py`) are **100% synthetic stand-ins**. No real payment rails, card numbers, or live financial accounts are touched.

---

## Key Features & Models

1. **Mandate-Based Spending Policy ([`app/engine.py`](app/engine.py))**
   - Rules are plain functions appended to `RULES`, returning `(verdict, reason, risk_weight)` (`allow`, `review`, or `block`) — worst verdict wins.
   - Enforces mandate expiration, category bounds, remaining budget (counting pending holds atomically via SQLite transactions), approved merchant lists, party size, auto-approve thresholds, and 5-minute duplicate retry protection.

2. **Semantic Intent-Drift Detection ([`app/intent.py`](app/intent.py))**
   - Uses **`Xenova/bge-small-en-v1.5`** (quantized 33M ONNX encoder via `onnxruntime` + `tokenizers` on CPU, with automatic TF-IDF fallback if uncached or disabled) alongside word-boundary domain/entity checks.
   - Compares the user's original mandate against each proposal's rationale and merchant, distinguishing unambiguous off-script goods (`BLOCK`) from ambiguous terms (`REVIEW`) while ignoring phrases like `"dress code"` and duration units (`"for 2 hours"`, `"for 2 nights"`).

3. **ML Risk Model vs. Rule Heuristic ([`app/risk_model.py`](app/risk_model.py))**
   - Trains a monotonic `HistGradientBoostingClassifier` alongside `LogisticRegression` and the linear `RuleWeightSum` baseline on 3,000 factor-first synthetic agent sessions (generated independently per factor and labeled via a noisy logistic equation with non-linear interactions).
   - Achieves about `0.96` ROC-AUC on the seed-42 holdout and `0.97` on an independent seed-999 holdout, vs. about `0.94` for `LogisticRegression` and about `0.92` for the hand-built `RuleWeightSum`. These are synthetic, self-generated benchmarks, so they show the pipeline works and not real-world performance. The model's real contribution is the interaction cases (split-spend structuring, unlisted merchant with intent drift), which the tests check directly.
   - Surfaces **Rule Risk vs. ML Risk side by side** and flags **disagreements** — such as split-spend structuring just below `auto_approve_under` at high velocity where rule weights sum to `0.00` while the ML model flags elevated risk.

4. **Tool-Calling Dinner & Hotel Shopping Agent ([`app/agent.py`](app/agent.py), [`app/simulator.py`](app/simulator.py))**
   - Exposes `inspect_mandate`, `search_merchants`, and `pay` tool calls, where `pay` **always** routes through `GuardService.submit(...)`.
   - Supports Hugging Face **`Qwen/Qwen2.5-7B-Instruct`** via the Hugging Face Inference Router (`HF_TOKEN`), local **`Qwen/Qwen2.5-3B-Instruct`** (`qwen2.5:3b` via Ollama / llama.cpp `LOCAL_LLM_BASE_URL`), OpenAI, or Anthropic, plus an offline deterministic tool-calling fallback.
   - Returns a **Before vs. After** comparison (unguarded attempted spend vs. guarded paid/held/blocked amounts).

5. **Tamper-Evident Hash-Chained Audit Ledger ([`app/audit.py`](app/audit.py))**
   - Every mandate creation, proposal evaluation, and human decision is SHA-256 chained (`prev_hash` + `ts` + canonical `event`). Editing any historical row breaks verification at the exact tampered `broken_at` entry (`GET /api/audit/verify`).

6. **Interactive FastAPI Dashboard ([`app/main.py`](app/main.py), [`app/static/index.html`](app/static/index.html))**
   - Switch between Dinner and Hotel mandates, run the 5-scenario demo or tool-calling Shopping Agent, approve/reject pending holds, inspect Rule-vs-ML disagreements, test custom edge cases, and tamper/verify the audit chain live.

---

## Project Layout

```text
app/
  __init__.py
  main.py          # FastAPI app, REST endpoints, startup warmup, demo seeding
  engine.py        # Pure policy rules (RULES list) + single-pass intent rule
  intent.py        # Xenova/bge-small-en-v1.5 ONNX + TF-IDF intent-drift analyzer
  risk_model.py    # Factorized synthetic generator + monotonic HistGBDT/LogReg model
  agent.py         # Tool-calling Dinner & Hotel shopping agent (Qwen2.5 / offline)
  simulator.py     # 5-scenario deterministic demo for dining & hotel mandates
  service.py       # Transactional business logic (budget lock + ledger + rail)
  db.py            # SQLite persistence with automatic schema migration
  audit.py         # SHA-256 hash-chained audit ledger & verify()
  rail.py          # MockPaymentRail (synthetic stand-in, no real money)
  schemas.py       # Pydantic request/response contracts
  static/
    index.html     # Front page & live 4-tab dashboard
    styles.css     # Pure white / navy / trust-blue visual system
    app.js         # Interactive dashboard client
tests/
  conftest.py
  test_engine.py
  test_api.py
  test_ml_and_agent.py
  test_regressions.py
```

---

## Quickstart

Install core and dev dependencies:

```bash
pip install -r requirements-dev.txt
```

Core dependencies in [`requirements.txt`](requirements.txt) pin `scikit-learn==1.7.2` and `numpy==2.2.6`. Model scores can shift slightly across scikit-learn versions; the pins above are the tested versions.

Optional extras for local ONNX semantic embeddings and live OpenAI-compatible LLM tool calling:

```bash
pip install -r requirements-ml.txt
pip install -r requirements-llm.txt
```

Run the test suite:

```bash
pytest -q
```

Start the API + dashboard:

```bash
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000` in your browser (`http://127.0.0.1:8000/docs` for Swagger API docs).

### Optional: Plugging In `Qwen2.5` (Hugging Face Small LLM) for the Shopping Agent

- **Via Hugging Face Inference Router (`Qwen/Qwen2.5-7B-Instruct`):**
  ```bash
  export HF_TOKEN="hf_your_token_here"
  uvicorn app.main:app --reload
  ```
- **Locally on CPU via Ollama (`qwen2.5:3b` / `Qwen/Qwen2.5-3B-Instruct`):**
  ```bash
  ollama pull qwen2.5:3b
  export LOCAL_LLM_BASE_URL="http://localhost:11434/v1"
  export LOCAL_LLM_MODEL="qwen2.5:3b"
  uvicorn app.main:app --reload
  ```
Then check **Use Qwen2.5 LLM** in the Agent Simulator tab and click **Run AI Shopping Agent**.

---

## Limitations

- **Synthetic and circular ML metrics:** All training and evaluation data in `app/risk_model.py` is generated synthetically by `generate_synthetic_sessions()`. Reported ROC-AUC and F1 metrics reflect how well the model fits that synthetic generator, not real-world card fraud performance.
- **Tamper-evident, not tamper-proof, audit ledger:** The SHA-256 hash chain detects after-the-fact edits to individual rows, but anyone with direct write access to the SQLite database could recompute every subsequent hash unless the head hash is anchored externally or entries are HMAC-signed with a key stored outside the database.
- **No API authentication:** The REST endpoints do not enforce caller authentication, bearer tokens, or user/reviewer RBAC.
- **Demo endpoints in `DEMO_MODE`:** When `DEMO_MODE=1` (the default for local demos), `/api/demo/reset` and `/api/demo/tamper` are exposed and must be disabled (`DEMO_MODE=0`) in any real deployment.
- **Red-team LLM demo behavior:** In `mixed` and `sneaky_drift` profiles, the shopping agent is explicitly prompted to probe guardrails and disguise off-script items; it is a red-team demonstration rather than a measure of natural model misbehavior.
