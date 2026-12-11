# Changelog

## Structuring Interaction Calibration & Cross-Seed Disagreement Test

- **Structuring × high-velocity weight ([`app/risk_model.py`](app/risk_model.py)):**
  - Raised the `structuring * (velocity >= 2)` logit weight in `generate_synthetic_sessions()` from `6.0` to `7.5` so isolated split-spend structuring sessions (`auto_ratio` `0.80–1.00`, `velocity >= 2`, no other flags) reliably have $P(\text{bad}) \ge 0.97$ (well above `0.85`) without altering hard-violation (`6.8`) or soft-trigger weights.
  - Across seeds `[42, 1, 2, 3, 7, 11]`, the `Split deposit invoice.` (`$112`, `spent=$80`, two recent `$40` priors) structuring test now scores `ml_risk` = `[0.70, 0.67, 0.63, 0.76, 0.80, 0.70]` with `disagreement_type == "ml_higher"` on every seed.
  - Post-adjustment property ranges across seeds `[42, 1, 2, 3, 7, 11]`: Fix 2(a) single hard violations `0.5556–0.9977`; Fix 2(b) clean and lone unlisted merchant `0.0141–0.2357`; seed-42 same-seed holdout ROC-AUC `0.9696` (`RuleWeightSum` `0.9549`, `LogisticRegression` `0.9401`); independent seed-999 holdout ROC-AUC `0.9655` (`RuleWeightSum` `0.9541`, `LogisticRegression` `0.9430`).
- **Cross-seed structuring test & README ([`tests/test_regressions.py`](tests/test_regressions.py), [`README.md`](README.md), [`app/static/index.html`](app/static/index.html)):**
  - Added `test_structuring_disagreement_across_seeds` asserting `ml_risk >= 0.6` and `disagreement_type == "ml_higher"` across all six seeds.
  - Documented plainly in [`README.md`](README.md) that `RuleWeightSum` is within ~`0.01–0.02` ROC-AUC of the monotonic HistGBDT model on synthetic data and that the model's value comes from non-linear interaction cases.

## Factorized Risk Generator, Monotonic Scorer, & Property Regression Guard

- **Factor-first synthetic generator ([`app/risk_model.py`](app/risk_model.py)):**
  - Replaced archetype-first session generation in `generate_synthetic_sessions()` with independent factor-first sampling (`amount_ratio ~ U(0.03, 1.0)`, `prior_spent` `0` in ~40% else `U(0, 0.9)`, `limit_fraction ~ U(0.3, 0.8)` with `auto_ratio = amount_ratio / limit_fraction`, `category_mismatch` ~12%, `merchant_unapproved` ~22%, `party_mismatch` ~10%, `duplicate` ~6%, `expired` ~4%, `drift ~ U(0.02, 0.25)` unless category mismatch or 10% subtle-drift `U(0.35, 0.9)`, `velocity ~ Poisson(0.8)` capped at `5`), assigning labels via a separate noisy logistic risk equation (`w_hard = 6.8` vs. `b0 = -3.5`, giving `P(bad) >= 0.9` for any single hard violation and `<= 0.3` for lone soft triggers, plus `structuring * (velocity >= 2)` and `merchant_unapproved * (drift > 0.3)` interactions).
- **Monotonic `HistGradientBoostingClassifier` & permutation importances ([`app/risk_model.py`](app/risk_model.py)):**
  - Switched `RiskModelService.gbdt` to `HistGradientBoostingClassifier(monotonic_cst=+1 on violation, spend, drift, and velocity features; max_depth=3, learning_rate=0.08, max_iter=200, min_samples_leaf=5)` with `permutation_importance` on the holdout split. Under factorized data, `HistGradientBoostingClassifier` guarantees zero monotonicity violations on single-factor counterfactuals while improving non-linear accuracy.
- **Property tests & cross-seed min/max scores across seeds `[42, 1, 2, 3, 7, 11]` ([`tests/test_regressions.py`](tests/test_regressions.py)):**
  - Case `(a)` single hard violations across small (`0.08`), medium (`0.35`), and large (`0.75`) amounts — overall **min `0.5192`**, **max `0.9979`**:
    - `category_mismatch`: small `0.9060–0.9773`, medium `0.9522–0.9807`, large `0.9694–0.9854`
    - `duplicate`: small `0.8464–0.9766`, medium `0.9465–0.9709`, large `0.9656–0.9784`
    - `expired`: small `0.5192–0.9528`, medium `0.9448–0.9845`, large `0.9553–0.9908`
    - `over_budget` (`post_spend > 1`): small `0.9541–0.9955`, medium `0.9585–0.9955`, large `0.9792–0.9979`
    - `high_drift` (`0.90`): small `0.8621–0.9760`, medium `0.8952–0.9804`, large `0.9116–0.9909`
  - Case `(b)` clean and lone unlisted merchant across small/medium/large (plus `$20` ratio `0.10`) — overall **min `0.0141`**, **max `0.2357`** (all `< 0.5`):
    - `clean`: small `0.0151–0.0484`, `$20` ratio `0.0141–0.0484`, medium `0.0269–0.0499`, large `0.0670–0.1160`
    - `lone_unlisted`: small `0.0432–0.1501`, `$20` ratio `0.0403–0.1501`, medium `0.0837–0.1385`, large `0.1994–0.2357`
  - Case `(c)` counterfactual monotonicity & lift (`200` random clean contexts × `5` hard violations × `6` seeds): minimum `ml_risk` delta `>= 0` and mean lift `>= 0.4`.
- **Independent-seed holdout AUC & benchmark copy ([`README.md`](README.md), [`app/static/app.js`](app/static/app.js), [`app/static/index.html`](app/static/index.html)):**
  - On an independent `seed=999` synthetic holdout (`n=2000`) scored by the `seed=42` model: `HistGradientBoostingClassifier` ROC-AUC **`0.9654`** vs. `LogisticRegression` **`0.9430`** (`RuleWeightSum` `0.9541`; same-seed `seed=42` holdout: `0.9707` vs. `0.9412`, `RuleWeightSum` `0.9590`). Updated benchmark descriptions in `README.md` and the dashboard UI accordingly.

## ML Calibration Across Seeds, Honest Metrics, & Pre-Pay Agent Error Note

- **Synthetic generator support for low-amount violations and isolated duplicates ([`app/risk_model.py`](app/risk_model.py)):**
  - Widened `hard_violation` ranges in `generate_synthetic_sessions()` from `amount_ratio ~ U(0.30, 1.25)` and `auto_ratio ~ U(0.60, 1.80)` to `U(0.05, 1.25)` and `U(0.10, 1.80)` so cheap off-category purchases (e.g., `$60` ShoeMart against a `$120` auto-approve limit) are in training support (`min ml_risk = 0.9125` across seeds `[42, 1, 2, 3]`, up from `0.09`).
  - Added a dedicated 5% `duplicate_retry` archetype (and rebalanced sampling weights cleanly to sum to `1.0`) so isolated duplicate retries with clean merchant/category and budget under 100% consistently score high risk (`min ml_risk = 0.8502` across seeds `[42, 1, 2, 3]`, up from `0.26`/`0.34`), while lone unlisted merchants (including `Sushi Zen $70`) stay below `0.5` (`max ml_risk = 0.0621`).
- **Monotonic `HistGradientBoostingClassifier` evaluation ([`app/risk_model.py`](app/risk_model.py)):**
  - Benchmarked `HistGradientBoostingClassifier(monotonic_cst=+1 on category_mismatch, merchant_unapproved, duplicate_flag, is_expired, intent_drift_score)` against `GradientBoostingClassifier` across seeds `[42, 1, 2, 3]`. Kept `GradientBoostingClassifier` because `HistGradientBoostingClassifier` achieved slightly lower holdout ROC-AUC across all four seeds (`0.9354–0.9453` vs `0.9363–0.9541`) and collapsed high-velocity split-spend structuring scores down to `0.1765–0.1902` on seeds `42` and `1` (breaking structuring disagreement detection, whereas `GradientBoostingClassifier` scores `0.7427–0.9045`).
- **Honest model benchmark copy ([`README.md`](README.md), [`app/static/app.js`](app/static/app.js), [`app/static/index.html`](app/static/index.html)):**
  - Removed `row-winner` framing from the Model Benchmark Comparison table, replaced stale `0.9573` HTML fallback placeholders with `0.9450`, and stated plainly that `LogisticRegression` ties `GradientBoostingClassifier` within `0.01` ROC-AUC while GBDT is retained for non-linear feature interactions (keeping the `data_source` disclosure).
- **Accurate pre-pay LLM fallback notes ([`app/agent.py`](app/agent.py)):**
  - Updated `_run_tool_loop()` and `run_shopping_agent()` so when an LLM provider is configured and the tool loop fails before any `pay` call (or finishes with zero `pay` calls), the scripted fallback reports the actual failure and exception type (`LLM tool loop failed before any purchase (<ExceptionType>); ran the offline scripted agent.`) instead of misreporting `"No HF_TOKEN, LOCAL_LLM_BASE_URL, or OPENAI_API_KEY configured..."`.
- **Cross-seed, live-API, & LLM fallback regressions ([`tests/test_regressions.py`](tests/test_regressions.py)):**
  - Added `test_fix_b1_shoemart_vector_across_seeds`, `test_fix_b2_lone_unlisted_merchant_vector_across_seeds`, `test_fix_b3_live_api_dining_simulation_shoemart_vs_sushi_zen`, `test_fix_b4_duplicate_only_vector_across_seeds`, and `test_fix_e_pre_pay_llm_failure_reports_real_error_in_llm_note`.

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
