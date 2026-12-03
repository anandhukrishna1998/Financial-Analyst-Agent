---
name: critic-grounding-synthesizer
description: >-
  Enforce numeric grounding, snapshot as_of and incomplete-cost disclosures, Answer.svelte
  numeric-last-column markdown tables, secret redaction, and AdvisoryBrief generation.
  Use when editing CriticSynthesizerAgent, validate_grounding, or build_advisory_brief.
---

# Critic & Grounding Synthesizer (`CriticSynthesizerAgent`)

Source of truth: [`critic.py`](../../../src/financial_analyst/agents/critic.py) (`CriticSynthesizerAgent`, `validate_grounding`, `build_advisory_brief`, `convert_eur_to_display`) and [`config.py`](../../../src/financial_analyst/config.py) (`scrub_secrets`, `collect_known_secrets`).

## Synthesis & Verification Loop

1. **Sanitized Prompt Assembly:**
   - Sanitizes `question`, up to last 4 `(user_turn, assistant_turn)` history pairs, and `revision_feedback`.
   - Wraps broker instrument names/tickers/platforms, alerts, SIPs, `overlap_pairs`, `screener` labels, `quotes`, `untrusted_news`, and `bull_bear_findings` with `[UNTRUSTED_EXTERNAL_TEXT]` framing.
   - Suppresses `cost_eur`, `gain_eur`, `gain_pct`, `gain_price_eur`, `gain_fx_eur` (and open-lot cost/gain fields) for any holding with non-`"ok"` `reconciliation_status` or `cost_status`.
2. **LLM Completion:** Routes `quick_qa` to `tier="fast"` and all other intents to `tier="reasoning"`.
3. **Deterministic Validation (`validate_grounding` — BEFORE redaction):**
   - Flags echoed `api_key_override` or server-configured secrets.
   - Enforces presence of snapshot `as_of` date and incomplete/unreconciled disclosure words when applicable.
   - Validates every markdown table ends data rows with a plain numeric cell (`^-?\d+(?:\.\d+)?$`, no currency symbols, `%`, or commas).
   - Verifies every numeric figure in prose/tables against `_build_verified_number_set` (converting only EUR-denominated fields via `display_currency` FX while keeping India FY `125000.00 INR` intact).
4. **Revision vs. Final Output:** Scrubs secrets from `answer_text` and issues, loops at most `max_revisions` times (`needs_revision=True`), and emits `AskResponse` + currency-aware `AdvisoryBrief`.

## Guardrails & Completion Criteria

- **Validate before scrub:** Always run `validate_grounding` on the raw LLM output *before* `scrub_secrets` so leaked secrets trigger critic revision and `partial` status logging if unresolved.
- **Verification:** Covered by `tests/test_agents_graph.py` and `tests/test_api.py`.
