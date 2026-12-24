# Modern Quant Agent Notes

> Scope: engineering changes actually landed on branch `feat/modern-quant`.
> No experiment numbers are invented; result cells are `[TBD]` until the full
> CSI300 3-Loop run and the Locked Holdout blind test are completed.

## 1. Motivation & System Overview

Before: a static offline alpha-mining script on 2020-era data, judged by a single
metric (annualized return), vulnerable to reward hacking (high turnover, deeper
drawdown, correlation twins) and to non-point-in-time (PIT) future leakage.

After: a **PIT multi-modal data foundation + neuro-symbolic anti-cheating referee +
closed-loop attribution** pipeline.

```text
                ┌───────────────────────────────────────────────┐
                │  Alert site snapshot (ASSETS / EVENTS / CRISIS) │
                │        + Baostock / AkShare market data         │
                └───────────────────┬───────────────────────────┘
                                    │ parse_alert_site.py (strip ex-post fields)
                                    │ build_modern_qlib.py (PIT calendar, tradestatus)
                                    ▼
        ┌─────────────────────────────────────────────────────────────┐
        │ cn_data_modern (qlib bin) + modern_factor_data/daily_pv.h5  │
        │  10 cols incl. $retail_crowding, $social_alert_score        │
        └───────────────────┬─────────────────────────────────────────┘
                            │ FactorCoder / Runner (JSON-isolated workspaces)
                            ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │ M3 Referee: abs-corr dedup -> qrun -> metrics -> SOTA Gate -> LLM   │
   │  feedback (validated JSON) + drawdown-window event attribution      │
   └──────────────────────────────────────────────────────────────────────┘
                            │ locked blind replay
                            ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │ eval_locked_holdout.py: Baseline(ALPHA20) vs SOTA on unseen holdout  │
   └──────────────────────────────────────────────────────────────────────┘
```

## 2. Four Core Engineering Highlights

### 2.1 M1+M2 — PIT Data Foundation (`parse_alert_site.py`, `build_modern_qlib.py`, 8 tests)

- `parse_alert_site.py`: parses inline JS literals with a recursive-descent
  tokenizer (no `eval`), enforces a PIT allow-list — ex-post fields
  `lag / ret / verdict / why` are dropped at source and asserted absent.
  Provenance columns (`snapshot_at`, `pit_verified=False`,
  `source_note="static_snapshot_unverified_pit"`) are persisted.
- `build_modern_qlib.py`:
  - Asia/Shanghai cutoff: publish time `>= 15:00:00` (or missing H:M:S) rolls to
    the **strictly next** trading day; no next trading day -> dropped into
    `pending_event_digest.parquet`, never back-dated.
  - `tradestatus` suspension masking: suspended days stay `NaN` in qlib bins and
    in `$open/$high/$low/$close/$volume`; `$amount/$turnover/$retail_crowding/`
    `$social_alert_score` are asserted zero-NaN.
  - `--include-unverified-alert` strict isolation: default `False` forces
    `$social_alert_score = 0.0` and keeps alert events out of the digest.
  - Honest metadata: `universe_mode="current_csi300_static"`,
    `survivorship_bias_warning=true`.
- Tests: `test/modern_data/test_pit_and_qlib_bin.py` — **8 tests** (PIT schema,
  qlib bin roundtrip via real `FileFeatureStorage`, no benchmark in
  `csi300.txt`/h5, crowding causality, social-alert T+1, date/time cutoff,
  legacy cache rejection, suspension masking + downstream retention).

### 2.2 M3 — Neuro-Symbolic Referee & Dedup (`factor_runner.py`, `feedback.py`, `prompts.yaml`)

- `deduplicate_new_factors`: daily cross-sectional correlation is taken as
  `abs(corr)` **before** averaging/maxing; threshold is env-configurable
  `QLIB_FACTOR_DEDUP_THRESHOLD` (default `0.75`). A factor with `+0.90` on day 1
  and `-0.90` on day 2 is therefore blocked (signed mean would be 0).
- Fail-Closed SOTA Gate (`evaluate_sota_gate`):
  - default on (`QLIB_STRICT_SOTA_GATE=true`); `None`/empty -> `missing_result`;
  - requires finite, non-positive `max_drawdown` on both sides (worse than
    `sota_mdd - 0.02` blocked), finite `IC > 0.005`;
  - requires `information_ratio` improvement (or explicit legacy fallback to
    `annualized_return` improvement when both sides lack IR);
  - turnover (if present) must be finite and within `[0.0, 0.50]`.
  - Factor and Model branches both use `decision = llm_decision AND gate_passed`,
    appending `[SOTA Gate Blocked: ...]` to `reason` when blocked.
- `prompts.yaml`: SOTA acceptance criteria rewritten from "any ARR bump wins" to
  risk-adjusted multi-metric judgment (IR, Rank IC/ICIR, MaxDD, turnover) plus
  attribution against the drawdown-window event context.
- Drawdown attribution (`extract_drawdown_event_context`): aligns with qlib
  `risk_analysis(..., mode="sum")` — `cum = excess.cumsum()`,
  `dd = cum - cum.cummax()`, peak `dd_start` .. trough `dd_end`; date index is
  tz-normalized to Asia/Shanghai and malformed input degrades to `""`.

### 2.3 Agent Runtime — Real Debugging Case (24 tests)

- Observed failure in a real log: a reasoning model leaked
  `<｜end▁of▁thinking｜>` plus a corrupted 4-key draft into the response; the
  lenient `JSONParser` in `base.py` (triggered by `json_mode=True`) silently
  extracted/invalidated it, and downstream `.get(default)` writes masked missing
  `Reasoning` / `Replace Best Result` as `"No reasoning provided"` / `"no"`.
- Fix in `feedback.py` (no change to `base.py`):
  - `_call_feedback_llm_with_validation` calls the backend with
    **`json_mode=False`**, so raw text (incl. thinking tags) reaches
    `parse_and_validate_feedback_json`;
  - only text after the **last** thinking-end marker is parsed; drafts inside the
    thinking chain are never trusted; missing/blank required keys or non-boolean
    `bool_key` raise `ValueError`;
  - retries are bounded (`1 + max_retries`) in this layer, with a
    `[CORRECTION REQUIRED]` suffix; schema exhaustion fails fast;
  - transport retries (`base.py` `max_retry`) and semantic schema retries
    (`feedback.py`) are layered and tested through the real backend chain.
- Tests: `test/modern_data/test_m3_referee_and_attribution.py` — **24 tests**
  (dedup abs/flip, gate fail-closed boundaries, Factor/Model gate combinations,
  drawdown cumsum vs `risk_analysis`, date/timezone robustness, template
  `n_drop=0` rendering, JSON validation and real-chain retry budget).

### 2.4 Out-of-Sample Anti-Peeking

- Four isolated segments: `Train (2018-01-01~2022-12-31)` /
  `Valid (2023-01-01~2023-12-31)` / `Test (2024-01-01~2025-06-30)` /
  **Locked Holdout (2025-07-01~2026-12-24)**, the holdout never seen by the agent.
- `scripts/modern_data/eval_locked_holdout.py`:
  - `validate_holdout_split` hard-asserts
    `train_start < train_end < valid_start < valid_end < holdout_start <= holdout_end`;
  - `build_holdout_env` reuses the agent's exact templates (`conf_baseline.yaml`
    vs `conf_combined_factors.yaml`, ALPHA20 features, same topk/n_drop,
    `MLFLOW_ALLOW_FILE_STORE=true`), with isolated temp workspaces for Baseline
    and SOTA;
  - `build_comparison_report` emits `holdout_report.md` / `holdout_summary.json`
    with 8 metrics, deltas, and the same `evaluate_sota_gate` verdict;
  - `--dry-run` renders + validates configs without running `qrun`;
  - `discover_sota_parquets` / `--find-latest-sota-log` lists recent
    `combined_factors_df.parquet` files.
- Tests: `test/modern_data/test_holdout_eval.py` — **4 tests**.

## 3. Reproduction Commands

```bash
# 1) Data foundation (PIT alert snapshot + modern qlib binary)
conda run -n rdagent4qlib python scripts/modern_data/parse_alert_site.py
conda run -n rdagent4qlib python scripts/modern_data/build_modern_qlib.py \
  --start-date 2018-01-01 --limit 0 --include-unverified-alert

# 2) Full regression
conda run -n rdagent4qlib pytest -v test/modern_data/test_pit_and_qlib_bin.py
conda run -n rdagent python pytest -v test/modern_data/test_m3_referee_and_attribution.py
conda run -n rdagent pytest -v test/modern_data/test_holdout_eval.py

# 3) Agent loop (3 rounds, modern data env)
bash scripts/modern_data/run_modern_factor.sh 3
#    full 300-stock library: TOPK=50 N_DROP=5 bash scripts/modern_data/run_modern_factor.sh 3

# 4) Locked Holdout blind evaluation
python scripts/modern_data/eval_locked_holdout.py --dry-run
python scripts/modern_data/eval_locked_holdout.py \
  --sota-parquet <combined_factors_df.parquet> \
  --output-dir git_ignore_folder/holdout_eval_report

# 5) Streamlit UI
conda run -n rdagent streamlit run rdagent/log/ui/app.py
```

## 4. Final Results (to be filled after full run)

| Stage | Metric | Baseline (ALPHA20) | SOTA | Delta |
| --- | --- | --- | --- | --- |
| Holdout | IC | [TBD] | [TBD] | [TBD] |
| Holdout | Rank IC / Rank ICIR | [TBD] | [TBD] | [TBD] |
| Holdout | ICIR | [TBD] | [TBD] | [TBD] |
| Holdout | 1day.excess_return_with_cost.annualized_return | [TBD] | [TBD] | [TBD] |
| Holdout | 1day.excess_return_with_cost.information_ratio | [TBD] | [TBD] | [TBD] |
| Holdout | 1day.excess_return_with_cost.max_drawdown | [TBD] | [TBD] | [TBD] |
| Holdout | 1day.turnover.mean | [TBD] | [TBD] | [TBD] |
| Holdout | SOTA Gate verdict | [TBD] | [TBD] | — |

[TBD: 待全量 CSI300 3-Loop 与 Holdout 盲测回填]
