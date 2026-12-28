# RD-Agent(Q) Project Context (for AI-assisted modification)

This document is a self-contained technical briefing for an AI assistant (or engineer) who needs to understand, run, and extend the RD-Agent quantitative-finance stack in this repository.

## 1. What this project is

RD-Agent is Microsoft's LLM-driven R&D automation framework. The quantitative-finance scenario (`rdagent/app/qlib_rd_loop/`) implements **RD-Agent(Q)**: an automated research loop that proposes hypotheses about **factors** (formulaic features from price-volume data) and **models** (neural architectures), writes Python code with an LLM coder (CoSTEER), executes them against Qlib/Eastmoney-style A-share data, backtests with Qlib, and feeds the result back to the LLM to drive the next iteration.

Core loop (one "loop" = one iteration):

```text
QuantRDLoop (RDLoop)
  1. direct_exp_gen  : LLM picks action (factor|model), proposes hypothesis, converts to experiment task
  2. coding          : CoSTEER (LLM + evaluator loop) writes/validates Python code
  3. running         : coder + runner execute and backtest via Qlib
  4. feedback        : LLM compares against SOTA and produces feedback + new hypothesis
  5. record          : save state, update trace/SOTA library
```

CLI entry point: `rdagent/app/cli.py`.

Useful commands:

```bash
conda activate rdagent
rdagent health_check
rdagent fin_quant --loop-n 1                 # joint factor + model loop
rdagent fin_factor --loop-n 1                # factor only
rdagent fin_model --loop-n 1                 # model only
rdagent fin_quant --path <session_file> --loop-n 1   # resume from snapshot
rdagent ui --port 19899 --log-dir log/       # Streamlit log viewer
```

### Quant loop code map

| Role | Path |
|---|---|
| CLI | `rdagent/app/cli.py` |
| Quant entry | `rdagent/app/qlib_rd_loop/quant.py` (`QuantRDLoop`) |
| Factor-only / model-only entries | `rdagent/app/qlib_rd_loop/factor.py`, `model.py` |
| Loop settings | `rdagent/app/qlib_rd_loop/conf.py` (`FactorBasePropSetting`, `ModelBasePropSetting`, `QuantBasePropSetting`) |
| Generic loop runtime | `rdagent/utils/workflow/loop.py` (`LoopBase.run`, `_run_step`, `dump`, `load`) |
| Generic R&D workflow | `rdagent/components/workflow/rd_loop.py` (`RDLoop`) |
| Factor/model action selection | `rdagent/scenarios/qlib/proposal/quant_proposal.py` (`QlibQuantHypothesisGen`), `bandit.py` |
| Factor proposal | `rdagent/scenarios/qlib/proposal/factor_proposal.py` |
| Model proposal | `rdagent/scenarios/qlib/proposal/model_proposal.py` |
| Factor coder/runner | `rdagent/components/coder/factor_coder/`, `rdagent/scenarios/qlib/developer/factor_coder.py`, `factor_runner.py` |
| Model coder/runner | `rdagent/components/coder/model_coder/`, `rdagent/scenarios/qlib/developer/model_coder.py`, `model_runner.py` |
| Qlib execution workspace | `rdagent/scenarios/qlib/experiment/workspace.py` (`QlibFBWorkspace`) |
| Qlib templates | `rdagent/scenarios/qlib/experiment/factor_template/`, `model_template/` |
| Scenario/prompt text | `rdagent/scenarios/qlib/experiment/prompts.yaml`, `rdagent/scenarios/qlib/prompts.yaml`, `rdagent/components/coder/{factor_coder,model_coder}/prompts.yaml` |
| Alpha factor dictionaries | `rdagent/utils/qlib.py` (`ALPHA20`, `ALPHA158`) |
| Data/feedback helpers | `rdagent/scenarios/qlib/experiment/utils.py`, `rdagent/scenarios/qlib/developer/feedback.py` |

### Action selection

`QuantRDLoop._propose` delegates to `QlibQuantHypothesisGen`. Default `QLIB_QUANT_ACTION_SELECTION=bandit` (other values: `llm`, `random`); the first action is always `factor`. Bandit records metrics per action and chooses factor/model.

## 2. Environment on this machine

- Repo: `/home/spc/RD-Agent` (git branch `main`, base commit `484776c2` "chore(main): release 1.0.0").
- Conda env `rdagent`: CLI runtime; `rdagent` installed editable (`pip install -e . --no-deps --no-build-isolation`), so edits under `/home/spc/RD-Agent/rdagent` are live.
- Conda env `rdagent4qlib`: Qlib execution env. Python 3.10, `pyqlib 0.9.8.dev26` built from microsoft/qlib commit `2fb9380b342556ddb50a4b24e4fe8655d548b2b8`, plus torch 2.14.1, catboost, xgboost, tables, lightgbm, mlflow 3.18.2.
- Qlib market data: `~/.qlib/qlib_data/cn_data` (334 MB).
- `.env` in repo root (never commit): `BACKEND=rdagent.oai.backend.LiteLLMAPIBackend`, `CHAT_MODEL="deepseek/deepseek-flash"` (DeepSeek API), `EMBEDDING_MODEL="litellm_proxy/BAAI/bge-m3"` (SiliconFlow), `MLFLOW_ALLOW_FILE_STORE=true`.
- Health check: `rdagent health_check` (checks env API, Docker, port 19899).

### Local modifications already applied

1. **Embedding truncation fix** — `rdagent/oai/backend/litellm.py::_create_embedding_inner_function` now calls `truncate_content_list(input_content_list, model_name)` before calling `embedding(...)`. Reason: SiliconFlow returns HTTP 400 `"The parameter is invalid. Please check again."` when input exceeds the model token limit (e.g. bge-large-en-v1.5 = 512 WordPiece tokens), which RD-Agent's error-message-based truncation in `rdagent/oai/backend/base.py` does not recognize; it retried 10x and crashed. `rdagent/oai/utils/embedding.py::trim_text_for_embedding` counts/truncates with the model's real HuggingFace tokenizer (`tokenizers.Tokenizer.from_pretrained`, loaded lazily and cached) because litellm's fallback GPT (cl100k) tokenizer undercounts WordPiece models badly (code snippets ~1.55x), falling back to litellm's encode/decode when the tokenizer cannot be loaded.
2. **`MLFLOW_ALLOW_FILE_STORE=true` in `.env`** — mlflow 3.18 refuses the default local `./mlruns` file store unless this is set. Passed to Qlib subprocesses by `LocalEnv` (`env={**os.environ, **env}` in `rdagent/utils/env.py::LocalEnv`).
3. **Pre-generated factor source data** — `rdagent/scenarios/qlib/experiment/utils.py::generate_data_folder_from_qlib()` hard-codes `QTDockerEnv()` and would build a huge Docker image. Instead we ran `rdagent/scenarios/qlib/experiment/factor_data_template/generate.py` with the `rdagent4qlib` conda env and copied outputs to:
   - `git_ignore_folder/factor_implementation_source_data/{daily_pv.h5,README.md}` (full: 2008-12-29~2020-09-25)
   - `git_ignore_folder/factor_implementation_source_data_debug/{daily_pv.h5,README.md}` (debug: 2018-01-02~2019-12-31, 100 instruments)
   If these dirs exist, `get_data_folder_intro()` skips Docker. (Docker path remains in code.)
4. **Python/Docker**: `MODEL_COSTEER_ENV_TYPE` defaults to `conda` (`rdagent/components/coder/model_coder/conf.py`), so factor/model execution uses `QlibCondaEnv(rdagent4qlib)`; Docker is otherwise only used by `QTDockerEnv` (avoided as above).

## 3. Data

### 3.1 Qlib raw data `~/.qlib/qlib_data/cn_data`

```text
calendars/day.txt        # 4943 trading days, 1999-11-10 .. 2020-09-25 (one per line)
instruments/
  all.txt                # 3875 instruments (stocks + indices e.g. SH000300)
  csi100.txt / csi300.txt / csi500.txt   # "CODE start_date end_date" dynamic constituents
features/<code_lower>/
  open.day.bin high.day.bin low.day.bin close.day.bin volume.day.bin change.day.bin factor.day.bin
```

Binary format (`qlib/data/storage/file_storage.py::FileFeatureStorage`): little-endian float32, first value = start index into calendar, remaining values are consecutive daily values from that index (NaN = missing/suspended). Read via Qlib `D.features` or numpy.

Semantics:
- `$open/$high/$low/$close` are **adjusted (复权) prices**, not raw traded prices. `$factor` is the adjustment factor; `adjusted_price ≈ raw_price * factor` (in this dataset factor ~0.477 in 2008 -> ~0.703 in 2017 for SH600000; it changes on ex-dividend/split dates). Qlib backtest uses `$factor` for trading-unit rounding.
- `$change` = daily return `close[t]/close[t-1] - 1` (verified).
- No `$vwap`, `$amount`, fundamentals, industry, news, minute bars in this data pack.
- Test period in templates is 2017-01-01~2020-08-01; data ends 2020-09-25.

### 3.2 `daily_pv.h5` given to factor coder

Generated from Qlib (`factor_data_template/generate.py`): reads `D.instruments()` (all.txt, including indices!) and fields `$open,$close,$high,$low,$volume,$factor`, trims `.loc["2008-12-29":]`, writes HDF5 key `"data"`.

- Full file: MultiIndex `(datetime, instrument)`, 7,584,444 rows, 3875 instruments, 2810 dates (2008-12-29 ~ 2020-09-25), 6 columns `$open $close $high $low $volume $factor`, ~5.78% NaN.
- Debug file: 48,700 rows, 100 instruments, 2018-01-02~2019-12-31, ~2.7% NaN.
- Read: `pd.read_hdf("daily_pv.h5", key="data")` — `key` is the HDF5 dataset name chosen by `df.to_hdf(..., key="data")`, not a column.
- The `README.md` in the data folder (copied from `factor_data_template/README.md`) is injected into the factor coder prompt via `get_data_folder_intro()`; adding columns requires updating it.

## 4. Factor branch

### Interface

LLM proposes 1–5 static factors per round (`qlib_factor_background`, `factor_hypothesis_specification` in `experiment/prompts.yaml`). Coder writes `factor.py` with `calculate_xxx()`, reading `daily_pv.h5` and writing `result.h5` (key `"data"`, MultiIndex `(datetime, instrument)`, single float64 column, no `try/except`, no `main` call outside `if __name__ == "__main__"`, no look-ahead: at day t only use data <= t). Evaluator runs it, checks execution/shape/value/code and iterates with LLM feedback (CoSTEER). Debug data is used for iteration; full data validation in runner.

### Runner and backtest

`rdagent/scenarios/qlib/developer/factor_runner.py::QlibFactorRunner.develop`:
- `base_features` = `ALPHA20` dictionary (`rdagent/utils/qlib.py`: 20 Qlib expressions selected from Alpha158; verified subset).
- `process_factor_data` merges new factor HDF5 outputs into DataFrame; `deduplicate_new_factors` drops new factors whose time-series IC with existing SOTA factor columns is >= 0.99.
- SOTA factor library (accepted previous factors) is concatenated; `combined_factors_df.parquet` saved to workspace.
- Template selected: `conf_baseline.yaml` (if no previous experiments; ALPHA20 expressions via Alpha158DL), `conf_combined_factors.yaml` (LightGBM + ALPHA20 + `StaticDataLoader` for `combined_factors_df.parquet`), or `conf_combined_factors_sota_model.yaml` (if SOTA model exists: GeneralPTNN + `model.py` from SOTA model exp).
- Default model for factor eval: `qlib.contrib.model.gbdt.LGBModel` (loss mse, lr 0.2, max_depth 8, num_leaves 210, subsample 0.8789, colsample_bytree 0.8879, lambda_l1 205.6999, lambda_l2 580.9768, num_threads 20).
- Feedback prompt (`scenarios/qlib/prompts.yaml::factor_feedback_generation`) compares against SOTA; `Replace Best Result` currently keyed on annualized return improvement.

### Available raw material for factors

Only 6 columns: `$open,$high,$low,$close,$volume,$factor`. Derived quantities: returns/log returns, intraday return, gaps, ranges, shadows, volume ratios, rolling means/stds/skew/kurt, regression slope/R²/residual, correlations (price-volume, return-volume), max/min, rank/z-score, cross-sectional normalization, interactions, etc. Qlib operator vocabulary (`qlib/data/ops.py`): `Ref, Delta, EMA, WMA, Mean, Std, Var, Skew, Kurt, Max, Min, Quantile, Med, Mad, Sum, Count, Slope, Rsquare, Resi, Corr, Cov, IdxMax, IdxMin, Rank, Abs, Log, Sign, Power, Greater, Less, If, ...`. `rdagent/utils/qlib.py::ALPHA158` contains 158 classic formulaic factors (K-bar, ROC, MA, STD, BETA, RSQR, RESI, MAX, MIN, QTL, CORR, CORD, CNTP, CNTN, CNTD, SUMP, SUMN, SUMD, VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD, etc.). `ALPHA20` is a 20-item subset used as baseline.

## 5. Model branch

### Interface

LLM proposes a model hypothesis (`model_hypothesis_specification`, `model_experiment_output_format` in `scenarios/qlib/prompts.yaml`) with fields: description, formulation, architecture, variables, hyperparameters, training_hyperparameters (n_epochs, lr, early_stop, batch_size, weight_decay), `model_type` in {"Tabular","TimeSeries"} (coder prompt also mentions "Graph"/"XGBoost" but runner only handles Tabular/TimeSeries). Coder writes `model.py` defining a `torch.nn.Module` subclass and `model_cls = YourClass`.

- Tabular: input `(B, num_features)`, init `model_cls(num_features=num_features)`, output `(B,1)`.
- TimeSeries: input `(B, num_timesteps, num_features)`, init `model_cls(num_features=num_features, num_timesteps=num_timesteps)`, output `(B,1)`.
- No `main`, no `try/except`, all other params must have defaults.
- Coder evaluator (`model_coder/evaluators.py`) runs model with fixed inputs B=8, F=30, T=40, input_value=0.4, param_init_value=0.6, checks output shape (B,1), NaN/Inf, code alignment.

### Runner and backtest

`rdagent/scenarios/qlib/developer/model_runner.py::QlibModelRunner.develop`:
- Features: base `ALPHA20` (20 features); if SOTA factor experiments exist, adds `combined_factors_df.parquet` and `num_features = 20 + len(SOTA factor columns)`.
- `Tabular` -> `DatasetH`; `TimeSeries` -> `TSDatasetH`, `step_len=20`, `num_timesteps=20`.
- Template: `model_template/conf_baseline_factors_model.yaml` (no SOTA factor) or `conf_sota_factors_model.yaml` (SOTA factors); model class is Qlib `qlib.contrib.model.pytorch_general_nn.GeneralPTNN` with `pt_model_uri: "model.model_cls"`, `pt_model_kwargs: {"num_features": ...}`.
- Training: Adam + ReduceLROnPlateau (`pytorch_general_nn.py`), MSE loss, metric=loss early stop; default fallback hyperparams n_epochs=100, lr=2e-4, early_stop=10, batch_size=256, weight_decay=1e-4.
- Model prompt says: architecture-only focus (no feature engineering), prefer GRU/LSTM for time series, do NOT generate GNN currently, control model size (<~1M training samples, ~250K validation).
- Qlib also ships many reference models in `site-packages/qlib/contrib/model/`: `gbdt.py` (LightGBM), `xgboost.py`, `catboost_model.py`, `linear.py`, `double_ensemble.py`, `pytorch_nn.py`, `pytorch_lstm.py/_ts`, `pytorch_gru.py/_ts`, `pytorch_alstm.py/_ts`, `pytorch_transformer.py/_ts`, `pytorch_localformer.py/_ts`, `pytorch_tcn.py/_ts`, `pytorch_tabnet.py`, `pytorch_tft.py`, `pytorch_gats.py`, etc. RD-Agent model branch does not yet dispatch to these non-PyTorch models.

## 6. Qlib backtest configuration (both templates)

```yaml
qlib_init: {provider_uri: "~/.qlib/qlib_data/cn_data", region: cn}
market: csi300 ; benchmark: SH000300
data_handler_config:
  start_time: 2008-01-01 ; end_time: test_end
  instruments: csi300
  data_loader: NestedDataLoader[
     Alpha158DL(config={label: [["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"]],
                        feature: [feature_expressions, feature_names]}),
     (optional) StaticDataLoader("combined_factors_df.parquet")
  ]
  infer_processors:
    - RobustZScoreNorm(fields_group=feature, clip_outlier=true, fit_start_time=2008-01-01, fit_end_time=2014-12-31)
    - Fillna(fields_group=feature)       # default fill_value=0
  learn_processors:
    - DropnaLabel()
    - CSZScoreNorm(fields_group=label)   # cross-sectional z-score per datetime
port_analysis_config:
  strategy: TopkDropoutStrategy(signal=<PRED>, topk=50, n_drop=5)
  backtest: start 2017-01-01, end test_end(2020-08-01), account 1e8,
            limit_threshold 0.095, deal_price close,
            open_cost 0.0005, close_cost 0.0015, min_cost 5
task.model / task.dataset segments:
  train [2008-01-01, 2014-12-31], valid [2015-01-01, 2016-12-31], test [2017-01-01, 2020-08-01]
record: SignalRecord, SigAnaRecord(ana_long_short=False, ann_scaler=252), PortAnaRecord
```

Important semantics:
- `Ref(x, n)` in Qlib (`qlib/data/ops.py::Ref`) = `series.shift(n)`: n>0 looks n days back; n<0 looks into the future. At time t, `Ref($close,-1)=close[t+1]`, `Ref($close,-2)=close[t+2]`. Label `close[t+2]/close[t+1]-1` is the next-day return realizable by deciding at close t and trading at close t+1 -> close t+2 (avoids look-ahead and predicts return not price level).
- `RobustZScoreNorm` fits median and `1.4826*MAD` on train period only; subtracts/divides; clips to [-3,3] (`qlib/data/dataset/processor.py`).
- `CSZScoreNorm` z-scores each date across stocks (scipy zscore).
- `Fillna` default fills NaN with 0 (after inference z-score norm).
- `DropnaLabel` drops training samples without label (e.g. last days).
- `rdagent/scenarios/qlib/experiment/factor_template/read_exp_res.py` reads latest mlflow recorder from `./mlruns` and writes `qlib_res.csv` + `ret.parquet`; metrics include `IC`, `ICIR`, `Rank IC`, `Rank ICIR`, `1day.excess_return_with_cost.annualized_return`, `...without_cost.annualized_return`, `...max_drawdown`, `...information_ratio`, `l2.train/valid`, etc.

## 7. Logs / sessions / UI

- Each run creates `log/<timestamp>/`:
  - `Loop_<i>/<step>/...` step artifacts: `direct_exp_gen/hypothesis generation`, `experiment generation`, `coding/coder result`, `coding/evo_loop_0`, `running/Qlib_execute_log`, `running/runner result`, `running/Quantitative Backtesting Chart`, `feedback/feedback`; `.pkl` objects (secure serialization envelope; see `rdagent/core/serialization.py`).
  - `__session__/<loop_idx>/<step_idx>_<step_name>` pickle snapshots (e.g. `0_direct_exp_gen ... 4_record`) used for `rdagent fin_quant --path ... --loop-n 1`.
  - Component initialization logs (`factor coder/`, `model coder/`, `quant hypothesis generator/`, `scenario/`, etc.).
- Generated code/results live in `git_ignore_folder/RD-Agent_workspace/<hash>/` (factor.py/model.py, conf.yaml, qlib_res.csv, ret.parquet, combined_factors_df.parquet, mlruns inside workspace when run).
- Viewer: `rdagent ui --port 19899 --log-dir /home/spc/RD-Agent/log` (Streamlit; browser `http://localhost:19899`). New Flask+React UI: `rdagent server_ui` (requires `UI_SERVER_AUTH_TOKEN`, static files built in `web/`; not needed for data_science/quant log viewing).

## 8. Known limitations / risks

- Data ends 2020-09-25; no fundamentals, industry, vwap/amount, news, minute data. Only 6 columns in factor coder's `daily_pv.h5`.
- `all.txt` includes index instruments (e.g., SH000300, SH000903, SH000905); factor coder sees them too, but backtest universe is `csi300` constituents.
- Factor dedup threshold is correlation 0.99 (per-day IC of columns). Acceptance feedback is mostly based on annualized return; IC can rise while cost-adjusted ARR/max drawdown worsen due to turnover and concentration.
- Model branch: only Tabular/TimeSeries wired into `model_runner.py`; `Graph`/`XGBoost` mentioned in coder prompts are not handled in runner (`result` would stay None). Optimizer/loss fixed in GeneralPTNN (Adam/MSE). Model coder evaluates with synthetic tensors, not real backtest.
- Embedding: long node content is truncated to model limit (bge-large-en-v1.5 511 tokens; switched to bge-m3 8191 tokens). Full node text is still stored in knowledge graph; embedding only used for semantic retrieval.
- mlflow 3.18+ local file store requires `MLFLOW_ALLOW_FILE_STORE=true`.
- Docker path (`QTDockerEnv`, `generate_data_folder_from_qlib`) is slow; avoid by keeping pre-generated `git_ignore_folder/...` data.
- Security: repo has artifact signing (`~/.rdagent/artifact_signing.key`, secure pickle loading); `.env` secrets must never be committed (`.gitignore` has `.env*`).

## 9. Extension guide (adding data, text/news, models)

### 9.1 Add extra numeric data (indices, market cap, turnover, sector, macro...)

1. Prepare Qlib-format features (or simpler: add columns to `daily_pv.h5`):
   - Qlib route: dump CSV/parquet with Qlib `dump_bin` / `scripts/dump_bin.py` to `~/.qlib/qlib_data/cn_data/features/<code>/<field>.day.bin` and add instruments if new symbols; Qlib expressions can then reference `$field`.
   - Simpler RD-Agent route: modify `rdagent/scenarios/qlib/experiment/factor_data_template/generate.py` to merge extra columns into `daily_pv_all.h5` / `daily_pv_debug.h5` (aligned on `(datetime, instrument)`), then re-generate files into `git_ignore_folder/factor_implementation_source_data{,_debug}/daily_pv.h5`.
2. Update `factor_data_template/README.md` (and copied `README.md`) with new column descriptions — it is injected into the factor coder prompt via `get_data_folder_intro()` (`scenarios/qlib/experiment/utils.py`).
3. Update factor prompt knowledge if needed: `rdagent/scenarios/qlib/experiment/prompts.yaml` (`qlib_factor_background`, `factor_hypothesis_specification`) and `rdagent/scenarios/qlib/proposal/factor_proposal.py` (RAG/context).
4. For features that must enter Qlib training directly (not only through generated factor values), add expressions to `ALPHA20`/new base feature dict in `rdagent/utils/qlib.py` or edit the template `data_loader` in `factor_template/conf_*.yaml` / `model_template/conf_*.yaml`; ensure numeric, finite, date-aligned, no future leakage.
5. Change universe/segments/dates via `conf.py` settings (`QLIB_FACTOR_*`, `QLIB_MODEL_*` env vars) or templates (`market`, `benchmark`, `_start/_end`).

### 9.2 Add news / text data

Qlib only reads numeric arrays; text must be transformed into numeric daily features first (or turned into prompt context):
1. Ingest headlines/posts with timestamps; align to trading date and instrument (respect publication time to avoid look-ahead, e.g. only news before market close -> available next day).
2. Extract features: sentiment score, event categories, LLM summary embeddings reduced by PCA/autoencoder, mention counts, topic strengths, market-wide sentiment; write into `daily_pv.h5` or Qlib bins as extra columns. For text-aware factor code, document columns in README.
3. For LLM to reason over raw news: add a retrieval/context component in `factor_proposal.py` / `model_proposal.py` prompts or a new action in `quant_proposal.py`/`QuantRDLoop` that fetches daily news summaries into the prompt (note: current repository has no internet tool for the LLM; you must implement ingestion + retrieval yourself).
4. Validate leakage and missing coverage; keep text-derived features stationary across train/valid/test.

### 9.3 Add more models (trees, ensembles, etc.)

- Current model branch is PyTorch-only via `model.py` + `GeneralPTNN`. To support LightGBM/XGBoost/CatBoost:
  - add a new `model_type` (e.g. `XGBoost`/`LGBModel`) or a dedicated experiment/coder path;
  - add dispatch in `rdagent/scenarios/qlib/developer/model_runner.py` (build `env_to_use` and choose a new template using `qlib.contrib.model.xgboost.XGBModel` etc.);
  - create `model_template/conf_*_xgb.yaml`; update `rdagent/components/coder/model_coder/prompts.yaml` / evaluators (non-torch models have no forward/`model_cls`, so coder evaluator must change or bypass model coder for tree models);
  - alternatively keep `model.py` as torch and use best of both worlds; or add a `model_type` field accepted in `ModelTask` and runner.
- Add ensembling/stacking by writing a `model.py` that combines multiple sub-networks or by extending runner to train several models and average scores.
- Update hypothesis prompts (`model_hypothesis_specification`) and RAG strings (`model_proposal.py`, `quant_proposal.py`) to tell LLM about supported types/constraints.

### 9.4 Backtest / evaluation improvements

- Try rolling walk-forward or multiple seeds; add significance tests (IC t-stat, bootstrap); track turnover explicitly.
- Change acceptance criteria in `factor_feedback_generation` / `model_feedback_generation` prompts (`scenarios/qlib/prompts.yaml`) and feedback decision logic in `factor_runner.py`/`model_runner.py`/`feedback.py`; currently keyed on annualized return.
- Change label/loss (e.g. rank IC loss, multi-horizon), portfolio strategy (`TopkDropoutStrategy` params in templates), costs, universe (`market`), and benchmark.
- Add leakage guards: test-set labels only for evaluation; never feed future features; normalize processors fitted on train only (already done). Validate data alignment when adding new data.
- Engineering: deterministic seeds, robust persistence (currently pickle under `log/`), LLM cost/retry controls, tests for new data/model paths.

### 9.5 Known TODO/debug entry points

- `rdagent/oai/backend/base.py::_try_create_chat_completion_or_embedding` — retry/truncation logic (embedding truncation currently patched in `litellm.py`).
- `rdagent/utils/env.py::QlibCondaEnv.prepare` / `QTDockerEnv.prepare` — env setup / data download.
- `rdagent/scenarios/qlib/experiment/utils.py::generate_data_folder_from_qlib` — hard-coded Docker data generation.
- `rdagent/components/coder/factor_coder/` and `model_coder/` — CoSTEER evaluator and prompts.
- `rdagent/utils/workflow/loop.py` — session snapshot/resume, exception handling, parallel loops.
- `rdagent/scenarios/qlib/experiment/workspace.py` — executes `qrun conf.yaml` and `read_exp_res.py`, parses `qlib_res.csv`.

## 10. Quick verification commands

```bash
cd /home/spc/RD-Agent
conda activate rdagent
rdagent health_check --no-check-env --no-check-docker
rdagent fin_factor --loop-n 1
rdagent fin_model --loop-n 1
rdagent fin_quant --loop-n 1
rdagent ui --port 19899 --log-dir log/
```

Manual Qlib check (in `rdagent4qlib` conda env):

```bash
conda run -n rdagent4qlib python - <<'PY'
import qlib
from qlib.constant import REG_CN
qlib.init(provider_uri="/home/spc/.qlib/qlib_data/cn_data", region=REG_CN)
from qlib.data import D
print(len(D.calendar()), D.calendar()[0], D.calendar()[-1])
print(D.features(["SH600000"], ["$open","$close","$volume","$factor"], start_time="2017-01-03", end_time="2017-01-06"))
PY
```

## 11. Prompts you can give another AI

- "Using PROJECT_CONTEXT_FOR_AI.md, modify RD-Agent so factor proposals can use a new numeric field `news_sentiment` in daily_pv.h5; list files changed and tests."
- "Add LightGBM/XGBoost/CatBoost as selectable `model_type` in the quant model branch, including model_runner dispatch, templates, coder evaluator, and prompts."
- "Design a leakage-safe pipeline that converts daily Chinese news headlines into per-stock daily features and integrates them as factor inputs; identify all code touch points."
- "Improve the quant evaluation loop to use rolling walk-forward validation, ICIR/turnover-aware acceptance, and multiple-seed robustness; map exact files and functions."
