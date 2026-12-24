# RD-Agent Quant Agent Learning Guide

This guide is a repeatable path for learning the quant research agent in this repository from the runtime loop down to Qlib factor/model backtests.

The repository is a research and backtesting agent. It proposes factors and models, generates code, runs historical Qlib experiments, and uses the results to guide the next experiment. It does not contain a broker integration or a live order execution system.

## 0. The target mental model

Keep this pipeline in mind while reading the code:

```text
user/configuration
    -> QuantRDLoop
    -> hypothesis: factor or model
    -> experiment task and workspace
    -> generated code
    -> Qlib training/backtest
    -> metrics and artifacts
    -> LLM feedback
    -> Trace history
    -> next experiment
```

The runtime guide in `agent_loop_runtime.md` describes a production architecture with a database, message queue, leases, policy engine, and live-trading controls. RD-Agent implements a local research version of those ideas using Python objects, `asyncio`, session snapshots, and Qlib environments.

## 1. Environment and first checks

- [ ] Use Python 3.10 or 3.11.
- [ ] Activate the Conda environment named `rdagent`.
- [ ] Install this repository in editable mode.
- [ ] Configure the LLM backend in `.env`.
- [ ] Prepare Qlib data at the configured `provider_uri`.
- [ ] Choose either the Conda or Docker Qlib execution environment.
- [ ] Run the repository health check.

Useful commands:

```bash
conda activate rdagent
python --version
python -m pip install -e .
rdagent health_check --no-check-env
```

The default quant templates expect Qlib data at `~/.qlib/qlib_data/cn_data`. Read the installation instructions in `README.md` and `docs/installation_and_configuration.rst` before changing the data path.

## 2. Read the generic workflow engine first

Read these files in order:

1. `rdagent/utils/workflow/loop.py`
2. `rdagent/utils/workflow/tracking.py`
3. `rdagent/components/workflow/rd_loop.py`
4. `rdagent/core/proposal.py`
5. `rdagent/core/experiment.py`

Questions to answer while reading:

- How are workflow methods discovered as ordered steps?
- How are `loop_idx` and `step_idx` used?
- How does `asyncio.Queue` coordinate local workers?
- When is a step snapshot written?
- How does `LoopBase.load()` resume a session?
- What information is stored in `Trace.hist` and `Trace.dag_parent`?
- How are exceptions converted into feedback or used to skip a loop?

Important runtime methods:

```text
LoopBase.run
LoopBase.kickoff_loop
LoopBase.execute_loop
LoopBase._run_step
LoopBase.dump
LoopBase.load
RDLoop.direct_exp_gen
RDLoop.coding
RDLoop.running
RDLoop.feedback
RDLoop.record
```

## 3. Read the quant specialization

Read these files next:

1. `rdagent/app/qlib_rd_loop/conf.py`
2. `rdagent/app/qlib_rd_loop/quant.py`
3. `rdagent/scenarios/qlib/proposal/quant_proposal.py`
4. `rdagent/scenarios/qlib/experiment/quant_experiment.py`
5. `rdagent/scenarios/qlib/proposal/factor_proposal.py`
6. `rdagent/scenarios/qlib/proposal/model_proposal.py`

The most important object is `QuantRDLoop`. It constructs the scenario, hypothesis generator, factor/model converters, coders, runners, and feedback generators.

The quant loop has two research actions:

- `factor`: generate a new predictive feature and test it;
- `model`: generate or tune a model that consumes the available features.

The default action selector is configured by `QLIB_QUANT_ACTION_SELECTION` and defaults to `bandit`. The other supported choices are `llm` and `random`.

## 4. Understand the factor path

Read:

1. `rdagent/components/coder/factor_coder/`
2. `rdagent/scenarios/qlib/developer/factor_coder.py`
3. `rdagent/scenarios/qlib/developer/factor_runner.py`
4. `rdagent/scenarios/qlib/developer/utils.py`
5. `rdagent/scenarios/qlib/experiment/factor_experiment.py`
6. `rdagent/scenarios/qlib/experiment/factor_template/conf_baseline.yaml`
7. `rdagent/scenarios/qlib/experiment/factor_template/conf_combined_factors.yaml`

Trace one factor experiment all the way through:

```text
hypothesis
    -> QlibFactorExperiment
    -> factor code in a workspace
    -> factor data extraction
    -> duplicate-factor filtering
    -> combined_factors_df.parquet
    -> Qlib model and portfolio backtest
    -> qlib_res.csv and ret.parquet
```

Pay attention to `deduplicate_new_factors()`. It compares new factors with existing factors using information correlation and rejects factors that are too similar.

## 5. Understand the model path

Read:

1. `rdagent/components/coder/model_coder/`
2. `rdagent/scenarios/qlib/developer/model_coder.py`
3. `rdagent/scenarios/qlib/developer/model_runner.py`
4. `rdagent/scenarios/qlib/experiment/model_experiment.py`
5. `rdagent/scenarios/qlib/experiment/model_template/conf_baseline_factors_model.yaml`
6. `rdagent/scenarios/qlib/experiment/model_template/conf_sota_factors_model.yaml`

Trace these model-specific decisions:

- `Tabular` versus `TimeSeries` model type;
- `DatasetH` versus `TSDatasetH`;
- model hyperparameters such as `n_epochs`, `lr`, `batch_size`, and `early_stop`;
- whether an accepted factor library is loaded;
- how `model.py` is injected into the Qlib workspace.

## 6. Understand the Qlib experiment and metrics

Read:

1. `rdagent/scenarios/qlib/experiment/workspace.py`
2. `rdagent/scenarios/qlib/experiment/factor_template/conf_baseline.yaml`
3. `rdagent/scenarios/qlib/experiment/model_template/conf_baseline_factors_model.yaml`
4. `rdagent/scenarios/qlib/developer/feedback.py`

The default templates define the data range, label, feature processing, model, portfolio strategy, benchmark, transaction costs, and recorders.

The feedback code focuses on metrics including:

- information coefficient (`IC`);
- annualized excess return with cost;
- maximum drawdown.

Learn what each metric means before trusting the LLM feedback. A backtest is a historical simulation and does not prove future profitability.

## 7. Run the smallest complete experiment

Start with one quant loop:

```bash
rdagent fin_quant --loop_n 1
```

Use `--step_n` when you want to stop after a limited number of workflow steps:

```bash
rdagent fin_quant --step_n 1
```

Use a duration limit for a longer session:

```bash
rdagent fin_quant --loop_n 3 --all-duration 30m
```

Do not begin with a large loop count. First locate the generated session directory and inspect each saved step after the run.

For each run, record:

- the hypothesis text;
- whether the action was `factor` or `model`;
- the generated files;
- the exact Qlib configuration;
- the train, validation, and test date ranges;
- the result metrics;
- the LLM feedback and replacement decision;
- any exception and retry behavior.

## 8. Learn session persistence and recovery

After a run, inspect the session snapshots under the configured log path, especially the `__session__` directory. Then resume from a saved step using the `path` argument exposed by the CLI:

```bash
rdagent fin_quant --path <saved-session-path> --loop_n 1
```

Read `LoopBase.dump()` and `LoopBase.load()` while doing this. The repository uses secure serialized snapshots and local files. This is conceptually similar to checkpoint recovery, but it is not the database-backed state store described in `agent_loop_runtime.md`.

## 9. Compare the repository with the production runtime guide

Use this checklist after you understand one complete run:

- [ ] Loop controller: identify the local controller and worker coordination.
- [ ] State: identify every object and file needed to resume a run.
- [ ] LLM: identify prompt construction, response parsing, and failure handling.
- [ ] Tools: identify how factor/model execution is dispatched.
- [ ] Queue: identify the local queue and its limits.
- [ ] Policy: identify validation and user-interaction points.
- [ ] Trace: identify logs, experiment trace, and artifacts.
- [ ] Budgets: identify `step_n`, `loop_n`, and `all_duration` behavior.
- [ ] Recovery: identify session reload, cache behavior, and exception paths.
- [ ] Safety: verify that no code path can place a live order.

The production features that would still need to be designed around this repository include a relational run store, distributed leases, idempotent asynchronous tool execution, an approval service, a policy engine, external message queues, OpenTelemetry traces, and a separate paper/live execution service.

## 10. Suggested study milestones

### Milestone A: Runtime basics

- [ ] Explain how `LoopMeta` builds the workflow steps.
- [ ] Explain how `LoopBase.run()` starts kickoff and execution tasks.
- [ ] Explain when a step snapshot is created.
- [ ] Resume a saved session.

### Milestone B: Quant research basics

- [ ] Explain what a factor is.
- [ ] Explain what the label represents.
- [ ] Explain how the model uses the features.
- [ ] Explain the portfolio strategy and transaction costs.
- [ ] Interpret IC, return, and maximum drawdown.

### Milestone C: One factor experiment

- [ ] Follow a factor hypothesis into generated code.
- [ ] Find the extracted factor data.
- [ ] Find the combined factor parquet file.
- [ ] Find the Qlib result and feedback.

### Milestone D: One model experiment

- [ ] Follow a model hypothesis into `model.py`.
- [ ] Explain the dataset and model class used.
- [ ] Explain the training hyperparameters.
- [ ] Compare the model result with the current best experiment.

### Milestone E: Runtime engineering

- [ ] Map the local checkpoint design to the state-store section of `agent_loop_runtime.md`.
- [ ] Identify where idempotency would be required if Qlib became an asynchronous service.
- [ ] Design a deterministic policy boundary before any broker integration.
- [ ] Design paper trading and risk controls separately from research code.

## Key entry points

- `agent_loop_runtime.md` — production runtime architecture checklist.
- `README.md` — repository overview and installation.
- `docs/scens/quant_agent_fin.rst` — quant scenario guide.
- `rdagent/app/cli.py` — CLI commands such as `fin_quant`.
- `rdagent/app/qlib_rd_loop/quant.py` — quant loop entry point.
- `rdagent/app/qlib_rd_loop/conf.py` — quant settings.
- `rdagent/utils/workflow/loop.py` — generic loop runtime.
- `rdagent/components/workflow/rd_loop.py` — generic research workflow.
- `rdagent/scenarios/qlib/proposal/quant_proposal.py` — factor/model action selection.
- `rdagent/scenarios/qlib/developer/factor_runner.py` — factor execution.
- `rdagent/scenarios/qlib/developer/model_runner.py` — model execution.
- `rdagent/scenarios/qlib/experiment/workspace.py` — Qlib execution and result loading.
- `rdagent/scenarios/qlib/experiment/factor_template/` — factor backtest templates.
- `rdagent/scenarios/qlib/experiment/model_template/` — model backtest templates.
