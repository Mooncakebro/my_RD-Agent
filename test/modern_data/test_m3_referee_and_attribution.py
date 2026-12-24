"""M3 referee/attribution tests: dedup abs-corr, SOTA gate, drawdown attribution, feedback.llm."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rdagent.oai.backend import base as backend_base  # noqa: E402
from rdagent.oai.backend.base import APIBackend  # noqa: E402
from rdagent.scenarios.qlib.developer import feedback as feedback_mod  # noqa: E402
from rdagent.scenarios.qlib.developer.feedback import (  # noqa: E402
    M_ARR,
    M_IC,
    M_IR,
    M_MDD,
    M_TURNOVER,
    FACTOR_FEEDBACK_BOOL_KEY,
    FACTOR_FEEDBACK_REQUIRED_KEYS,
    QlibModelExperiment2Feedback,
    _call_feedback_llm_with_validation,
    evaluate_sota_gate,
    extract_drawdown_event_context,
    parse_and_validate_feedback_json,
    process_results,
)
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner  # noqa: E402


def _make_corr_frame(rs: dict[str, float], n_inst: int = 60, n_days: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build SOTA/new feature frames whose cross-sectional corr equals `rs` exactly."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=n_inst)
    z = rng.normal(size=n_inst)
    z = z - (z.dot(x) / x.dot(x)) * x  # orthogonalize against x
    x_n = x / np.linalg.norm(x)
    z_n = z / np.linalg.norm(z)

    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    instruments = [f"S{i:04d}" for i in range(n_inst)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])

    n_rows = len(index)
    sota = pd.DataFrame({"sota_0": np.tile(x_n, n_days)}, index=index)
    cols = {}
    for name, r in rs.items():
        y = r * x_n + np.sqrt(max(0.0, 1.0 - r**2)) * z_n
        cols[name] = np.tile(y, n_days)
    new = pd.DataFrame(cols, index=index)
    assert len(sota) == n_rows
    return sota, new


def test_dedup_blocks_high_pos_and_neg_corr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QLIB_FACTOR_DEDUP_THRESHOLD", raising=False)
    # avoid pandarallel multiprocessing overhead in unit tests
    monkeypatch.setattr(pd.DataFrame, "parallel_apply", pd.DataFrame.apply, raising=False)

    sota, new = _make_corr_frame({"g_pos": 0.85, "g_neg": -0.95, "g_low": 0.30})
    runner = object.__new__(QlibFactorRunner)
    kept = runner.deduplicate_new_factors(sota, new)
    assert list(kept.columns) == ["g_low"], f"unexpected survivors: {list(kept.columns)}"

    # threshold is read from env: strict 0.2 rejects even the 0.30 feature
    monkeypatch.setenv("QLIB_FACTOR_DEDUP_THRESHOLD", "0.2")
    kept_strict = runner.deduplicate_new_factors(sota, new)
    assert list(kept_strict.columns) == []


def test_sota_gate_blocks_reward_hacking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)
    sota = pd.Series({M_IC: 0.02, M_ARR: 0.10, M_MDD: -0.10, M_IR: 1.0, M_TURNOVER: 0.2})
    base_cur = {M_IC: 0.03, M_ARR: 0.25, M_MDD: -0.10, M_IR: 1.5, M_TURNOVER: 0.2}

    # 1) ARR up but max drawdown worsened by > 2pp -> blocked
    blocked_mdd = dict(base_cur, **{M_MDD: -0.15})
    passed, msg = evaluate_sota_gate(pd.Series(blocked_mdd), sota)
    assert passed is False and "max_drawdown" in msg

    # 2) drawdown ok but net IR decreased -> blocked
    blocked_ir = dict(base_cur, **{M_IR: 0.9})
    passed, msg = evaluate_sota_gate(pd.Series(blocked_ir), sota)
    assert passed is False and "information_ratio" in msg

    # 3) turnover too high -> blocked
    blocked_turnover = dict(base_cur, **{M_TURNOVER: 0.60})
    passed, msg = evaluate_sota_gate(pd.Series(blocked_turnover), sota)
    assert passed is False and "turnover" in msg

    # 4) IC too low -> blocked
    blocked_ic = dict(base_cur, **{M_IC: 0.001})
    passed, msg = evaluate_sota_gate(pd.Series(blocked_ic), sota)
    assert passed is False and "ic" in msg

    # 5) all checks satisfied -> passed
    ok_cur = dict(base_cur, **{M_MDD: -0.11, M_IR: 1.20, M_TURNOVER: 0.30, M_IC: 0.02})
    passed, msg = evaluate_sota_gate(pd.Series(ok_cur), sota)
    assert passed is True, msg
    assert msg == "passed"

    # 6) kill switch disables the gate
    monkeypatch.setenv("QLIB_STRICT_SOTA_GATE", "false")
    passed, msg = evaluate_sota_gate(pd.Series(blocked_mdd), sota)
    assert (passed, msg) == (True, "gate_disabled")


def test_drawdown_event_attribution_window(tmp_path: Path) -> None:
    dates = pd.date_range("2024-02-20", "2024-04-10", freq="D")
    excess = pd.Series(0.005, index=dates)
    excess.loc["2024-03-02":"2024-03-10"] = -0.03  # monotonic decline -> trough on 03-10
    excess.loc["2024-03-11":] = 0.05  # strong recovery
    ret = pd.DataFrame(
        {"return": excess + 0.001, "bench": 0.001, "cost": 0.0},
        index=dates,
    )
    ret.index.name = "datetime"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ret.to_parquet(workspace / "ret.parquet")

    digest = pd.DataFrame(
        [
            {"trade_date": "2024-02-25", "source": "akshare_cls", "title": "outside_before", "summary": "x"},
            {"trade_date": "2024-03-03", "source": "alert_site", "title": "inside_one", "summary": "s1"},
            {"trade_date": "2024-03-07", "source": "akshare_cls", "title": "inside_two", "summary": "s2"},
            {"trade_date": "2024-03-10", "source": "alert_site", "title": "inside_three", "summary": "s3"},
            {"trade_date": "2024-03-22", "source": "akshare_cls", "title": "outside_after", "summary": "y"},
        ]
    )
    digest_path = tmp_path / "digest.parquet"
    digest.to_parquet(digest_path, index=False)

    context = extract_drawdown_event_context(workspace, digest_path=digest_path)
    assert "2024-03-01 ~ 2024-03-10" in context, context
    assert "drawdown=" in context
    for inside in ["inside_one", "inside_two", "inside_three"]:
        assert inside in context, f"missing in-window event {inside}"
    for outside in ["outside_before", "outside_after"]:
        assert outside not in context, f"out-of-window event leaked: {outside}"

    # max_events caps the number of recalled events
    capped = extract_drawdown_event_context(workspace, digest_path=digest_path, max_events=1)
    assert "inside_one" in capped
    assert sum(t in capped for t in ["inside_one", "inside_two", "inside_three"]) == 1

    # missing digest path -> drawdown window text only
    only_window = extract_drawdown_event_context(workspace, digest_path=tmp_path / "missing.parquet")
    assert "2024-03-01 ~ 2024-03-10" in only_window
    assert "inside_one" not in only_window

    # missing ret.parquet -> empty string
    assert extract_drawdown_event_context(tmp_path / "empty_workspace") == ""


def test_process_results_backward_compatible() -> None:
    cur = pd.Series({"IC": 0.020123, M_ARR: 0.150000, M_MDD: -0.080000})
    sota = pd.Series({"IC": 0.015456, M_ARR: 0.120000, M_MDD: -0.070000})
    out = process_results(cur, sota)  # must not raise KeyError with legacy 3-metric results
    parts = out.split("; ")
    assert len(parts) == 3, out
    assert "IC of Current Result is 0.020123, of SOTA Result is 0.015456" in parts
    assert any(p.startswith(M_ARR) for p in parts)
    assert any(p.startswith(M_MDD) for p in parts)


class _FakeTask:
    def get_task_information(self):
        return "task-info"


class _FakeFactorTask:
    factor_name = "f_name"
    factor_description = "f_desc"
    factor_formulation = "f_formula"
    variables = ["$close"]
    factor_implementation = "True"

    def get_task_information_and_implementation_result(self):
        return self


class _FakeWorkspace:
    file_dict = {"model.py": "print('model')"}


class _FakeTrace:
    def __init__(self, sota_hypothesis=None, sota_experiment=None):
        self._sota = (sota_hypothesis, sota_experiment)

    def get_sota_hypothesis_and_experiment(self):
        return self._sota


class _FakeScen:
    def get_scenario_all_desc(self, *args, **kwargs):
        return "scenario desc"


GATE_PASS_SOTA = pd.Series({"IC": 0.02, M_ARR: 0.10, M_MDD: -0.10, M_IR: 1.0, M_TURNOVER: 0.2})
GATE_PASS_CUR = pd.Series({"IC": 0.03, M_ARR: 0.20, M_MDD: -0.11, M_IR: 1.5, M_TURNOVER: 0.2})
# ARR jumps but max drawdown worsens by 5pp -> reward hacking, gate must block
GATE_BLOCK_CUR = pd.Series({"IC": 0.03, M_ARR: 0.30, M_MDD: -0.15, M_IR: 1.5, M_TURNOVER: 0.2})


def _mock_api_backend(monkeypatch: pytest.MonkeyPatch, payload: dict) -> list[dict]:
    calls: list[dict] = []

    class _Backend:
        def build_messages_and_create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return json.dumps(payload)

    monkeypatch.setattr(feedback_mod, "APIBackend", _Backend)
    return calls


def _run_factor_feedback(monkeypatch, tmp_path: Path, llm_yes: bool, cur: pd.Series, sota: pd.Series):
    payload = {
        "Observations": "obs",
        "Feedback for Hypothesis": "eval",
        "New Hypothesis": "next hyp",
        "Reasoning": "why",
        "Replace Best Result": "yes" if llm_yes else "no",
    }
    calls = _mock_api_backend(monkeypatch, payload)
    exp = SimpleNamespace(
        hypothesis=SimpleNamespace(hypothesis="factor hypothesis", reason="factor reason"),
        sub_tasks=[_FakeFactorTask()],
        experiment_workspace=SimpleNamespace(workspace_path=tmp_path / "no_workspace"),
        based_experiments=[SimpleNamespace(result=sota)],
        result=cur,
    )
    fb = feedback_mod.QlibFactorExperiment2Feedback(scen=_FakeScen())
    out = fb.generate_feedback(exp, None)
    assert len(calls) == 1, f"expected 1 LLM call, got {len(calls)}"
    return out


def _run_model_feedback(monkeypatch, llm_yes: bool, cur: pd.Series, sota: pd.Series):
    payload = {
        "Observations": "obs",
        "Feedback for Hypothesis": "eval",
        "New Hypothesis": "next hyp",
        "Reasoning": "why",
        "Decision": "true" if llm_yes else "false",
    }
    calls = _mock_api_backend(monkeypatch, payload)
    exp = SimpleNamespace(
        hypothesis=SimpleNamespace(hypothesis="model hypothesis", reason="model reason"),
        sub_tasks=[_FakeTask()],
        sub_workspace_list=[_FakeWorkspace()],
        stdout="epoch 1",
        result=cur,
    )
    sota_exp = SimpleNamespace(
        result=sota,
        sub_tasks=[_FakeTask()],
        sub_workspace_list=[_FakeWorkspace()],
    )
    trace = _FakeTrace(SimpleNamespace(hypothesis="sota hypothesis", reason="sota reason"), sota_exp)
    fb = QlibModelExperiment2Feedback(scen=_FakeScen())
    out = fb.generate_feedback(exp, trace)
    assert len(calls) == 1, f"expected 1 LLM call, got {len(calls)}"
    return out


def test_model_feedback_single_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run_model_feedback(monkeypatch, True, GATE_PASS_CUR, GATE_PASS_SOTA)
    assert result.decision is True
    assert result.observations == "obs"
    assert result.new_hypothesis == "next hyp"
    assert "[SOTA Gate Blocked:" not in result.reason


@pytest.mark.parametrize("llm_yes,gate_ok", [(True, True), (True, False), (False, True), (False, False)])
def test_factor_branch_gate_combinations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, llm_yes: bool, gate_ok: bool
) -> None:
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)
    cur = GATE_PASS_CUR if gate_ok else GATE_BLOCK_CUR
    out = _run_factor_feedback(monkeypatch, tmp_path, llm_yes, cur, GATE_PASS_SOTA)
    assert out.decision is (llm_yes and gate_ok)
    if gate_ok:
        assert "[SOTA Gate Blocked:" not in out.reason
    else:
        assert "[SOTA Gate Blocked:" in out.reason
        assert "max_drawdown" in out.reason


@pytest.mark.parametrize("llm_yes,gate_ok", [(True, True), (True, False), (False, True), (False, False)])
def test_model_branch_gate_combinations(
    monkeypatch: pytest.MonkeyPatch, llm_yes: bool, gate_ok: bool
) -> None:
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)
    cur = GATE_PASS_CUR if gate_ok else GATE_BLOCK_CUR
    out = _run_model_feedback(monkeypatch, llm_yes, cur, GATE_PASS_SOTA)
    assert out.decision is (llm_yes and gate_ok)
    if gate_ok:
        assert "[SOTA Gate Blocked:" not in out.reason
    else:
        assert "[SOTA Gate Blocked:" in out.reason
        assert "max_drawdown" in out.reason


def test_sota_gate_fail_closed_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)

    # None / empty results -> always blocked
    assert evaluate_sota_gate(None, GATE_PASS_SOTA)[0] is False
    assert evaluate_sota_gate(pd.Series(dtype="float64"), GATE_PASS_SOTA) == (False, "missing_result")
    assert evaluate_sota_gate(GATE_PASS_CUR, None) == (False, "missing_result")
    assert evaluate_sota_gate(GATE_PASS_CUR, pd.Series(dtype="float64")) == (False, "missing_result")

    # missing required metric (max drawdown)
    p, m = evaluate_sota_gate(GATE_PASS_CUR.drop(M_MDD), GATE_PASS_SOTA)
    assert p is False and "max_drawdown" in m
    # NaN max drawdown
    nan_mdd = GATE_PASS_CUR.copy()
    nan_mdd[M_MDD] = np.nan
    p, m = evaluate_sota_gate(nan_mdd, GATE_PASS_SOTA)
    assert p is False and "max_drawdown_non_finite" in m
    # +inf / -inf on required or core metrics
    inf_ic = GATE_PASS_CUR.copy()
    inf_ic["IC"] = np.inf
    p, m = evaluate_sota_gate(inf_ic, GATE_PASS_SOTA)
    assert p is False and "ic_non_finite" in m
    ninf_ir = GATE_PASS_CUR.copy()
    ninf_ir[M_IR] = -np.inf
    p, m = evaluate_sota_gate(ninf_ir, GATE_PASS_SOTA)
    assert p is False and "information_ratio_non_finite" in m
    # illegal positive drawdown
    pos_mdd = GATE_PASS_CUR.copy()
    pos_mdd[M_MDD] = 0.05
    p, m = evaluate_sota_gate(pos_mdd, GATE_PASS_SOTA)
    assert p is False and "max_drawdown_positive" in m
    # missing IC
    p, m = evaluate_sota_gate(GATE_PASS_CUR.drop("IC"), GATE_PASS_SOTA)
    assert p is False and "ic_missing" in m
    # IC below floor
    low_ic = GATE_PASS_CUR.copy()
    low_ic["IC"] = 0.005
    p, m = evaluate_sota_gate(low_ic, GATE_PASS_SOTA)
    assert p is False and "ic_too_low" in m

    # tolerance boundary: exactly 0.02 worse passes; 0.0201 worse blocked
    sota_mdd = pd.Series({"IC": 0.02, M_MDD: -0.10, M_IR: 1.0})
    exact = pd.Series({"IC": 0.03, M_MDD: -0.12, M_IR: 1.5})
    assert evaluate_sota_gate(exact, sota_mdd)[0] is True
    worse = pd.Series({"IC": 0.03, M_MDD: -0.1201, M_IR: 1.5})
    p, m = evaluate_sota_gate(worse, sota_mdd)
    assert p is False and "max_drawdown_worsened" in m

    # IR present on only one side -> blocked (fail closed)
    only_cur_ir = pd.Series({"IC": 0.03, M_MDD: -0.10, M_IR: 1.5})
    p, m = evaluate_sota_gate(only_cur_ir, sota_mdd.drop(M_IR))
    assert p is False and "information_ratio_missing" in m

    # legacy 3-metric degradation path (no IR on either side)
    legacy_sota = pd.Series({"IC": 0.02, M_ARR: 0.10, M_MDD: -0.10})
    legacy_win = pd.Series({"IC": 0.03, M_ARR: 0.20, M_MDD: -0.10})
    legacy_lose = pd.Series({"IC": 0.03, M_ARR: 0.05, M_MDD: -0.10})
    assert evaluate_sota_gate(legacy_win, legacy_sota)[0] is True
    p, m = evaluate_sota_gate(legacy_lose, legacy_sota)
    assert p is False and "legacy_annualized_return_not_improved" in m
    p, m = evaluate_sota_gate(pd.Series({"IC": 0.03, M_MDD: -0.10}), legacy_sota.drop(M_ARR))
    assert p is False and "legacy_annualized_return_missing" in m

    # turnover boundaries: NaN / negative / above cap blocked
    for bad in [np.nan, -0.01, 0.5001]:
        cur_t = GATE_PASS_CUR.copy()
        cur_t[M_TURNOVER] = bad
        p, m = evaluate_sota_gate(cur_t, GATE_PASS_SOTA)
        assert p is False and "turnover" in m, (bad, m)
    at_cap = GATE_PASS_CUR.copy()
    at_cap[M_TURNOVER] = 0.50
    assert evaluate_sota_gate(at_cap, GATE_PASS_SOTA)[0] is True


def test_dedup_abs_corr_daily_flip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Day1 corr +0.90, Day2 corr -0.90: signed mean is 0.0, |corr| mean is 0.90 -> must block."""
    monkeypatch.delenv("QLIB_FACTOR_DEDUP_THRESHOLD", raising=False)
    monkeypatch.setattr(pd.DataFrame, "parallel_apply", pd.DataFrame.apply, raising=False)

    n_inst = 60
    rng = np.random.default_rng(7)
    x = rng.normal(size=n_inst)
    z = rng.normal(size=n_inst)
    z = z - (z.dot(x) / x.dot(x)) * x
    x_n = x / np.linalg.norm(x)
    z_n = z / np.linalg.norm(z)
    y_pos = 0.90 * x_n + np.sqrt(1 - 0.81) * z_n
    y_neg = -0.90 * x_n + np.sqrt(1 - 0.81) * z_n

    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    instruments = [f"S{i:04d}" for i in range(n_inst)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    sota = pd.DataFrame({"sota_0": np.concatenate([x_n, x_n])}, index=index)
    new = pd.DataFrame({"g_flip": np.concatenate([y_pos, y_neg])}, index=index)

    signed_mean = (sota.iloc[:, 0].corr(new.iloc[:, 0]))
    assert abs(signed_mean) < 0.05  # signed correlation nearly cancels out

    runner = object.__new__(QlibFactorRunner)
    kept = runner.deduplicate_new_factors(sota, new)
    assert list(kept.columns) == [], f"flipping-correlation factor leaked through: {list(kept.columns)}"


def _write_ret(ws: Path, dates, vals) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    excess = pd.Series(vals, index=dates, dtype="float64")
    ret = pd.DataFrame({"return": excess, "bench": 0.0, "cost": 0.0}, index=dates)
    ret.index.name = "datetime"
    ret.to_parquet(ws / "ret.parquet")


def test_drawdown_cumsum_matches_risk_analysis(tmp_path: Path) -> None:
    vals = [0.2, -0.15, 0.02, 0.12, -0.12, 0.12, -0.12, 0.02, 0.12, -0.08, -0.03, -0.08]
    dates = pd.bdate_range("2024-03-01", periods=len(vals))
    ws = tmp_path / "ws_sum"
    _write_ret(ws, dates, vals)
    excess_values = pd.Series(vals, index=dates)

    context = extract_drawdown_event_context(ws, digest_path=tmp_path / "missing.parquet")

    cum = excess_values.cumsum()
    dd = cum - cum.cummax()
    dd_end_ts = dd.idxmin()
    dd_start_ts = cum.loc[:dd_end_ts].idxmax()
    expected_start = dd_start_ts.strftime("%Y-%m-%d")
    expected_end = dd_end_ts.strftime("%Y-%m-%d")
    expected_mdd = float(dd.min())

    assert f"{expected_start} ~ {expected_end}" in context, context
    assert f"drawdown={expected_mdd:.4f}" in context, context

    # cumprod convention picks a DIFFERENT peak date for this series -> must not match
    prod = (1 + excess_values).cumprod()
    prod_dd = prod / prod.cummax() - 1
    prod_end_ts = prod_dd.idxmin()
    prod_start = prod.loc[:prod_end_ts].idxmax().strftime("%Y-%m-%d")
    assert prod_start != expected_start
    assert f"{prod_start} ~ {expected_end}" not in context

    # cross-check against qlib risk_analysis(mode="sum") when qlib is importable
    try:
        from qlib.contrib.evaluate import risk_analysis
    except Exception:
        risk_analysis = None
    if risk_analysis is not None:
        ra = risk_analysis(excess_values, mode="sum")
        assert float(ra.loc["max_drawdown"].iloc[0]) == pytest.approx(expected_mdd, rel=1e-12)


def test_drawdown_date_robustness(tmp_path: Path) -> None:
    # ---- unordered index -> same window as sorted ----
    dates = pd.date_range("2024-03-01", periods=6, freq="D")
    vals = [0.01, 0.01, -0.02, -0.02, -0.02, 0.05]
    ws_sorted = tmp_path / "ws_sorted"
    _write_ret(ws_sorted, dates, vals)
    ref = extract_drawdown_event_context(ws_sorted, digest_path=tmp_path / "none.parquet")
    # sum-mode: cum → 0.01, 0.02, 0.00, -0.02, -0.04, 0.01 → peak 03-02, trough 03-05
    assert "2024-03-02 ~ 2024-03-05" in ref, ref

    ws_shuffled = tmp_path / "ws_shuffled"
    ws_shuffled.mkdir()
    shuffled = pd.read_parquet(ws_sorted / "ret.parquet").sample(frac=1.0, random_state=0)
    shuffled.to_parquet(ws_shuffled / "ret.parquet")
    assert extract_drawdown_event_context(ws_shuffled, digest_path=tmp_path / "none.parquet") == ref

    # ---- invalid date string index -> graceful "" ----
    ws_bad = tmp_path / "ws_bad"
    ws_bad.mkdir()
    bad = pd.DataFrame({"return": [0.01, -0.02], "bench": [0.0, 0.0], "cost": [0.0, 0.0]}, index=["not-a-date", "2024-03-02"])
    bad.to_parquet(ws_bad / "ret.parquet")
    assert extract_drawdown_event_context(ws_bad, digest_path=tmp_path / "none.parquet") == ""

    # ---- duplicate dates -> graceful "" ----
    ws_dup = tmp_path / "ws_dup"
    ws_dup.mkdir()
    dup = pd.DataFrame(
        {"return": [0.01, -0.02], "bench": [0.0, 0.0], "cost": [0.0, 0.0]},
        index=pd.DatetimeIndex(["2024-03-01", "2024-03-01"]),
    )
    dup.to_parquet(ws_dup / "ret.parquet")
    assert extract_drawdown_event_context(ws_dup, digest_path=tmp_path / "none.parquet") == ""

    # ---- NaN / inf returns -> graceful "" ----
    ws_nan = tmp_path / "ws_nan"
    ws_nan.mkdir()
    nan_ret = pd.DataFrame(
        {"return": [0.01, np.nan, -0.02], "bench": [0.0] * 3, "cost": [0.0] * 3},
        index=pd.date_range("2024-03-01", periods=3),
    )
    nan_ret.to_parquet(ws_nan / "ret.parquet")
    assert extract_drawdown_event_context(ws_nan, digest_path=tmp_path / "none.parquet") == ""

    # ---- UTC tz index crossing midnight -> Shanghai dates + digest UTC dates ----
    utc_index = pd.to_datetime(
        [
            "2024-02-28T18:00:00Z",  # -> 2024-02-29
            "2024-02-29T18:00:00Z",  # -> 2024-03-01
            "2024-03-01T18:00:00Z",  # -> 2024-03-02
            "2024-03-02T18:00:00Z",  # -> 2024-03-03
            "2024-03-03T18:00:00Z",  # -> 2024-03-04
            "2024-03-04T18:00:00Z",  # -> 2024-03-05
        ]
    )
    assert utc_index.tz is not None
    ws_utc = tmp_path / "ws_utc"
    _write_ret(ws_utc, utc_index, vals)
    digest = pd.DataFrame(
        [
            {"trade_date": "2024-02-29T18:00:00Z", "source": "s", "title": "utc_inside_one", "summary": "a"},   # -> 03-01
            {"trade_date": "2024-03-01T18:00:00Z", "source": "s", "title": "utc_inside_two", "summary": "b"},   # -> 03-02
            {"trade_date": "2024-03-04T18:00:00Z", "source": "s", "title": "utc_outside", "summary": "c"},      # -> 03-05
            {"trade_date": "not-a-date", "source": "s", "title": "invalid_date", "summary": "d"},
        ]
    )
    digest_path = tmp_path / "digest_utc.parquet"
    digest.to_parquet(digest_path, index=False)
    ctx = extract_drawdown_event_context(ws_utc, digest_path=digest_path)
    assert "2024-03-01 ~ 2024-03-04" in ctx, ctx
    assert "utc_inside_one" in ctx and "utc_inside_two" in ctx
    assert "utc_outside" not in ctx
    assert "invalid_date" not in ctx


def test_n_drop_zero_template_rendering() -> None:
    from jinja2 import Environment

    tpl_dir = REPO_ROOT / "rdagent/scenarios/qlib/experiment/factor_template"
    conf_files = [
        "conf_baseline.yaml",
        "conf_combined_factors.yaml",
        "conf_combined_factors_sota_model.yaml",
    ]

    def _render(name: str, **ctx) -> str:
        tpl = Environment().from_string((tpl_dir / name).read_text(encoding="utf-8"))
        return tpl.render(**ctx)

    for name in conf_files:
        # explicit string "0" and int 0 must both survive (n_drop=0 is legal)
        for zero in ("0", 0):
            out = _render(name, n_drop=zero, topk="10")
            assert "n_drop: 0\n" in out, f"{name} dropped n_drop=0 ({zero!r})"
            assert "topk: 10\n" in out, f"{name} dropped topk=10"
        # undefined and empty string fall back to defaults
        for missing in ({}, {"n_drop": "", "topk": ""}):
            out = _render(name, **missing)
            assert "n_drop: 5\n" in out, f"{name} default n_drop broken"
            assert "topk: 50\n" in out, f"{name} default topk broken"
        out = _render(name, n_drop=0)
        assert "topk: 50\n" in out
        assert "n_drop: 0\n" in out


def _valid_factor_json() -> dict:
    return {
        "Observations": "obs",
        "Feedback for Hypothesis": "eval",
        "New Hypothesis": "next hyp",
        "Reasoning": "why",
        "Replace Best Result": "no",
    }


def test_feedback_json_rejects_thinking_tag_corruption() -> None:
    """Reproduce the real incident: thinking chain with a corrupted 4-key draft +
    <｜end▁of▁thinking｜> + broken tail must raise (never accept the dirty draft)."""
    draft = {
        "Observations": "draft obs",
        "Feedback for Hypothesis": "draft eval",
        "New Hypothesis": "draft hyp",
        ") implied price level vs. close: IMPLIED_PX_GAP_20D = mean_20(...)": "tail",
    }
    raw = (
        "Let me draft the answer. "
        + json.dumps(draft)
        + "\nNote: I should keep the JSON clean. Output.<｜end▁of▁thinking｜>"
        + '{"  :\n\n\n"Observations: , : : "}'
    )
    with pytest.raises(ValueError):
        parse_and_validate_feedback_json(raw, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)

    # even a syntactically-valid 5-key object inside the thinking chain must NOT be trusted
    thinking_only = json.dumps(_valid_factor_json()) + "\n</think>\n{broken json"
    with pytest.raises(ValueError):
        parse_and_validate_feedback_json(thinking_only, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)

    # missing keys / empty text / bad bool intent are also rejected
    incomplete = json.dumps({"Observations": "o", "Feedback for Hypothesis": "e", "New Hypothesis": "n"})
    with pytest.raises(ValueError, match="missing required keys"):
        parse_and_validate_feedback_json(incomplete, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)
    bad_bool = json.dumps(dict(_valid_factor_json(), **{"Replace Best Result": "maybe"}))
    with pytest.raises(ValueError, match="boolean intent"):
        parse_and_validate_feedback_json(bad_bool, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)
    empty_text = json.dumps(dict(_valid_factor_json(), Observations="   "))
    with pytest.raises(ValueError, match="non-empty string"):
        parse_and_validate_feedback_json(empty_text, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)


def test_feedback_json_accepts_clean_after_thinking_tag() -> None:
    clean = json.dumps(_valid_factor_json())
    thinking_prefix = "Lots of reasoning... draft: " + json.dumps({"Observations": "dirty draft"}) + "\n"
    raw = thinking_prefix + "<｜end▁of▁thinking｜>\n" + clean
    parsed = parse_and_validate_feedback_json(raw, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)
    assert parsed["Observations"] == "obs"
    assert parsed["Replace Best Result"] == "no"

    # same for a </think> marker with a fenced json block
    raw_fenced = thinking_prefix + "</think>\n```json\n" + clean + "\n```"
    parsed_fenced = parse_and_validate_feedback_json(raw_fenced, FACTOR_FEEDBACK_REQUIRED_KEYS, FACTOR_FEEDBACK_BOOL_KEY)
    assert parsed_fenced == json.loads(clean)


def test_feedback_llm_retries_on_missing_keys_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = json.dumps({"Observations": "o", "Feedback for Hypothesis": "e", "New Hypothesis": "n"})
    good = json.dumps(dict(_valid_factor_json(), **{"Replace Best Result": "yes"}))
    responses = [bad, good]
    calls: list[dict] = []

    class _Backend:
        def build_messages_and_create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return responses[len(calls) - 1]

    monkeypatch.setattr(feedback_mod, "APIBackend", _Backend)

    out = _call_feedback_llm_with_validation(
        system_prompt="sys", user_prompt="user", required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS, bool_key=FACTOR_FEEDBACK_BOOL_KEY
    )
    assert len(calls) == 2, f"expected 2 LLM calls (1 retry), got {len(calls)}"
    assert out["Reasoning"] == "why"
    assert out["Replace Best Result"] == "yes"
    # retry prompt carries the correction instruction
    assert "CORRECTION REQUIRED" in calls[1]["user_prompt"]
    assert "CORRECTION REQUIRED" not in calls[0]["user_prompt"]


def test_feedback_llm_fail_fast_after_retry_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = 'draft thinking <｜end▁of▁thinking｜>{"  :\n\n\n"Observations: , : : "}'
    calls: list[dict] = []

    class _Backend:
        def build_messages_and_create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return broken

    monkeypatch.setattr(feedback_mod, "APIBackend", _Backend)

    with pytest.raises(ValueError):
        _call_feedback_llm_with_validation(
            system_prompt="sys", user_prompt="user", required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS,
            bool_key=FACTOR_FEEDBACK_BOOL_KEY, max_retries=2,
        )
    assert len(calls) == 3, f"expected 3 LLM calls (1 + max_retries=2), got {len(calls)}"


class _RealChainBackend(APIBackend):
    """Concrete APIBackend reusing the REAL base.py chat-completion chain.

    Only the innermost `_create_chat_completion_inner_function` is stubbed so the whole
    `build_messages_and_create_chat_completion -> _try_create_chat_completion_or_embedding
    -> _create_chat_completion_auto_continue` path is exercised.
    """

    def __init__(self, responses: list[str], call_log: list[str]):
        super().__init__(
            use_chat_cache=False,
            dump_chat_cache=False,
            use_embedding_cache=False,
            dump_embedding_cache=False,
        )
        self._responses = list(responses)
        self._call_log = call_log

    def _create_chat_completion_inner_function(self, *args, **kwargs):
        idx = min(len(self._call_log), len(self._responses) - 1)
        self._call_log.append(self._responses[idx])
        return self._responses[idx], "stop"

    def _create_embedding_inner_function(self, input_content_list):  # pragma: no cover - unused
        return [[0.0] for _ in input_content_list]

    def supports_response_schema(self):
        return False

    def _calculate_token_from_messages(self, messages):
        return 1


def test_real_backend_chain_does_not_extract_thinking_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    draft_then_broken = (
        '{"Observations":"draft","Feedback for Hypothesis":"d","New Hypothesis":"d",'
        '"Reasoning":"d","Replace Best Result":"yes"}'
        '<｜end▁of▁thinking｜>{"broken":'
    )
    clean_after_thinking = (
        "thought...<｜end▁of▁thinking｜>"
        '{"Observations":"ok","Feedback for Hypothesis":"ok","New Hypothesis":"ok",'
        '"Reasoning":"ok","Replace Best Result":"no"}'
    )
    call_log: list[str] = []
    monkeypatch.setattr(
        feedback_mod, "APIBackend", lambda: _RealChainBackend([draft_then_broken, clean_after_thinking], call_log)
    )
    monkeypatch.setattr(backend_base.logger, "log_object", lambda *a, **k: None)

    out = _call_feedback_llm_with_validation(
        system_prompt="sys",
        user_prompt="user",
        required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS,
        bool_key=FACTOR_FEEDBACK_BOOL_KEY,
    )
    # the valid 5-key object hidden in the thinking chain must NOT be extracted by base.py
    assert out["Observations"] == "ok"
    assert out["Replace Best Result"] == "no"
    assert len(call_log) == 2, f"inner function must be called exactly twice, got {len(call_log)}"


def test_real_backend_chain_enforces_exact_retry_budget_on_malformed_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_log: list[str] = []
    monkeypatch.setattr(feedback_mod, "APIBackend", lambda: _RealChainBackend(["not a json"] * 10, call_log))
    monkeypatch.setattr(backend_base.logger, "log_object", lambda *a, **k: None)

    with pytest.raises(ValueError):
        _call_feedback_llm_with_validation(
            system_prompt="sys",
            user_prompt="user",
            required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS,
            bool_key=FACTOR_FEEDBACK_BOOL_KEY,
            max_retries=2,
        )
    # 1 + max_retries == 3; base.py's internal max_retry=10 loop must not be triggered
    assert len(call_log) == 3, f"expected exactly 3 inner calls, got {len(call_log)}"
