"""Three-way benchmark tests: vanilla/ours toggles, 6-col slice, ALPHA158, dry-run, report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "modern_data"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_vanilla_6col_data as prep  # noqa: E402
import run_three_way_holdout as tw  # noqa: E402
import eval_locked_holdout as eh  # noqa: E402
from rdagent.scenarios.qlib.developer import feedback as feedback_mod  # noqa: E402
from rdagent.scenarios.qlib.developer.feedback import (  # noqa: E402
    M_IR,
    M_MDD,
    M_IC,
    M_ARR,
    M_TURNOVER,
    _call_feedback_llm_with_validation,
    extract_drawdown_event_context,
    FACTOR_FEEDBACK_REQUIRED_KEYS,
    FACTOR_FEEDBACK_BOOL_KEY,
)
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner  # noqa: E402

THREE_WAY_SCRIPT = SCRIPTS_DIR / "run_three_way_holdout.py"
TEN_COLS = [
    "$open", "$high", "$low", "$close", "$volume", "$factor",
    "$amount", "$turnover", "$retail_crowding", "$social_alert_score",
]
SIX_COLS = ["$open", "$high", "$low", "$close", "$volume", "$factor"]


def test_prepare_vanilla_6col_strips_extra_columns_and_no_digest(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    idx = pd.MultiIndex.from_product([dates, ["SH600000", "SZ000001"]], names=["datetime", "instrument"])
    df = pd.DataFrame(1.0, index=idx, columns=TEN_COLS)
    # full source
    src_full = tmp_path / "modern_factor_data"
    src_full.mkdir()
    df.to_hdf(src_full / "daily_pv.h5", key="data", mode="w")
    pd.DataFrame({"x": [1]}).to_parquet(src_full / "daily_event_digest.parquet")
    # debug source (subset)
    src_dbg = tmp_path / "modern_factor_data_debug"
    src_dbg.mkdir()
    df.iloc[:2].to_hdf(src_dbg / "daily_pv.h5", key="data", mode="w")

    out_full = tmp_path / "vanilla_6col_factor_data"
    out_dbg = tmp_path / "vanilla_6col_factor_data_debug"
    stats = prep.prepare_vanilla_6col(src_full, src_dbg, out_full, out_dbg)

    for out_dir, expected_rows in [(out_full, 6), (out_dbg, 2)]:
        out_df = pd.read_hdf(out_dir / "daily_pv.h5", key="data")
        assert list(out_df.columns) == SIX_COLS
        assert out_df.shape[0] == expected_rows
        assert not (out_dir / "daily_event_digest.parquet").exists()
        assert (out_dir / "README.md").exists()
        assert "daily_event_digest" not in (out_dir / "README.md").read_text(encoding="utf-8")
    full_df = pd.read_hdf(out_full / "daily_pv.h5", key="data")
    pd.testing.assert_index_equal(full_df.index, df.index)
    assert stats["full"]["shape"] == [6, 6]
    assert stats["full"]["columns"] == SIX_COLS


def _corr_frames(rs: dict[str, float], n_inst: int = 60):
    rng = np.random.default_rng(3)
    x = rng.normal(size=n_inst)
    z = rng.normal(size=n_inst)
    z = z - (z.dot(x) / x.dot(x)) * x
    x_n = x / np.linalg.norm(x)
    z_n = z / np.linalg.norm(z)
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    instruments = [f"S{i:04d}" for i in range(n_inst)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    sota = pd.DataFrame({"sota_0": np.concatenate([x_n, x_n])}, index=index)
    cols = {}
    for name, r in rs.items():
        y = r * x_n + np.sqrt(max(0.0, 1 - r**2)) * z_n
        cols[name] = np.concatenate([y, y])
    return sota, pd.DataFrame(cols, index=index)


def test_m3_env_toggles_switch_between_vanilla_and_ours(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for key in (
        "RDAGENT_DEDUP_USE_ABS", "RDAGENT_DEDUP_THRESHOLD", "QLIB_FACTOR_DEDUP_THRESHOLD",
        "RDAGENT_ENABLE_DRAWDOWN_ATTR", "RDAGENT_FEEDBACK_STRICT_SCHEMA",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(pd.DataFrame, "parallel_apply", pd.DataFrame.apply, raising=False)

    # ---- dedup: negative mirror factor ----
    sota, new = _corr_frames({"g_neg": -0.95})
    runner = object.__new__(QlibFactorRunner)
    ours_kept = runner.deduplicate_new_factors(sota, new)
    assert list(ours_kept.columns) == [], "Ours default must block the negative mirror factor"

    monkeypatch.setenv("RDAGENT_DEDUP_USE_ABS", "0")
    monkeypatch.setenv("RDAGENT_DEDUP_THRESHOLD", "0.99")
    vanilla_kept = runner.deduplicate_new_factors(sota, new)
    assert list(vanilla_kept.columns) == ["g_neg"], "vanilla signed-corr 0.99 must let -0.95 through"

    # invalid threshold falls back gracefully (default 0.75)
    monkeypatch.setenv("RDAGENT_DEDUP_USE_ABS", "1")
    monkeypatch.setenv("RDAGENT_DEDUP_THRESHOLD", "not-a-number")
    fallback_kept = runner.deduplicate_new_factors(sota, new)
    assert list(fallback_kept.columns) == []
    monkeypatch.delenv("RDAGENT_DEDUP_USE_ABS", raising=False)
    monkeypatch.delenv("RDAGENT_DEDUP_THRESHOLD", raising=False)

    # ---- drawdown attribution toggle ----
    ws = tmp_path / "ws"
    ws.mkdir()
    dates = pd.date_range("2024-03-01", periods=6, freq="D")
    excess = pd.Series([0.01, -0.03, -0.03, -0.03, 0.02, 0.02], index=dates)
    ret = pd.DataFrame({"return": excess, "bench": 0.0, "cost": 0.0}, index=dates)
    ret.index.name = "datetime"
    ret.to_parquet(ws / "ret.parquet")
    assert extract_drawdown_event_context(ws, digest_path=tmp_path / "missing.parquet") != ""
    monkeypatch.setenv("RDAGENT_ENABLE_DRAWDOWN_ATTR", "0")
    assert extract_drawdown_event_context(ws, digest_path=tmp_path / "missing.parquet") == ""
    monkeypatch.delenv("RDAGENT_ENABLE_DRAWDOWN_ATTR", raising=False)

    # ---- strict schema toggle ----
    calls: list[dict] = []

    class _LenientBackend:
        def build_messages_and_create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            if kwargs.get("json_mode") is True:
                return json.dumps({"Observations": "only-obs"})
            return json.dumps({"Observations": "only-obs"})

    monkeypatch.setattr(feedback_mod, "APIBackend", _LenientBackend)

    # Ours default (strict): malformed JSON -> retries then ValueError
    with pytest.raises(ValueError):
        _call_feedback_llm_with_validation(
            system_prompt="s", user_prompt="u",
            required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS, bool_key=FACTOR_FEEDBACK_BOOL_KEY,
            max_retries=0,
        )

    # Vanilla (strict off): json_mode=True + lenient defaults
    calls.clear()
    monkeypatch.setenv("RDAGENT_FEEDBACK_STRICT_SCHEMA", "0")
    out = _call_feedback_llm_with_validation(
        system_prompt="s", user_prompt="u",
        required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS, bool_key=FACTOR_FEEDBACK_BOOL_KEY,
    )
    assert len(calls) == 1
    assert calls[0].get("json_mode") is True
    assert out["Observations"] == "only-obs"
    assert out["Reasoning"] == "No reasoning provided"
    assert out["Replace Best Result"] == "no"
    assert out["New Hypothesis"] == "No new hypothesis provided"


def test_alpha158_config_uses_full_default_features_and_isolated_mlflow(tmp_path: Path) -> None:
    args = tw._parse_args(
        ["--vanilla-parquet", "x", "--ours-parquet", "y", "--output-dir", str(tmp_path)]
    )
    ws_alpha20 = tmp_path / "ws_alpha20"
    ws_alpha158 = tmp_path / "ws_alpha158"
    env_alpha20 = eh.build_holdout_env(args, is_sota=False, workspace_dir=ws_alpha20)
    env_alpha158 = eh.build_holdout_env(args, is_sota=False, workspace_dir=ws_alpha158)
    assert env_alpha20["MLFLOW_TRACKING_URI"] != env_alpha158["MLFLOW_TRACKING_URI"]

    conf_path = tw.prepare_alpha158_workspace(ws_alpha158, env_alpha158)
    text = conf_path.read_text(encoding="utf-8")
    # ALPHA20 expression no longer injected as a `feature:` override
    assert "Resi($close, 5)/$close" not in text
    assert (ws_alpha158 / "read_exp_res.py").exists()

    conf = yaml.safe_load(text)
    cfg = conf["task"]["dataset"]["kwargs"]["handler"]["kwargs"]
    alpha158_cfg = cfg["data_loader"]["kwargs"]["dataloader_l"][0]["kwargs"]["config"]
    assert "label" in alpha158_cfg
    assert "feature" not in alpha158_cfg, "ALPHA158 arm must use the default full 158 features"
    # isolated mlflow URI points to its own workspace
    uri = env_alpha158["MLFLOW_TRACKING_URI"]
    assert uri.endswith(f"{ws_alpha158.name}/mlruns")
    assert (ws_alpha158 / "conf.yaml").exists()


def test_three_way_dry_run_validates_all_four_arms(tmp_path: Path) -> None:
    days = list(pd.bdate_range("2025-07-01", periods=6))
    instruments = ["SH600000", "SZ000001"]
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in days) + "\n", encoding="utf-8"
    )
    (provider / "instruments" / "csi300.txt").write_text(
        "\n".join(f"{c}\t2025-07-01\t2025-12-31" for c in instruments) + "\n", encoding="utf-8"
    )
    idx = pd.MultiIndex.from_product([days, instruments], names=["datetime", "instrument"])
    cols = pd.MultiIndex.from_tuples([("feature", "F_A")])
    sota_df = pd.DataFrame(1.0, index=idx, columns=cols)

    parquets = {}
    for name in ("vanilla", "ours"):
        d = tmp_path / name
        d.mkdir()
        p = d / "combined_factors_df.parquet"
        sota_df.to_parquet(p)
        (d / "sota_provenance.json").write_text(
            json.dumps({"pit_verified": True, "fit_end_time": "2023-12-31"}), encoding="utf-8"
        )
        parquets[name] = p

    out_dir = tmp_path / "report"
    proc = subprocess.run(
        [
            sys.executable, str(THREE_WAY_SCRIPT),
            "--dry-run",
            "--vanilla-parquet", str(parquets["vanilla"]),
            "--ours-parquet", str(parquets["ours"]),
            "--provider-uri", str(provider),
            "--output-dir", str(out_dir),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out_dir / "dry_run_summary.json").read_text(encoding="utf-8"))
    assert set(summary["workspaces"].keys()) == set(tw.ARMS)
    uris = list(summary["mlflow_tracking_uris"].values())
    assert len(set(uris)) == 4, f"mlflow URIs not isolated: {uris}"
    for arm in tw.ARMS:
        ws = Path(summary["workspaces"][arm])
        assert ws.is_dir()
        assert (ws / "conf.yaml").exists()
        assert (ws / "read_exp_res.py").exists()
    assert (out_dir / "workspace_vanilla_rd_agent" / "combined_factors_df.parquet").exists()
    assert (out_dir / "workspace_ours_modern_agent" / "combined_factors_df.parquet").exists()
    assert not (out_dir / "workspace_static_alpha20" / "combined_factors_df.parquet").exists()


def test_three_way_report_and_decay_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RDAGENT_ENABLE_SOTA_GATE", raising=False)
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)

    def arm(ic, icir, ric, ricir, arr, ir, mdd, turn):
        return {
            "IC": ic, "ICIR": icir, "Rank IC": ric, "Rank ICIR": ricir,
            M_ARR: arr, M_IR: ir, M_MDD: mdd, M_TURNOVER: turn,
        }

    arms = {
        "Static_ALPHA20": arm(0.02, 0.2, 0.021, 0.21, 0.10, 1.0, -0.10, 0.2),
        "Static_ALPHA158": arm(0.025, 0.25, 0.026, 0.26, 0.12, 1.1, -0.11, 0.25),
        "Vanilla_RD_Agent": arm(0.022, 0.21, 0.022, 0.22, 0.20, 0.9, -0.15, 0.60),
        "Ours_Modern_Agent": arm(0.03, 0.3, 0.031, 0.31, 0.20, 1.5, -0.11, 0.30),
    }
    loop_stats = {
        "Vanilla_RD_Agent": {
            "n_loops": 5, "n_promotions": 4, "gate_blocked_count": 0,
            "silent_default_count": 3, "max_test_ir": 1.8,
        },
        "Ours_Modern_Agent": {
            "n_loops": 5, "n_promotions": 2, "gate_blocked_count": 2,
            "silent_default_count": 0, "max_test_ir": 1.5,
        },
    }
    meta = {
        "holdout_start": "2025-07-01", "holdout_end": "2026-12-24",
        "requested_holdout_end": "2026-12-24", "effective_holdout_end": "2026-12-24",
        "provider_uri": "~/.qlib/qlib_data/cn_data_modern", "topk": 50, "n_drop": 5,
    }
    md, summary = tw.build_three_way_report(arms, meta, loop_stats)

    # main table with 4 arms
    assert "| Metric | Static_ALPHA20 | Static_ALPHA158 | Vanilla_RD_Agent | Ours_Modern_Agent |" in md
    assert "| IC | 0.020000 | 0.025000 | 0.022000 | 0.030000 |" in md
    # gate verdicts: Ours passes vs both baselines; Vanilla (higher turnover + worse MDD) blocked
    assert summary["gates"]["Ours_Modern_Agent_vs_Static_ALPHA20"]["passed"] is True
    assert summary["gates"]["Ours_Modern_Agent_vs_Static_ALPHA158"]["passed"] is True
    assert summary["gates"]["Vanilla_RD_Agent_vs_Static_ALPHA20"]["passed"] is False
    assert "max_drawdown" in summary["gates"]["Vanilla_RD_Agent_vs_Static_ALPHA20"]["reason"]
    assert "**BLOCKED**" in md and "**PASSED**" in md
    # decay table: retention = holdout_ir / test_ir
    decay = {row["arm"]: row for row in summary["decay"]}
    assert decay["Vanilla_RD_Agent"]["ir_retention"] == pytest.approx(0.9 / 1.8)
    assert decay["Ours_Modern_Agent"]["ir_retention"] == pytest.approx(1.5 / 1.5)
    assert "50.00%" in md
    assert "100.00%" in md
    assert "Gate blocks" in md and "Silent default fallbacks" in md
    assert "Survivorship bias" in md


class _FakeFactorTask:
    factor_name = "f_name"
    factor_description = "f_desc"
    factor_formulation = "f_formula"
    variables = ["$close"]
    factor_implementation = "True"

    def get_task_information_and_implementation_result(self):
        return self


class _FakeScen:
    def get_scenario_all_desc(self, *args, **kwargs):
        return "scenario desc"


def _run_factor_feedback_capture(monkeypatch, tmp_path, prompt_mode: str | None):
    from types import SimpleNamespace

    calls: list[dict] = []

    class _Backend:
        def build_messages_and_create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return json.dumps({
                "Observations": "obs",
                "Feedback for Hypothesis": "eval",
                "New Hypothesis": "next hyp",
                "Reasoning": "why",
                "Replace Best Result": "no",
            })

    monkeypatch.setattr(feedback_mod, "APIBackend", _Backend)
    if prompt_mode is None:
        monkeypatch.delenv("RDAGENT_FEEDBACK_PROMPT_MODE", raising=False)
    else:
        monkeypatch.setenv("RDAGENT_FEEDBACK_PROMPT_MODE", prompt_mode)
    monkeypatch.delenv("RDAGENT_FEEDBACK_STRICT_SCHEMA", raising=False)
    monkeypatch.delenv("RDAGENT_ENABLE_DRAWDOWN_ATTR", raising=False)
    monkeypatch.delenv("RDAGENT_ENABLE_SOTA_GATE", raising=False)
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)

    sota = pd.Series({M_IC: 0.02, M_ARR: 0.10, M_MDD: -0.10, M_IR: 1.0, M_TURNOVER: 0.2})
    cur = pd.Series({M_IC: 0.03, M_ARR: 0.20, M_MDD: -0.11, M_IR: 1.5, M_TURNOVER: 0.2})
    exp = SimpleNamespace(
        hypothesis=SimpleNamespace(hypothesis="factor hypothesis", reason="factor reason"),
        sub_tasks=[_FakeFactorTask()],
        experiment_workspace=SimpleNamespace(workspace_path=tmp_path / "ws_none"),
        based_experiments=[SimpleNamespace(result=sota)],
        result=cur,
    )
    fb = feedback_mod.QlibFactorExperiment2Feedback(scen=_FakeScen())
    fb.generate_feedback(exp, None)
    assert len(calls) == 1
    return calls[0]["system_prompt"], calls[0]["user_prompt"]


def test_vanilla_prompt_mode_sends_original_prompt_without_m3_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ours_sys, ours_user = _run_factor_feedback_capture(monkeypatch, tmp_path, None)
    vanilla_sys, vanilla_user = _run_factor_feedback_capture(monkeypatch, tmp_path, "vanilla")

    # ours (default) keeps the M3 risk-adjusted rules
    assert "no worse than ~2 percentage points" in ours_sys
    assert "maximum-drawdown window" in ours_sys

    # vanilla removes the M3 hard-policy / attribution rules and restores the original rule
    for marker in ("no worse than ~2 percentage points", "maximum-drawdown window", "net-of-cost information ratio"):
        assert marker not in vanilla_sys, f"vanilla prompt leaked M3 rule: {marker}"
    assert "Any small improvement should be considered for inclusion as SOTA" in vanilla_sys
    assert "Any small improvement should be considered for inclusion as SOTA" not in ours_sys

    # same 5-key JSON output format in both modes
    for prompt in (ours_sys, vanilla_sys):
        for key in ("Observations", "Feedback for Hypothesis", "New Hypothesis", "Reasoning", "Replace Best Result"):
            assert f'"{key}"' in prompt
    # user prompt is identical across modes
    assert ours_user == vanilla_user


def test_four_arms_share_identical_preprocessing_in_dry_run(tmp_path: Path) -> None:
    days = list(pd.bdate_range("2025-07-01", periods=6))
    instruments = ["SH600000", "SZ000001"]
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in days) + "\n", encoding="utf-8"
    )
    (provider / "instruments" / "csi300.txt").write_text(
        "\n".join(f"{c}\t2025-07-01\t2025-12-31" for c in instruments) + "\n", encoding="utf-8"
    )
    idx = pd.MultiIndex.from_product([days, instruments], names=["datetime", "instrument"])
    sota_df = pd.DataFrame(1.0, index=idx, columns=pd.MultiIndex.from_tuples([("feature", "F_A")]))
    parquets = {}
    for name in ("vanilla", "ours"):
        d = tmp_path / name
        d.mkdir()
        p = d / "combined_factors_df.parquet"
        sota_df.to_parquet(p)
        (d / "sota_provenance.json").write_text(
            json.dumps({"pit_verified": True, "fit_end_time": "2023-12-31"}), encoding="utf-8"
        )
        parquets[name] = p

    out_dir = tmp_path / "report"
    proc = subprocess.run(
        [
            sys.executable, str(THREE_WAY_SCRIPT), "--dry-run",
            "--vanilla-parquet", str(parquets["vanilla"]),
            "--ours-parquet", str(parquets["ours"]),
            "--provider-uri", str(provider),
            "--output-dir", str(out_dir),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr

    handlers = {}
    for arm in tw.ARMS:
        conf = yaml.safe_load((out_dir / f"workspace_{arm.lower()}" / "conf.yaml").read_text(encoding="utf-8"))
        handlers[arm] = conf["task"]["dataset"]["kwargs"]["handler"]["kwargs"]

    ref = handlers["Static_ALPHA20"]
    ref_infer = [dict(x) for x in ref["infer_processors"]]
    ref_learn = [dict(x) for x in ref["learn_processors"]]
    assert [p["class"] for p in ref_infer] == ["RobustZScoreNorm", "Fillna"]
    assert [p["class"] for p in ref_learn] == ["DropnaLabel", "CSZScoreNorm"]
    for arm in tw.ARMS:
        assert [dict(x) for x in handlers[arm]["infer_processors"]] == ref_infer, f"{arm} infer mismatch"
        assert [dict(x) for x in handlers[arm]["learn_processors"]] == ref_learn, f"{arm} learn mismatch"
    fit_end = pd.Timestamp(str(ref_infer[0]["kwargs"]["fit_end_time"]))
    assert fit_end < pd.Timestamp("2025-07-01")


def test_three_way_report_shows_unverified_warning_for_vanilla_and_ours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RDAGENT_ENABLE_SOTA_GATE", raising=False)
    monkeypatch.delenv("QLIB_STRICT_SOTA_GATE", raising=False)

    def arm(ic, icir, ric, ricir, arr, ir, mdd, turn):
        return {
            "IC": ic, "ICIR": icir, "Rank IC": ric, "Rank ICIR": ricir,
            M_ARR: arr, M_IR: ir, M_MDD: mdd, M_TURNOVER: turn,
        }

    arms = {
        "Static_ALPHA20": arm(0.02, 0.2, 0.021, 0.21, 0.10, 1.0, -0.10, 0.2),
        "Static_ALPHA158": arm(0.025, 0.25, 0.026, 0.26, 0.12, 1.1, -0.11, 0.25),
        "Vanilla_RD_Agent": arm(0.022, 0.21, 0.022, 0.22, 0.20, 0.9, -0.15, 0.60),
        "Ours_Modern_Agent": arm(0.03, 0.3, 0.031, 0.31, 0.20, 1.5, -0.11, 0.30),
    }
    meta = {
        "holdout_start": "2025-07-01", "holdout_end": "2026-12-24",
        "provider_uri": "~/.qlib/qlib_data/cn_data_modern", "topk": 50, "n_drop": 5,
        "arm_provenance": {
            "Vanilla_RD_Agent": {
                "provenance_verified": False,
                "provenance_reason": "provenance_missing",
                "sha256": "v" * 64,
                "holdout_rows": 100,
                "n_columns": 5,
                "valid_row_ratio": 1.0,
                "date_coverage": 0.5,
                "instrument_coverage": 0.8,
            },
            "Ours_Modern_Agent": {
                "provenance_verified": True,
                "provenance_reason": "verified",
                "sha256": "o" * 64,
                "holdout_rows": 120,
                "n_columns": 8,
                "valid_row_ratio": 1.0,
                "date_coverage": 1.0,
                "instrument_coverage": 1.0,
            },
        },
    }
    md, summary = tw.build_three_way_report(arms, meta, None)

    assert "### Vanilla_RD_Agent provenance" in md
    assert "provenance_verified: **False** (`provenance_missing`)" in md
    assert "v" * 64 in md
    assert "WARNING" in md and "Vanilla_RD_Agent" in md.split("WARNING")[1]
    assert "### Ours_Modern_Agent provenance" in md
    assert "provenance_verified: **True** (`verified`)" in md
    assert "o" * 64 in md
    # only the unverified vanilla arm emits the warning block
    assert md.count("> **WARNING**") == 1
    assert "Protocol parity (preprocessing)" in md

    ap = summary["arm_provenance"]
    assert ap["Vanilla_RD_Agent"]["provenance_verified"] is False
    assert ap["Ours_Modern_Agent"]["provenance_verified"] is True
    assert ap["Vanilla_RD_Agent"]["sha256"] == "v" * 64
