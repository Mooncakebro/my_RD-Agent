"""Locked-holdout blind evaluation tests (synthetic data only, no real qlib data dirs)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "modern_data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_locked_holdout as hl  # noqa: E402
from rdagent.scenarios.qlib.developer.feedback import evaluate_sota_gate  # noqa: E402

SCRIPT_PATH = SCRIPTS_DIR / "eval_locked_holdout.py"


def _good_metrics() -> dict:
    return {
        "IC": 0.030,
        "ICIR": 0.25,
        "Rank IC": 0.032,
        "Rank ICIR": 0.27,
        "1day.excess_return_with_cost.annualized_return": 0.18,
        "1day.excess_return_with_cost.information_ratio": 1.40,
        "1day.excess_return_with_cost.max_drawdown": -0.12,
        "1day.turnover.mean": 0.25,
    }


def test_validate_holdout_split_rejects_overlap() -> None:
    # valid four-segment split
    hl.validate_holdout_split(
        "2018-01-01", "2022-12-31", "2023-01-01", "2023-12-31", "2025-07-01", "2026-12-24"
    )

    # valid_end >= holdout_start
    with pytest.raises(ValueError):
        hl.validate_holdout_split(
            "2018-01-01", "2022-12-31", "2023-01-01", "2025-07-01", "2025-07-01", "2026-12-24"
        )
    # train_end >= valid_start
    with pytest.raises(ValueError):
        hl.validate_holdout_split(
            "2018-01-01", "2023-06-01", "2023-01-01", "2023-12-31", "2025-07-01", "2026-12-24"
        )
    # holdout_start > holdout_end
    with pytest.raises(ValueError):
        hl.validate_holdout_split(
            "2018-01-01", "2022-12-31", "2023-01-01", "2023-12-31", "2026-12-24", "2025-07-01"
        )


def test_build_holdout_env_no_leakage_and_keeps_zero_ndrop() -> None:
    args = hl._parse_args([])
    env_base = hl.build_holdout_env(args, is_sota=False)
    env_sota = hl.build_holdout_env(args, is_sota=True)

    assert env_base["train_end"] < env_base["holdout_start"]
    assert env_base["valid_end"] < env_base["holdout_start"]
    assert env_base["holdout_start"] == env_base["test_start"]
    assert env_base["test_start"] == "2025-07-01" and env_base["test_end"] == "2026-12-24"
    assert env_base["MLFLOW_ALLOW_FILE_STORE"] == "true"
    assert env_base["qlib_provider_uri"] == args.provider_uri
    assert env_base["topk"] == "50" and env_base["n_drop"] == "5"
    assert env_sota["train_start"] == env_base["train_start"]
    assert env_sota["test_start"] == env_base["test_start"]

    # n_drop=0 must survive (strings through the template)
    args0 = hl._parse_args(["--n-drop", "0", "--topk", "10"])
    env0 = hl.build_holdout_env(args0, is_sota=False)
    assert env0["n_drop"] == "0" and env0["topk"] == "10"

    # invalid split is rejected at build time
    bad_args = hl._parse_args(["--valid-end", "2025-08-01"])
    with pytest.raises(ValueError):
        hl.build_holdout_env(bad_args, is_sota=False)


def test_comparison_report_and_gate_integration() -> None:
    meta = {
        "train_start": "2018-01-01",
        "train_end": "2022-12-31",
        "valid_start": "2023-01-01",
        "valid_end": "2023-12-31",
        "holdout_start": "2025-07-01",
        "holdout_end": "2026-12-24",
        "provider_uri": "~/.qlib/qlib_data/cn_data_modern",
        "topk": 50,
        "n_drop": 5,
    }
    baseline = _good_metrics()
    baseline["1day.excess_return_with_cost.information_ratio"] = 1.0
    baseline["1day.excess_return_with_cost.max_drawdown"] = -0.10
    baseline["1day.excess_return_with_cost.annualized_return"] = 0.12
    baseline["IC"] = 0.02

    good_sota = dict(baseline)
    good_sota["1day.excess_return_with_cost.information_ratio"] = 1.4
    good_sota["1day.excess_return_with_cost.annualized_return"] = 0.18
    good_sota["1day.excess_return_with_cost.max_drawdown"] = -0.11
    good_sota["IC"] = 0.03
    good_sota["1day.turnover.mean"] = 0.25

    md, summary = hl.build_comparison_report(baseline, good_sota, meta)
    assert "| Metric | Baseline (ALPHA20) | SOTA | Delta (SOTA - Baseline) |" in md
    assert "PASSED" in md
    assert "Survivorship bias" in md
    assert summary["gate"]["passed"] is True
    assert summary["gate"]["reason"] == "passed"
    assert summary["delta"]["IC"] == pytest.approx(0.01, rel=1e-12)
    assert summary["delta"]["1day.excess_return_with_cost.annualized_return"] == pytest.approx(0.06, rel=1e-12)
    assert summary["baseline"]["IC"] == 0.02 and summary["sota"]["IC"] == 0.03

    # reward-hacking style SOTA: ARR jumps but MDD worsens > 2pp + turnover too high
    bad_sota = dict(good_sota)
    bad_sota["1day.excess_return_with_cost.max_drawdown"] = -0.15
    bad_sota["1day.turnover.mean"] = 0.80
    md2, summary2 = hl.build_comparison_report(baseline, bad_sota, meta)
    assert summary2["gate"]["passed"] is False
    assert "BLOCKED" in md2
    exp_pass, exp_reason = evaluate_sota_gate(pd.Series(bad_sota), pd.Series(baseline))
    assert summary2["gate"]["passed"] == exp_pass is False
    assert summary2["gate"]["reason"] == exp_reason

    # baseline-only (no SOTA)
    md3, summary3 = hl.build_comparison_report(baseline, None, meta)
    assert summary3["sota"] is None
    assert summary3["gate"]["passed"] is False
    assert summary3["gate"]["reason"] == "sota_not_evaluated"
    assert "—" in md3


def test_dry_run_generates_isolated_configs(tmp_path: Path) -> None:
    # mock SOTA parquet (MultiIndex, ('feature', name))
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2025-07-01", periods=5), ["SH600000", "SZ000001"]],
        names=["datetime", "instrument"],
    )
    cols = pd.MultiIndex.from_tuples([("feature", "F_SYNTH_A"), ("feature", "F_SYNTH_B")])
    sota_parquet = tmp_path / "sota.parquet"
    pd.DataFrame(1.0, index=idx, columns=cols).to_parquet(sota_parquet)
    (tmp_path / "sota_provenance.json").write_text(
        json.dumps({"pit_verified": True, "fit_end_time": "2023-12-31"}), encoding="utf-8"
    )

    # tiny synthetic qlib provider layout (calendar + csi300 universe) so coverage checks pass
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-07-01", periods=5)) + "\n",
        encoding="utf-8",
    )
    (provider / "instruments" / "csi300.txt").write_text(
        "SH600000\t2025-07-01\t2025-07-07\nSZ000001\t2025-07-01\t2025-07-07\n", encoding="utf-8"
    )

    out_dir = tmp_path / "report"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--dry-run", "--sota-parquet", str(sota_parquet),
         "--provider-uri", str(provider), "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "qrun" not in proc.stderr.lower()
    summary_path = out_dir / "dry_run_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["meta"]["dry_run"] is True
    assert summary["meta"]["holdout_start"] == "2025-07-01"
    assert summary["meta"]["sota_parquet"] == str(sota_parquet)
    base_conf = Path(summary["workspaces"]["baseline"]) / "conf.yaml"
    sota_conf = Path(summary["workspaces"]["sota"]) / "conf.yaml"
    assert base_conf.exists() and sota_conf.exists()
    assert (base_conf.parent / "read_exp_res.py").exists()
    assert (sota_conf.parent / "combined_factors_df.parquet").exists()
    # rendered configs are valid YAML and carry the holdout window
    import yaml

    base_yaml = yaml.safe_load(base_conf.read_text(encoding="utf-8"))
    sota_yaml = yaml.safe_load(sota_conf.read_text(encoding="utf-8"))
    assert "combined_factors_df.parquet" not in base_conf.read_text(encoding="utf-8")
    assert "combined_factors_df.parquet" in sota_conf.read_text(encoding="utf-8")
    assert base_yaml["task"]["dataset"]["kwargs"]["segments"]["test"][0].isoformat() == "2025-07-01"
    assert sota_yaml["task"]["dataset"]["kwargs"]["segments"]["test"][0].isoformat() == "2025-07-01"
    assert "{{" not in base_conf.read_text(encoding="utf-8")
    assert "{{" not in sota_conf.read_text(encoding="utf-8")
    # isolated workspaces
    assert base_conf.parent != sota_conf.parent


def _make_sota_df(tmp_path: Path, name: str = "sota.parquet", dates=None, dup: bool = False, all_nan: bool = False):
    dates = dates or list(pd.bdate_range("2025-07-01", periods=5))
    idx = pd.MultiIndex.from_product(
        [dates, ["SH600000", "SZ000001"]], names=["datetime", "instrument"]
    )
    if dup:
        idx = idx.append(idx[:1])
    cols = pd.MultiIndex.from_tuples([("feature", "F_A")])
    vals = float("nan") if all_nan else 1.0
    df = pd.DataFrame(vals, index=idx, columns=cols)
    path = tmp_path / name
    df.to_parquet(path)
    return path


def test_mlflow_tracking_uri_isolated_overrides_external_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://global-shared:5000")
    args = hl._parse_args(["--output-dir", str(tmp_path)])
    wb = tmp_path / "workspace_baseline"
    ws = tmp_path / "workspace_sota"

    env_base = hl.build_holdout_env(args, is_sota=False, workspace_dir=wb)
    env_sota = hl.build_holdout_env(args, is_sota=True, workspace_dir=ws)

    b_uri = env_base["MLFLOW_TRACKING_URI"]
    s_uri = env_sota["MLFLOW_TRACKING_URI"]
    assert b_uri != "http://global-shared:5000" and s_uri != "http://global-shared:5000"
    assert b_uri.startswith("file://") and b_uri.endswith("/mlruns")
    assert s_uri.startswith("file://") and s_uri.endswith("/mlruns")
    assert b_uri != s_uri
    assert env_base["MLFLOW_ALLOW_FILE_STORE"] == "true"
    assert env_sota["MLFLOW_ALLOW_FILE_STORE"] == "true"

    # each path resolves to its own workspace and is independently creatable / writable
    from urllib.parse import urlparse

    b_path = Path(urlparse(b_uri).path)
    s_path = Path(urlparse(s_uri).path)
    assert b_path == (wb.resolve() / "mlruns")
    assert s_path == (ws.resolve() / "mlruns")
    for p, marker in [(b_path, "baseline"), (s_path, "sota")]:
        p.mkdir(parents=True, exist_ok=True)
        meta_file = p / "meta.yaml"
        meta_file.write_text(f"name: {marker}\n", encoding="utf-8")
        assert meta_file.read_text(encoding="utf-8") == f"name: {marker}\n"


def test_sota_parquet_rejects_missing_or_leaking_provenance_by_default(tmp_path: Path) -> None:
    path = _make_sota_df(tmp_path)

    # (a) no sota_provenance.json -> default Fail-Closed
    assert not (tmp_path / "sota_provenance.json").exists()
    with pytest.raises(ValueError, match="provenance"):
        hl.validate_sota_parquet(path, "2025-07-01", "2026-12-24")

    # (b) provenance present but fit_end_time >= holdout_start -> reject
    assert (tmp_path / "sota_provenance.json").write_text(
        json.dumps({"pit_verified": True, "fit_end_time": "2025-09-01"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="provenance"):
        hl.validate_sota_parquet(path, "2025-07-01", "2026-12-24")

    # (c) valid provenance -> passes and is marked verified
    (tmp_path / "sota_provenance.json").write_text(
        json.dumps({"pit_verified": True, "fit_end_time": "2023-12-31"}), encoding="utf-8"
    )
    ok = hl.validate_sota_parquet(path, "2025-07-01", "2026-12-24")
    assert ok["provenance_verified"] is True
    assert ok["provenance_reason"] == "verified"
    assert len(ok["sha256"]) == 64
    assert ok["n_columns"] == 1 and ok["holdout_rows"] == 10
    assert ok["min_date"] == "2025-07-01" and ok["max_date"] == "2025-07-07"

    # (d) missing provenance but explicit override -> passes with verified False
    (tmp_path / "sota_provenance.json").unlink()
    overridden = hl.validate_sota_parquet(
        path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True
    )
    assert overridden["provenance_verified"] is False
    assert overridden["provenance_reason"] == "provenance_missing"

    # invalid JSON provenance -> rejected by default, override marks unverified
    (tmp_path / "sota_provenance.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        hl.validate_sota_parquet(path, "2025-07-01", "2026-12-24")
    ov = hl.validate_sota_parquet(path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)
    assert ov["provenance_verified"] is False and "invalid_json" in ov["provenance_reason"]


def test_sota_parquet_rejects_bad_index_or_empty_holdout(tmp_path: Path) -> None:
    # duplicate index
    dup_path = _make_sota_df(tmp_path, name="dup.parquet", dup=True)
    with pytest.raises(ValueError, match="duplicate"):
        hl.validate_sota_parquet(dup_path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # wrong index names
    bad_cols = pd.MultiIndex.from_tuples([("feature", "F_A")])
    idx = pd.MultiIndex.from_product([pd.bdate_range("2025-07-01", periods=2), ["SH600000"]], names=["date", "code"])
    bad_idx_path = tmp_path / "bad_idx.parquet"
    pd.DataFrame(1.0, index=idx, columns=bad_cols).to_parquet(bad_idx_path)
    with pytest.raises(ValueError, match="index names"):
        hl.validate_sota_parquet(bad_idx_path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # flat (non-MultiIndex) index
    flat_path = tmp_path / "flat.parquet"
    pd.DataFrame({"F_A": [1.0, 2.0]}, index=pd.bdate_range("2025-07-01", periods=2)).to_parquet(flat_path)
    with pytest.raises(ValueError, match="MultiIndex"):
        hl.validate_sota_parquet(flat_path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # no rows inside holdout window
    empty_path = _make_sota_df(tmp_path, name="empty.parquet", dates=list(pd.bdate_range("2021-01-04", periods=5)))
    with pytest.raises(ValueError, match="no rows inside holdout"):
        hl.validate_sota_parquet(empty_path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # rows present but all NaN
    nan_path = _make_sota_df(tmp_path, name="nan.parquet", all_nan=True)
    with pytest.raises(ValueError, match="no valid"):
        hl.validate_sota_parquet(nan_path, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)


def _write_raw_parquet(path: Path, dt_values: list, insts: list) -> Path:
    """Write a parquet with raw (possibly dirty) object datetime values in the index."""
    str_dt = [str(v) for v in dt_values]
    idx = pd.MultiIndex.from_arrays(
        [pd.Index(str_dt, dtype=object), pd.Index(insts, dtype=object)],
        names=["datetime", "instrument"],
    )
    cols = pd.MultiIndex.from_tuples([("feature", "F_A")])
    pd.DataFrame(1.0, index=idx, columns=cols).to_parquet(path)
    return path


def test_sota_parquet_rejects_partial_invalid_or_mixed_tz_datetime(tmp_path: Path) -> None:
    # (a) one invalid string among valid rows -> reject, never silently drop
    valid_dt = [pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02")]
    bad_dt = list(valid_dt) + ["not-a-date"]
    path_bad = _write_raw_parquet(tmp_path / "bad_str.parquet", bad_dt, ["SH600000"] * 3)
    with pytest.raises(ValueError, match="invalid datetime in sota parquet index"):
        hl.validate_sota_parquet(path_bad, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # NaT mixed with valid rows -> reject
    nat_dt = [pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02"), pd.NaT]
    path_nat = _write_raw_parquet(tmp_path / "nat.parquet", nat_dt, ["SH600000"] * 3)
    with pytest.raises(ValueError, match="invalid datetime in sota parquet index"):
        hl.validate_sota_parquet(path_nat, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # (b) mixed tz-aware (UTC) + tz-naive -> reject
    mixed_dt = ["2025-07-01T18:00:00Z", "2025-07-02T00:00:00"]
    path_mixed = _write_raw_parquet(tmp_path / "mixed.parquet", mixed_dt, ["SH600000", "SH600000"])
    with pytest.raises(ValueError, match="mixed timezone-aware and naive datetimes"):
        hl.validate_sota_parquet(path_mixed, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)

    # (c) all tz-aware UTC, crossing calendar days -> normalized to Shanghai dates
    utc_dt = [
        "2025-06-30T18:00:00Z",  # -> 2025-07-01 (Asia/Shanghai)
        "2025-07-01T18:00:00Z",  # -> 2025-07-02
        "2025-06-30T18:00:00Z",
        "2025-07-01T18:00:00Z",
    ]
    utc_insts = ["SH600000", "SH600000", "SZ000001", "SZ000001"]
    path_utc = _write_raw_parquet(tmp_path / "utc.parquet", utc_dt, utc_insts)
    res = hl.validate_sota_parquet(path_utc, "2025-07-01", "2026-12-24", allow_unverified_provenance=True)
    assert res["min_date"] == "2025-07-01"
    assert res["max_date"] == "2025-07-02"
    assert res["holdout_rows"] == 4
    assert res["provenance_verified"] is False


def test_sota_parquet_rejects_insufficient_holdout_coverage(tmp_path: Path) -> None:
    holdout_days = list(pd.bdate_range("2025-07-01", periods=10))
    instruments = ["SH600000", "SZ000001", "SZ000002", "SH601888", "SZ300750"]
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in holdout_days) + "\n", encoding="utf-8"
    )
    (provider / "instruments" / "csi300.txt").write_text(
        "\n".join(f"{c}\t2025-07-01\t2025-12-31" for c in instruments) + "\n", encoding="utf-8"
    )

    def _write_cov(path: Path, dates, insts) -> Path:
        idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
        cols = pd.MultiIndex.from_tuples([("feature", "F_A")])
        pd.DataFrame(1.0, index=idx, columns=cols).to_parquet(path)
        return path

    # (a) only 1 day or only 1 instrument -> insufficient coverage
    one_day = _write_cov(tmp_path / "one_day.parquet", holdout_days[:1], instruments)
    with pytest.raises(ValueError, match="date_coverage"):
        hl.validate_sota_parquet(
            one_day, "2025-07-01", "2026-12-24", allow_unverified_provenance=True, provider_uri=provider
        )
    one_inst = _write_cov(tmp_path / "one_inst.parquet", holdout_days, instruments[:1])
    with pytest.raises(ValueError, match="instrument_coverage"):
        hl.validate_sota_parquet(
            one_inst, "2025-07-01", "2026-12-24", allow_unverified_provenance=True, provider_uri=provider
        )

    # (b) full coverage 10 days x 5 instruments -> passes with coverage 1.0
    full = _write_cov(tmp_path / "full.parquet", holdout_days, instruments)
    res = hl.validate_sota_parquet(
        full, "2025-07-01", "2026-12-24", allow_unverified_provenance=True, provider_uri=provider
    )
    assert res["date_coverage"] == pytest.approx(1.0)
    assert res["instrument_coverage"] == pytest.approx(1.0)
    assert res["valid_row_ratio"] == pytest.approx(1.0)
    assert res["holdout_rows"] == 50

    # missing calendar -> Fail-Closed
    with pytest.raises(ValueError, match="calendar not found"):
        hl.validate_sota_parquet(
            full, "2025-07-01", "2026-12-24", allow_unverified_provenance=True,
            provider_uri=tmp_path / "missing_provider",
        )

    # provider_uri=None path still enforces >= 2 distinct trading days
    single_day = _write_cov(tmp_path / "single_day_only.parquet", holdout_days[:1], instruments)
    with pytest.raises(ValueError, match="at least 2 required"):
        hl.validate_sota_parquet(
            single_day, "2025-07-01", "2026-12-24", allow_unverified_provenance=True, provider_uri=None
        )


def test_resolve_effective_holdout_end_clamps_last_calendar_day(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "2025-07-01\n2025-07-02\n2025-07-03\n", encoding="utf-8"
    )

    eff, clamped = hl.resolve_effective_holdout_end(provider, "2025-07-01", "2025-07-03")
    assert eff == "2025-07-02" and clamped is True
    assert "WARNING" in capsys.readouterr().err

    eff2, clamped2 = hl.resolve_effective_holdout_end(provider, "2025-07-01", "2025-12-31")
    assert eff2 == "2025-07-02" and clamped2 is True

    eff3, clamped3 = hl.resolve_effective_holdout_end(provider, "2025-07-01", "2025-07-01")
    assert eff3 == "2025-07-01" and clamped3 is False

    # clamped backend end < holdout_start -> ValueError
    with pytest.raises(ValueError, match="holdout_start"):
        hl.resolve_effective_holdout_end(provider, "2025-07-03", "2025-07-03")

    # missing calendar file -> unchanged, not clamped
    eff4, clamped4 = hl.resolve_effective_holdout_end(tmp_path / "no_provider", "2025-07-01", "2026-12-24")
    assert eff4 == "2026-12-24" and clamped4 is False

    # fewer than 2 trading days -> ValueError
    tiny = tmp_path / "tiny"
    (tiny / "calendars").mkdir(parents=True)
    (tiny / "calendars" / "day.txt").write_text("2025-07-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 2"):
        hl.resolve_effective_holdout_end(tiny, "2025-07-01", "2025-07-01")


def test_resolve_qlib_executables_discovers_explicit_dir_and_rejects_missing(tmp_path: Path) -> None:
    bin_dir = tmp_path / "rdagent4qlib" / "bin"
    bin_dir.mkdir(parents=True)
    qrun = bin_dir / "qrun"
    py = bin_dir / "python"
    qrun.write_text("#!/bin/sh\n", encoding="utf-8")
    py.write_text("#!/bin/sh\n", encoding="utf-8")

    got_qrun, got_py = hl.resolve_qlib_executables(bin_dir)
    assert got_qrun == qrun and got_py == py

    # missing dir
    with pytest.raises(FileNotFoundError):
        hl.resolve_qlib_executables(tmp_path / "not_exist")

    # incomplete dir (qrun without python)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "qrun").write_text("x", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        hl.resolve_qlib_executables(partial)


def test_run_workspace_surfaces_stderr_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        hl, "resolve_qlib_executables", lambda qlib_bin_dir=None: (Path("/fake/qrun"), Path("/fake/python"))
    )

    def fake_run(cmd, cwd, env, capture_output, text, check):
        assert check is False
        return SimpleNamespace(
            returncode=1,
            stderr="FATAL_STDERR_MARKER: qlib exploded",
            stdout="\n".join(f"line{i}" for i in range(60)),
        )

    monkeypatch.setattr(hl.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        hl._run_workspace(tmp_path / "ws", {"MLFLOW_ALLOW_FILE_STORE": "true"})

    msg = str(exc_info.value)
    assert "FATAL_STDERR_MARKER: qlib exploded" in msg
    assert "returncode: 1" in msg
    assert "line59" in msg  # stdout tail includes last lines
    assert "line0" not in msg  # but not the whole stdout (last 40 lines only)
    captured = capsys.readouterr()
    assert "FATAL_STDERR_MARKER: qlib exploded" in captured.err
