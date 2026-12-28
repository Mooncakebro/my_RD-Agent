#!/usr/bin/env python
"""Locked-holdout blind evaluation for the modern quant data pipeline.

Runs the *same* qlib workflow as the agent loop (same templates, same ALPHA20 base
features, same `read_exp_res.py` metric extraction) on a holdout window that the agent
never saw during `2018-01-01 ~ 2025-06-30`.

Usage:
    python scripts/modern_data/eval_locked_holdout.py --dry-run
    python scripts/modern_data/eval_locked_holdout.py --sota-parquet path/to/combined_factors_df.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEMPLATE_DIR = REPO_ROOT / "rdagent/scenarios/qlib/experiment/factor_template"
CONF_BASELINE = TEMPLATE_DIR / "conf_baseline.yaml"
CONF_SOTA = TEMPLATE_DIR / "conf_combined_factors.yaml"
READ_EXP_RES = TEMPLATE_DIR / "read_exp_res.py"

HOLDOUT_METRICS = [
    "IC",
    "ICIR",
    "Rank IC",
    "Rank ICIR",
    "1day.excess_return_with_cost.annualized_return",
    "1day.excess_return_with_cost.information_ratio",
    "1day.excess_return_with_cost.max_drawdown",
    "1day.turnover.mean",
]

SHORT_NAMES = {
    "IC": "IC",
    "ICIR": "ICIR",
    "Rank IC": "Rank IC",
    "Rank ICIR": "Rank ICIR",
    "1day.excess_return_with_cost.annualized_return": "ARR (net)",
    "1day.excess_return_with_cost.information_ratio": "IR (net)",
    "1day.excess_return_with_cost.max_drawdown": "MaxDD (net)",
    "1day.turnover.mean": "Turnover",
}


def validate_holdout_split(
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    holdout_start: str,
    holdout_end: str,
) -> None:
    """Hard anti-leakage assertion: strict ordering + no overlap with the holdout.

    Requires ``train_start < train_end < valid_start < valid_end < holdout_start <= holdout_end``.
    Raises ValueError on any violation, which also guarantees the normalization
    ``fit_end_time`` (= train_end) is strictly earlier than the holdout window.
    """
    raw = {
        "train_start": train_start,
        "train_end": train_end,
        "valid_start": valid_start,
        "valid_end": valid_end,
        "holdout_start": holdout_start,
        "holdout_end": holdout_end,
    }
    parsed: dict[str, dt.date] = {}
    for key, value in raw.items():
        try:
            parsed[key] = dt.date.fromisoformat(str(value))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid date for {key}: {value!r}") from exc

    ts, te = parsed["train_start"], parsed["train_end"]
    vs, ve = parsed["valid_start"], parsed["valid_end"]
    hs, he = parsed["holdout_start"], parsed["holdout_end"]
    if not (ts < te):
        raise ValueError(f"train_start must be < train_end: {ts} vs {te}")
    if not (te < vs):
        raise ValueError(f"train_end must be < valid_start (leakage): {te} vs {vs}")
    if not (vs < ve):
        raise ValueError(f"valid_start must be < valid_end: {vs} vs {ve}")
    if not (ve < hs):
        raise ValueError(f"valid_end must be < holdout_start (leakage into holdout): {ve} vs {hs}")
    if not (hs <= he):
        raise ValueError(f"holdout_start must be <= holdout_end: {hs} vs {he}")


def resolve_effective_holdout_end(
    provider_uri: str | Path | None, holdout_start: str, holdout_end: str
) -> tuple[str, bool]:
    """Clamp holdout_end to the second-to-last qlib trading day to avoid end-of-calendar OOB.

    Qlib's TopkDropoutStrategy indexes `calendar[idx + 1]`, so backtesting on the final
    calendar day raises IndexError.  When the calendar file is absent (pure synthetic
    dry-run), return (holdout_end, False) unchanged.
    """
    if provider_uri is None:
        return holdout_end, False
    cal_path = Path(provider_uri).expanduser() / "calendars" / "day.txt"
    if not cal_path.exists():
        return holdout_end, False
    dates: list[dt.date] = []
    for line in cal_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            dates.append(dt.date.fromisoformat(text[:10]))
        except ValueError:
            continue
    dates = sorted(set(dates))
    if len(dates) < 2:
        raise ValueError(f"holdout calendar {cal_path} needs at least 2 trading days, got {len(dates)}")
    last_day, prev_day = dates[-1], dates[-2]
    requested_end = dt.date.fromisoformat(str(holdout_end))
    start_day = dt.date.fromisoformat(str(holdout_start))
    clamped = False
    effective = requested_end
    if requested_end >= last_day:
        effective = prev_day
        clamped = True
        print(
            f"WARNING: holdout_end {requested_end} >= last calendar day {last_day}; "
            f"auto-clamping effective_holdout_end to {prev_day} (shifted back 1 trading day) "
            "to avoid qlib TopkDropoutStrategy calendar[idx+1] IndexError.",
            file=sys.stderr,
        )
    if start_day > effective:
        raise ValueError(
            f"holdout_start {start_day} is after effective_holdout_end {effective} "
            f"(requested holdout_end {requested_end})"
        )
    return effective.isoformat(), clamped


def build_holdout_env(args: argparse.Namespace, is_sota: bool, workspace_dir: Path | None = None) -> dict:
    """Build the qrun env dict for baseline / SOTA (identical protocol, no leakage).

    ``workspace_dir`` binds a dedicated local ``file://.../mlruns`` MLFLOW_TRACKING_URI so
    Baseline and SOTA runs never share/pollute each other's MLflow store, and any
    externally inherited ``MLFLOW_TRACKING_URI`` is overridden.
    """
    validate_holdout_split(
        args.train_start,
        args.train_end,
        args.valid_start,
        args.valid_end,
        args.holdout_start,
        args.holdout_end,
    )
    from rdagent.utils.qlib import ALPHA20

    if workspace_dir is None:
        out_dir = Path(args.output_dir)
        workspace_dir = out_dir / ("workspace_sota" if is_sota else "workspace_baseline")
    workspace_dir = Path(workspace_dir)
    mlflow_uri = (workspace_dir.resolve() / "mlruns").as_uri()

    feature_names = str(list(ALPHA20.keys()))
    feature_expressions = str(list(ALPHA20.values()))

    env = {
        "MLFLOW_ALLOW_FILE_STORE": "true",
        "MLFLOW_TRACKING_URI": mlflow_uri,
        "qlib_provider_uri": str(args.provider_uri),
        # always stringify; "0" must survive the template default guard
        "topk": str(args.topk),
        "n_drop": str(args.n_drop),
        "train_start": args.train_start,
        "train_end": args.train_end,
        "valid_start": args.valid_start,
        "valid_end": args.valid_end,
        "test_start": args.holdout_start,
        "test_end": args.holdout_end,
        "holdout_start": args.holdout_start,
        "holdout_end": args.holdout_end,
        "feature_names": feature_names,
        "feature_expressions": feature_expressions,
    }
    # is_sota is kept for symmetry: the SOTA template differs only by StaticDataLoader,
    # the feature/date/topk env is intentionally identical to the baseline.
    _ = is_sota
    return env


def _sha256_of_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_sota_datetime_index(df):
    """Validate and normalize the datetime level of a MultiIndex to Shanghai naive dates.

    Fails closed on any invalid value or mixed tz-aware / tz-naive entries; never silently
    drops rows.
    """
    import pandas as pd

    names = [str(n).lower() for n in df.index.names]
    dt_pos = names.index("datetime")
    inst_pos = 1 - dt_pos if df.index.nlevels == 2 else None

    dt_level = df.index.get_level_values("datetime")
    tz_flags: set[bool] = set()
    normalized: list = []
    for value in dt_level:
        if value is None:
            raise ValueError("invalid datetime in sota parquet index")
        try:
            ts = pd.Timestamp(value)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid datetime in sota parquet index: {value!r}") from exc
        if pd.isna(ts):
            raise ValueError(f"invalid datetime in sota parquet index: {value!r}")
        is_aware = ts.tzinfo is not None
        tz_flags.add(is_aware)
        if is_aware:
            ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
        normalized.append(ts.normalize())

    if len(tz_flags) > 1:
        raise ValueError("mixed timezone-aware and naive datetimes in sota parquet index")

    new_dt = pd.DatetimeIndex(normalized, name=df.index.names[dt_pos])
    if new_dt.isna().any():
        raise ValueError("invalid datetime in sota parquet index")

    if df.index.nlevels == 2 and inst_pos is not None:
        other = list(df.index.get_level_values(inst_pos))
        if dt_pos == 0:
            arrays = [new_dt, other]
        else:
            arrays = [other, new_dt]
        new_index = pd.MultiIndex.from_arrays(arrays, names=df.index.names)
    else:
        new_index = df.index
    if not new_index.is_unique:
        raise ValueError("sota parquet index contains duplicates after datetime normalization")

    out = df.copy()
    out.index = new_index
    return out


def validate_sota_parquet(
    parquet_path: Path,
    holdout_start: str,
    holdout_end: str,
    allow_unverified_provenance: bool = False,
    provider_uri: str | Path | None = None,
    min_date_coverage: float = 0.90,
    min_instrument_coverage: float = 0.80,
    min_valid_row_ratio: float = 0.80,
) -> dict:
    """Fail-closed structural, calendar-coverage + provenance validation of the SOTA parquet.

    Raises ValueError when the parquet is malformed, has any invalid/mixed-timezone datetime,
    covers too little of the holdout calendar/universe, holds no usable rows in the holdout
    window, or when ``sota_provenance.json`` is missing/invalid/leaking and
    ``allow_unverified_provenance`` is False.
    """
    import pandas as pd

    path = Path(parquet_path)
    if not path.exists():
        raise ValueError(f"sota parquet not found: {path}")

    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"failed to read sota parquet {path}: {exc}") from exc

    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError("sota parquet index must be a 2-level MultiIndex (datetime, instrument)")
    names = [str(n).lower() for n in df.index.names]
    if "datetime" not in names or "instrument" not in names:
        raise ValueError(f"sota parquet index names must include datetime/instrument, got {list(df.index.names)}")
    if not df.index.is_unique:
        raise ValueError("sota parquet index contains duplicates")

    df = _normalize_sota_datetime_index(df)
    dt_index = df.index.get_level_values("datetime")
    inst_index = df.index.get_level_values("instrument")

    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) < 1:
        raise ValueError("sota parquet must contain at least one numeric feature column")

    hs = pd.Timestamp(holdout_start).normalize()
    he = pd.Timestamp(holdout_end).normalize()
    mask = (dt_index >= hs) & (dt_index <= he)
    window = df.loc[mask]
    if len(window) == 0:
        raise ValueError(f"sota parquet has no rows inside holdout window {holdout_start} ~ {holdout_end}")

    win_numeric = window.loc[:, numeric_cols]
    valid_mask = win_numeric.notna().any(axis=1)
    if not bool(valid_mask.any()):
        raise ValueError("sota parquet has no valid (non-NaN) numeric values inside the holdout window")

    total_holdout_rows = int(len(window))
    non_all_nan_rows = int(valid_mask.sum())
    valid_row_ratio = non_all_nan_rows / total_holdout_rows
    valid_window = window.loc[valid_mask]
    valid_dates = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in valid_window.index.get_level_values("datetime")}
    valid_instruments = {str(i) for i in valid_window.index.get_level_values("instrument")}

    date_coverage: float | None = None
    instrument_coverage: float | None = None

    if provider_uri is not None:
        base = Path(provider_uri).expanduser()
        cal_path = base / "calendars" / "day.txt"
        inst_path = base / "instruments" / "csi300.txt"
        if not cal_path.exists():
            raise ValueError(f"holdout calendar not found: {cal_path}")
        if not inst_path.exists():
            raise ValueError(f"holdout universe file not found: {inst_path}")
        expected_dates = set()
        for line in cal_path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                day = pd.Timestamp(text).normalize()
            except Exception:  # noqa: BLE001
                continue
            if hs <= day <= he:
                expected_dates.add(day.strftime("%Y-%m-%d"))
        if not expected_dates:
            raise ValueError(
                f"holdout calendar {cal_path} has no trading days inside {holdout_start} ~ {holdout_end}"
            )
        expected_instruments = {
            line.split("\t")[0].strip()
            for line in inst_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if not expected_instruments:
            raise ValueError(f"holdout universe {inst_path} is empty")
        date_coverage = len(valid_dates & expected_dates) / len(expected_dates)
        instrument_coverage = len(valid_instruments & expected_instruments) / len(expected_instruments)
        if date_coverage < min_date_coverage:
            raise ValueError(
                f"sota parquet date_coverage={date_coverage:.4f} < {min_date_coverage:.2f} "
                f"({len(valid_dates & expected_dates)}/{len(expected_dates)} holdout trading days)"
            )
        if instrument_coverage < min_instrument_coverage:
            raise ValueError(
                f"sota parquet instrument_coverage={instrument_coverage:.4f} < {min_instrument_coverage:.2f} "
                f"({len(valid_instruments & expected_instruments)}/{len(expected_instruments)} instruments)"
            )
    else:
        if valid_row_ratio < min_valid_row_ratio:
            raise ValueError(
                f"sota parquet valid_row_ratio={valid_row_ratio:.4f} < {min_valid_row_ratio:.2f}"
            )
        if len(valid_dates) < 2:
            raise ValueError(
                f"sota parquet covers only {len(valid_dates)} holdout trading day(s); at least 2 required"
            )

    if valid_row_ratio < min_valid_row_ratio:
        raise ValueError(
            f"sota parquet valid_row_ratio={valid_row_ratio:.4f} < {min_valid_row_ratio:.2f} "
            f"({non_all_nan_rows}/{total_holdout_rows} non-NaN rows)"
        )

    prov_path = path.parent / "sota_provenance.json"
    verified = False
    reason = ""
    if not prov_path.exists():
        reason = "provenance_missing"
    else:
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            prov = None
            reason = f"provenance_invalid_json: {exc}"
        if prov is not None:
            if not isinstance(prov, dict):
                reason = "provenance_not_object"
            elif prov.get("pit_verified") is not True:
                reason = f"pit_verified_is_{prov.get('pit_verified')!r}"
            elif "fit_end_time" not in prov or prov.get("fit_end_time") in (None, ""):
                reason = "fit_end_time_missing"
            else:
                try:
                    fit_end = pd.Timestamp(prov["fit_end_time"])
                except Exception as exc:  # noqa: BLE001
                    fit_end = None
                    reason = f"fit_end_time_invalid: {exc}"
                if fit_end is not None:
                    if fit_end >= hs:
                        reason = f"fit_end_time {fit_end.date()} >= holdout_start {hs.date()}"
                    else:
                        verified = True

    if not verified and not allow_unverified_provenance:
        raise ValueError(
            f"SOTA provenance check failed ({reason}); pass --allow-unverified-sota-parquet to override"
        )
    if verified:
        reason = "verified"

    return {
        "path": str(path),
        "sha256": _sha256_of_file(path),
        "n_columns": int(df.shape[1]),
        "n_rows": int(df.shape[0]),
        "min_date": dt_index.min().strftime("%Y-%m-%d"),
        "max_date": dt_index.max().strftime("%Y-%m-%d"),
        "holdout_rows": total_holdout_rows,
        "valid_holdout_rows": non_all_nan_rows,
        "valid_row_ratio": float(valid_row_ratio),
        "date_coverage": date_coverage,
        "instrument_coverage": instrument_coverage,
        "provenance_verified": bool(verified),
        "provenance_reason": reason,
    }


def _render_template(template_path: Path, env: dict) -> str:
    import jinja2

    text = template_path.read_text(encoding="utf-8")
    tpl = jinja2.Environment(undefined=jinja2.StrictUndefined).from_string(text)
    return tpl.render(**env)


def _prepare_workspace(workspace: Path, template: Path, env: dict, sota_parquet: Path | None) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    rendered = _render_template(template, env)
    conf_path = workspace / "conf.yaml"
    conf_path.write_text(rendered, encoding="utf-8")
    shutil.copy2(READ_EXP_RES, workspace / "read_exp_res.py")
    if sota_parquet is not None:
        target = workspace / "combined_factors_df.parquet"
        if target.exists() or target.is_symlink():
            target.unlink()
        shutil.copy2(sota_parquet, target)
    return conf_path


def resolve_qlib_executables(qlib_bin_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Locate a matched (qrun, python) pair from the rdagent4qlib conda environment."""
    candidates: list[Path] = []
    if qlib_bin_dir is not None:
        explicit = Path(qlib_bin_dir).expanduser()
        qrun, py = explicit / "qrun", explicit / "python"
        if qrun.exists() and py.exists():
            return qrun, py
        raise FileNotFoundError(
            f"--qlib-bin-dir {explicit} must contain both 'qrun' and 'python' executables"
        )

    which_qrun = shutil.which("qrun")
    if which_qrun:
        candidates.append(Path(which_qrun).resolve().parent)

    try:
        sys_exe = Path(sys.executable).resolve()
        candidates.append(sys_exe.parents[2] / "rdagent4qlib" / "bin")
    except Exception:  # noqa: BLE001
        pass
    candidates.append(Path("~/anaconda3/envs/rdagent4qlib/bin").expanduser())
    candidates.append(Path("~/miniconda3/envs/rdagent4qlib/bin").expanduser())

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        qrun, py = cand / "qrun", cand / "python"
        if qrun.exists() and py.exists():
            return qrun, py

    raise FileNotFoundError(
        "could not locate a matched 'qrun' + 'python' pair in the rdagent4qlib environment; "
        "pass --qlib-bin-dir <path-to-rdagent4qlib/bin> explicitly"
    )


def _run_subprocess_with_diagnostics(cmd: list[str], workspace: Path, env: dict) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, cwd=str(workspace), env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        stderr_text = proc.stderr or ""
        stdout_text = proc.stdout or ""
        stdout_tail = "\n".join(stdout_text.splitlines()[-40:])
        message = (
            f"command failed: {cmd}\n"
            f"cwd: {workspace}\n"
            f"returncode: {proc.returncode}\n"
            f"--- stderr ---\n{stderr_text}\n"
            f"--- stdout (last 40 lines) ---\n{stdout_tail}"
        )
        print(message, file=sys.stderr)
        raise RuntimeError(message)
    return proc


def _run_workspace(workspace: Path, env: dict, qlib_bin_dir: str | Path | None = None) -> dict:
    qrun_path, python_path = resolve_qlib_executables(qlib_bin_dir)
    full_env = {**__import__("os").environ, **{k: str(v) for k, v in env.items()}}
    _run_subprocess_with_diagnostics([str(qrun_path), "conf.yaml"], Path(workspace), full_env)
    _run_subprocess_with_diagnostics([str(python_path), "read_exp_res.py"], Path(workspace), full_env)
    import pandas as pd

    csv_path = Path(workspace) / "qlib_res.csv"
    if not csv_path.exists():
        raise RuntimeError(f"missing {csv_path}")
    series = pd.read_csv(csv_path, index_col=0).iloc[:, 0]
    return {str(k): float(v) for k, v in series.items()}


def build_comparison_report(
    baseline_metrics: dict,
    sota_metrics: dict | None,
    meta: dict,
) -> tuple[str, dict]:
    """Generate the markdown battle report + summary dict, including the holdout SOTA gate."""
    from rdagent.scenarios.qlib.developer.feedback import evaluate_sota_gate

    def pick(metrics: dict | None) -> dict:
        if not metrics:
            return {}
        return {m: (float(metrics[m]) if m in metrics and metrics[m] is not None else None) for m in HOLDOUT_METRICS}

    base = pick(baseline_metrics)
    sota = pick(sota_metrics) if sota_metrics is not None else {}

    rows = []
    deltas: dict = {}
    for m in HOLDOUT_METRICS:
        b = base.get(m)
        s = sota.get(m) if sota_metrics is not None else None
        if s is not None and b is not None:
            delta = s - b
            deltas[m] = delta
            s_txt = f"{s:.6f}"
            d_txt = f"{delta:+.6f}"
        else:
            s_txt = "—"
            d_txt = "—"
        rows.append((SHORT_NAMES.get(m, m), "—" if b is None else f"{b:.6f}", s_txt, d_txt))

    if sota_metrics is not None:
        gate_passed, gate_reason = evaluate_sota_gate(sota_metrics, baseline_metrics)
    else:
        gate_passed, gate_reason = False, "sota_not_evaluated"

    lines = [
        "# Locked Holdout Blind Evaluation Report",
        "",
        f"- holdout window: `{meta.get('holdout_start')} ~ {meta.get('holdout_end')}`",
        f"- requested holdout end: `{meta.get('requested_holdout_end', meta.get('holdout_end'))}` / effective: `{meta.get('effective_holdout_end', meta.get('holdout_end'))}`",
        f"- train window: `{meta.get('train_start')} ~ {meta.get('train_end')}`",
        f"- valid window: `{meta.get('valid_start')} ~ {meta.get('valid_end')}`",
        f"- provider_uri: `{meta.get('provider_uri')}`",
        f"- topk / n_drop: `{meta.get('topk')}` / `{meta.get('n_drop')}`",
        f"- mlflow_tracking_uri (baseline): `{meta.get('mlflow_tracking_uri_baseline')}`",
        f"- mlflow_tracking_uri (sota): `{meta.get('mlflow_tracking_uri_sota')}`",
        "",
        "## Metrics",
        "",
        "| Metric | Baseline (ALPHA20) | SOTA | Delta (SOTA - Baseline) |",
        "| --- | --- | --- | --- |",
    ]
    for name, b, s, d in rows:
        lines.append(f"| {name} | {b} | {s} | {d} |")
    lines += [
        "",
        "## Holdout Gate",
        "",
        f"- Verdict: **{'PASSED' if gate_passed else 'BLOCKED'}**",
        f"- Reason: `{gate_reason}`",
        "",
        "## Disclosures",
        "",
        "- **Survivorship bias**: the universe is the *current* CSI300 snapshot (`universe_mode=current_csi300_static`);",
        "  historical constituents are not reconstructed, so absolute returns are upward-biased in both arms equally.",
        "- **Protocol parity**: Baseline and SOTA use the same data snapshot, ALPHA20 base features, LGBModel",
        "  hyper-parameters, TopkDropoutStrategy(topk/n_drop), and metric extraction. `conf_combined_factors.yaml`",
        "  intentionally has no `infer_processors`, matching the agent loop exactly.",
        "- **Holdout isolation**: the agent never saw `holdout_start ~ holdout_end` during training/valid/test;",
        "  no fitting (`fit_start_time/fit_end_time`) touches the holdout window.",
        "",
    ]
    prov = meta.get("sota_provenance")
    if prov is not None:
        lines += [
            "## SOTA Parquet Provenance",
            "",
            f"- provenance_verified: **{prov.get('provenance_verified')}**",
            f"- reason: `{prov.get('provenance_reason')}`",
            f"- sha256: `{prov.get('sha256')}`",
            f"- holdout rows: `{prov.get('holdout_rows')}` / columns: `{prov.get('n_columns')}`",
            f"- valid_row_ratio: `{prov.get('valid_row_ratio')}`",
            f"- date_coverage: `{prov.get('date_coverage')}` / instrument_coverage: `{prov.get('instrument_coverage')}`",
            "",
        ]
        if not prov.get("provenance_verified"):
            lines += [
                "> **WARNING**: SOTA parquet provenance was NOT verified; results are reported for",
                "> reference only and must not be treated as a leak-free blind evaluation.",
                "",
            ]
    markdown = "\n".join(lines)

    summary = {
        "meta": meta,
        "metrics": HOLDOUT_METRICS,
        "baseline": base,
        "sota": sota if sota_metrics is not None else None,
        "delta": deltas,
        "gate": {"passed": bool(gate_passed), "reason": gate_reason},
        "sota_provenance": prov,
    }
    return markdown, summary


def discover_sota_parquets(workspace_root: str | Path, limit: int = 10) -> list[dict]:
    """List recently modified combined_factors_df.parquet files with their column count."""
    root = Path(workspace_root)
    found: list[dict] = []
    if not root.exists():
        return found
    for p in root.rglob("combined_factors_df.parquet"):
        try:
            st = p.stat()
            n_cols = None
            try:
                import pyarrow.parquet as pq

                n_cols = pq.ParquetFile(p).schema_arrow.num_fields
            except Exception:  # noqa: BLE001
                pass
            found.append({"path": str(p), "mtime": st.st_mtime, "n_columns": n_cols})
        except OSError:
            continue
    found.sort(key=lambda d: d["mtime"], reverse=True)
    return found[:limit]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sota-parquet", default=None, help="path to the SOTA combined_factors_df.parquet")
    p.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data_modern")
    p.add_argument("--train-start", default="2018-01-01")
    p.add_argument("--train-end", default="2022-12-31")
    p.add_argument("--valid-start", default="2023-01-01")
    p.add_argument("--valid-end", default="2023-12-31")
    p.add_argument("--holdout-start", default="2025-07-01")
    p.add_argument("--holdout-end", default="2026-12-24")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--n-drop", type=int, default=5)
    p.add_argument("--output-dir", default="git_ignore_folder/holdout_eval_report")
    p.add_argument("--qlib-bin-dir", default=None, help="path to rdagent4qlib/bin containing qrun and python")
    p.add_argument("--dry-run", action="store_true", help="render + validate configs only; never runs qrun")
    p.add_argument(
        "--allow-unverified-sota-parquet",
        action="store_true",
        help="override the Fail-Closed SOTA provenance check (marks provenance_verified=false)",
    )
    p.add_argument("--find-latest-sota-log", default=None, help="list recent combined_factors_df.parquet under a dir")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.find_latest_sota_log:
        listed = discover_sota_parquets(args.find_latest_sota_log)
        for item in listed:
            print(f"{item['path']}  cols={item['n_columns']}")
        if not listed:
            print("no combined_factors_df.parquet found")
        return 0

    requested_holdout_end = args.holdout_end
    effective_holdout_end, end_clamped = resolve_effective_holdout_end(
        args.provider_uri, args.holdout_start, args.holdout_end
    )
    args.holdout_end = effective_holdout_end

    validate_holdout_split(
        args.train_start, args.train_end, args.valid_start, args.valid_end,
        args.holdout_start, args.holdout_end,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = out_dir / "workspace_baseline"
    ws = out_dir / "workspace_sota"

    env_base = build_holdout_env(args, is_sota=False, workspace_dir=wb)
    env_sota = build_holdout_env(args, is_sota=True, workspace_dir=ws)
    _prepare_workspace(wb, CONF_BASELINE, env_base, sota_parquet=None)
    sota_path = Path(args.sota_parquet) if args.sota_parquet else None
    sota_validation = None
    if sota_path is not None:
        if not sota_path.exists():
            raise FileNotFoundError(f"--sota-parquet not found: {sota_path}")
        # Fail-Closed: structural + provenance validation BEFORE copying anything
        sota_validation = validate_sota_parquet(
            sota_path,
            args.holdout_start,
            args.holdout_end,
            allow_unverified_provenance=args.allow_unverified_sota_parquet,
            provider_uri=args.provider_uri,
        )
        _prepare_workspace(ws, CONF_SOTA, env_sota, sota_parquet=sota_path)

    meta = {
        "train_start": args.train_start,
        "train_end": args.train_end,
        "valid_start": args.valid_start,
        "valid_end": args.valid_end,
        "holdout_start": args.holdout_start,
        "holdout_end": args.holdout_end,
        "requested_holdout_end": requested_holdout_end,
        "effective_holdout_end": args.holdout_end,
        "holdout_end_clamped": bool(end_clamped),
        "provider_uri": args.provider_uri,
        "topk": args.topk,
        "n_drop": args.n_drop,
        "sota_parquet": str(sota_path) if sota_path else None,
        "mlflow_tracking_uri_baseline": env_base["MLFLOW_TRACKING_URI"],
        "mlflow_tracking_uri_sota": env_sota["MLFLOW_TRACKING_URI"],
        "sota_provenance": sota_validation,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        summary = {
            "meta": meta,
            "env_baseline": {k: str(v) for k, v in env_base.items()},
            "env_sota": {k: str(v) for k, v in env_sota.items()},
            "mlflow_tracking_uri_baseline": env_base["MLFLOW_TRACKING_URI"],
            "mlflow_tracking_uri_sota": env_sota["MLFLOW_TRACKING_URI"],
            "requested_holdout_end": requested_holdout_end,
            "effective_holdout_end": args.holdout_end,
            "sota_validation": sota_validation,
            "workspaces": {
                "baseline": str(wb),
                "sota": str(ws) if sota_path else None,
            },
        }
        (out_dir / "dry_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"dry_run": True, "output_dir": str(out_dir), "meta": meta}, ensure_ascii=False))
        return 0

    base_metrics = _run_workspace(wb, env_base, qlib_bin_dir=args.qlib_bin_dir)
    sota_metrics = (
        _run_workspace(ws, env_sota, qlib_bin_dir=args.qlib_bin_dir) if sota_path is not None else None
    )
    markdown, summary = build_comparison_report(base_metrics, sota_metrics, meta)
    (out_dir / "holdout_report.md").write_text(markdown, encoding="utf-8")
    (out_dir / "holdout_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
