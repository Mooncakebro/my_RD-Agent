#!/usr/bin/env python
"""Three-way Locked-Holdout benchmark for the modern quant agent.

Runs 4 arms on the *same* Locked Holdout window, each in an isolated workspace with its own
`file://.../mlruns` MLFLOW_TRACKING_URI:

  1. Static_ALPHA20       - conf_baseline.yaml + ALPHA20 (20 static price/volume factors)
  2. Static_ALPHA158      - conf_baseline.yaml, Alpha158DL default FULL 158 features
  3. Vanilla_RD_Agent     - conf_combined_factors.yaml + vanilla 5-loop SOTA parquet
  4. Ours_Modern_Agent    - conf_combined_factors.yaml + ours 5-loop SOTA parquet

Reuses the validation / execution helpers from `eval_locked_holdout.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_locked_holdout as eh  # noqa: E402

ARMS = ["Static_ALPHA20", "Static_ALPHA158", "Vanilla_RD_Agent", "Ours_Modern_Agent"]
CHALLENGER_ARMS = ["Vanilla_RD_Agent", "Ours_Modern_Agent"]

M_IR = "1day.excess_return_with_cost.information_ratio"


def _load_signed_pickle(path: Path):
    try:
        from rdagent.core.serialization import load as _sload

        with open(path, "rb") as fp:
            return _sload(fp)
    except Exception:  # noqa: BLE001
        import pickle

        with open(path, "rb") as fp:
            return pickle.load(fp)


def parse_loop_stats(log_dir: str | Path) -> dict:
    """Summarise a multi-loop run directory (promotions, gate blocks, silent defaults, IR)."""
    base = Path(log_dir)
    out = {
        "log_dir": str(base),
        "n_loops": 0,
        "n_promotions": 0,
        "gate_blocked_count": 0,
        "silent_default_count": 0,
        "max_test_ir": None,
    }
    if not base.exists():
        return out
    loops = sorted(p for p in base.glob("Loop_*") if p.is_dir())
    out["n_loops"] = len(loops)
    irs: list[float] = []
    for loop in loops:
        for pkl in sorted(loop.glob("feedback/feedback/*/*.pkl")):
            try:
                obj = _load_signed_pickle(pkl)
            except Exception:  # noqa: BLE001
                continue
            decision = getattr(obj, "decision", None)
            reason = str(getattr(obj, "reason", "") or "")
            if decision is True or str(decision).strip().lower() == "true":
                out["n_promotions"] += 1
            if "SOTA Gate Blocked" in reason:
                out["gate_blocked_count"] += 1
            if "No reasoning provided" in reason:
                out["silent_default_count"] += 1
        for dbg in sorted(loop.glob("feedback/debug_llm/*/*.pkl")):
            try:
                payload = _load_signed_pickle(dbg)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(payload, dict):
                continue
            user_text = str(payload.get("user", ""))
            for val in re.findall(r"information_ratio of Current Result is\s*([\-0-9.eE]+)", user_text):
                try:
                    irs.append(float(val))
                except ValueError:
                    pass
    if irs:
        out["max_test_ir"] = float(max(irs))
    return out


def strip_alpha20_feature_override(conf_text: str, env: dict) -> str:
    """Remove the ALPHA20 `feature:` override under Alpha158DL so the FULL 158 features are used."""
    fexpr = str(env.get("feature_expressions", ""))
    fnames = str(env.get("feature_names", ""))
    lines = conf_text.splitlines(keepends=True)
    kept: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            line.strip() == "feature:"
            and i + 2 < len(lines)
            and fexpr and fexpr in lines[i + 1]
            and fnames and fnames in lines[i + 2]
        ):
            i += 3
            continue
        kept.append(line)
        i += 1
    return "".join(kept)


def inject_uniform_preprocessors(conf_text: str, env: dict) -> str:
    """Align all arms on the same preprocessors: the combined-factors template has no
    `infer_processors`, so we inject the exact Baseline chain here (fit window = Train only).
    """
    if "infer_processors:" in conf_text:
        return conf_text
    train_start = env["train_start"]
    train_end = env["train_end"]
    block = (
        "    infer_processors:\n"
        "        - class: RobustZScoreNorm\n"
        "          kwargs:\n"
        "              fields_group: feature\n"
        "              clip_outlier: true\n"
        f"              fit_start_time: {train_start}\n"
        f"              fit_end_time: {train_end}\n"
        "        - class: Fillna\n"
        "          kwargs:\n"
        "              fields_group: feature\n"
    )
    marker = "\n    learn_processors:\n"
    if marker not in conf_text:
        raise ValueError("learn_processors block not found in rendered config")
    return conf_text.replace(marker, "\n" + block + "    learn_processors:\n", 1)


def prepare_uniform_workspace(
    workspace: Path,
    template: Path,
    env: dict,
    sota_parquet: Path | None = None,
    strip_alpha20: bool = False,
) -> Path:
    """Render an arm's conf.yaml with identical preprocessing for all 4 arms."""
    import shutil

    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    rendered = eh._render_template(template, env)
    if strip_alpha20:
        rendered = strip_alpha20_feature_override(rendered, env)
    rendered = inject_uniform_preprocessors(rendered, env)
    conf_path = workspace / "conf.yaml"
    conf_path.write_text(rendered, encoding="utf-8")
    shutil.copy2(eh.READ_EXP_RES, workspace / "read_exp_res.py")
    if sota_parquet is not None:
        target = workspace / "combined_factors_df.parquet"
        if target.exists() or target.is_symlink():
            target.unlink()
        shutil.copy2(sota_parquet, target)
    return conf_path


def prepare_alpha158_workspace(workspace: Path, env: dict) -> Path:
    return prepare_uniform_workspace(
        workspace, eh.CONF_BASELINE, env, sota_parquet=None, strip_alpha20=True
    )


def build_three_way_report(
    arm_metrics: dict[str, dict],
    meta: dict,
    loop_stats: dict[str, dict] | None = None,
) -> tuple[str, dict]:
    """Build the 4-arm markdown report + summary dict (metrics, gates, decay table)."""
    from rdagent.scenarios.qlib.developer.feedback import evaluate_sota_gate

    metrics = eh.HOLDOUT_METRICS
    norm: dict[str, dict] = {}
    for arm in ARMS:
        src = arm_metrics.get(arm) or {}
        norm[arm] = {
            m: (float(src[m]) if m in src and src[m] is not None else None) for m in metrics
        }

    header = "| Metric | " + " | ".join(ARMS) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(ARMS)) + " |"
    lines = [
        "# Three-Way Locked Holdout Report",
        "",
        f"- holdout window: `{meta.get('holdout_start')} ~ {meta.get('holdout_end')}`",
        f"- requested holdout end: `{meta.get('requested_holdout_end', meta.get('holdout_end'))}` / "
        f"effective: `{meta.get('effective_holdout_end', meta.get('holdout_end'))}`",
        f"- provider_uri: `{meta.get('provider_uri')}`",
        f"- topk / n_drop: `{meta.get('topk')}` / `{meta.get('n_drop')}`",
        "",
        "## Holdout Metrics (4 Arms)",
        "",
        header,
        sep,
    ]
    for m in metrics:
        name = eh.SHORT_NAMES.get(m, m)
        vals = [f"{norm[a][m]:.6f}" if norm[a][m] is not None else "—" for a in ARMS]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    gates: dict[str, dict] = {}
    lines += [
        "",
        "## Holdout Gate (challenger vs static baselines)",
        "",
        "| Challenger | vs | Verdict | Reason |",
        "| --- | --- | --- | --- |",
    ]
    for challenger in CHALLENGER_ARMS:
        for baseline in ("Static_ALPHA20", "Static_ALPHA158"):
            cur = arm_metrics.get(challenger)
            base = arm_metrics.get(baseline)
            if not cur or not base:
                passed, reason = False, "not_evaluated"
            else:
                passed, reason = evaluate_sota_gate(cur, base)
            gates[f"{challenger}_vs_{baseline}"] = {"passed": bool(passed), "reason": reason}
            lines.append(
                f"| {challenger} | {baseline} | **{'PASSED' if passed else 'BLOCKED'}** | `{reason}` |"
            )

    decay_rows = []
    if loop_stats:
        lines += [
            "",
            "## 5-Loop Process Stability & Overfit Decay",
            "",
            "| Arm | Loops | SOTA promotions | Max Test IR | Holdout IR | IR retention (Holdout/Test) | Gate blocks | Silent default fallbacks |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for arm in CHALLENGER_ARMS:
            st = loop_stats.get(arm) or {}
            test_ir = st.get("max_test_ir")
            hold_ir = norm[arm].get(M_IR)
            if test_ir is not None and hold_ir is not None and float(test_ir) != 0.0:
                retention = float(hold_ir) / float(test_ir)
            else:
                retention = None
            decay_rows.append(
                {
                    "arm": arm,
                    "n_loops": st.get("n_loops"),
                    "n_promotions": st.get("n_promotions"),
                    "max_test_ir": test_ir,
                    "holdout_ir": hold_ir,
                    "ir_retention": retention,
                    "gate_blocked_count": st.get("gate_blocked_count"),
                    "silent_default_count": st.get("silent_default_count"),
                }
            )
            lines.append(
                "| {arm} | {loops} | {prom} | {tir} | {hir} | {ret} | {gb} | {sd} |".format(
                    arm=arm,
                    loops=st.get("n_loops", "—"),
                    prom=st.get("n_promotions", "—"),
                    tir=f"{float(test_ir):.4f}" if test_ir is not None else "—",
                    hir=f"{float(hold_ir):.4f}" if hold_ir is not None else "—",
                    ret=f"{retention:.2%}" if retention is not None else "—",
                    gb=st.get("gate_blocked_count", "—"),
                    sd=st.get("silent_default_count", "—"),
                )
            )

    lines += [
        "",
        "## Disclosures",
        "",
        "- **Survivorship bias**: universe is the *current* CSI300 snapshot (`universe_mode=current_csi300_static`);",
        "  historical constituents are not reconstructed (bias applies equally to all 4 arms).",
        "- **Provenance**: every SOTA parquet is validated (index/datetime/coverage/provenance) before copying;",
        "  unverified runs are explicitly flagged.",
        "- **Holdout isolation**: all 4 arms use identical Train/Valid/Test splits and never fitted on the holdout window.",
        "- **Protocol parity (preprocessing)**: all 4 arms share identical processors -",
        "  `infer_processors` = `RobustZScoreNorm(fields_group=feature, clip_outlier=True, fit_start_time=train_start, fit_end_time=train_end)`",
        "  + `Fillna(fields_group=feature)`; `learn_processors` = `DropnaLabel` + `CSZScoreNorm(fields_group=label)`.",
        "  The normalization fit window is locked strictly to the Train period (zero Holdout leakage).",
        "",
    ]
    arm_provenance = meta.get("arm_provenance") or {}
    for arm in CHALLENGER_ARMS:
        prov = arm_provenance.get(arm)
        if prov is None:
            # backward compatible lookup for older meta dicts
            prov = meta.get(f"{arm}_provenance")
        if prov is not None:
            lines += [
                f"### {arm} provenance",
                "",
                f"- provenance_verified: **{prov.get('provenance_verified')}** (`{prov.get('provenance_reason')}`)",
                f"- sha256: `{prov.get('sha256')}`",
                f"- holdout_rows: `{prov.get('holdout_rows')}` / columns: `{prov.get('n_columns')}`",
                f"- valid_row_ratio: `{prov.get('valid_row_ratio')}`",
                f"- date_coverage: `{prov.get('date_coverage')}` / instrument_coverage: `{prov.get('instrument_coverage')}`",
                "",
            ]
            if not prov.get("provenance_verified"):
                lines += [
                    f"> **WARNING**: {arm} SOTA parquet provenance was NOT verified "
                    f"(`{prov.get('provenance_reason')}`); results are reported for reference only",
                    "> and must not be treated as a leak-free blind evaluation.",
                    "",
                ]

    markdown = "\n".join(lines)
    summary = {
        "meta": meta,
        "metrics": metrics,
        "arms": norm,
        "gates": gates,
        "loop_stats": loop_stats,
        "decay": decay_rows,
        "arm_provenance": arm_provenance,
    }
    return markdown, summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vanilla-parquet", required=True)
    p.add_argument("--ours-parquet", required=True)
    p.add_argument("--vanilla-log-dir", default=None)
    p.add_argument("--ours-log-dir", default=None)
    p.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data_modern")
    p.add_argument("--train-start", default="2018-01-01")
    p.add_argument("--train-end", default="2022-12-31")
    p.add_argument("--valid-start", default="2023-01-01")
    p.add_argument("--valid-end", default="2023-12-31")
    p.add_argument("--holdout-start", default="2025-07-01")
    p.add_argument("--holdout-end", default="2026-12-24")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--n-drop", type=int, default=5)
    p.add_argument("--allow-unverified-sota-parquet", action="store_true")
    p.add_argument("--qlib-bin-dir", default=None)
    p.add_argument("--output-dir", default="git_ignore_folder/three_way_holdout_report")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    requested_holdout_end = args.holdout_end
    effective_end, clamped = eh.resolve_effective_holdout_end(args.provider_uri, args.holdout_start, args.holdout_end)
    args.holdout_end = effective_end
    eh.validate_holdout_split(
        args.train_start, args.train_end, args.valid_start, args.valid_end,
        args.holdout_start, args.holdout_end,
    )
    args.output_dir = args.output_dir  # used by build_holdout_env default workspace dirs

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workspaces = {arm: out_dir / f"workspace_{arm.lower()}" for arm in ARMS}
    envs: dict[str, dict] = {}
    for arm in ARMS:
        envs[arm] = eh.build_holdout_env(args, is_sota=arm in CHALLENGER_ARMS, workspace_dir=workspaces[arm])

    vanilla_path = Path(args.vanilla_parquet)
    ours_path = Path(args.ours_parquet)
    for p, name in [(vanilla_path, "vanilla"), (ours_path, "ours")]:
        if not p.exists():
            raise FileNotFoundError(f"--{name}-parquet not found: {p}")
    vanilla_prov = eh.validate_sota_parquet(
        vanilla_path, args.holdout_start, args.holdout_end,
        allow_unverified_provenance=args.allow_unverified_sota_parquet, provider_uri=args.provider_uri,
    )
    ours_prov = eh.validate_sota_parquet(
        ours_path, args.holdout_start, args.holdout_end,
        allow_unverified_provenance=args.allow_unverified_sota_parquet, provider_uri=args.provider_uri,
    )

    # prepare isolated workspaces (identical preprocessing for all 4 arms)
    prepare_uniform_workspace(workspaces["Static_ALPHA20"], eh.CONF_BASELINE, envs["Static_ALPHA20"], sota_parquet=None)
    prepare_uniform_workspace(
        workspaces["Static_ALPHA158"], eh.CONF_BASELINE, envs["Static_ALPHA158"], sota_parquet=None, strip_alpha20=True
    )
    prepare_uniform_workspace(
        workspaces["Vanilla_RD_Agent"], eh.CONF_SOTA, envs["Vanilla_RD_Agent"], sota_parquet=vanilla_path
    )
    prepare_uniform_workspace(
        workspaces["Ours_Modern_Agent"], eh.CONF_SOTA, envs["Ours_Modern_Agent"], sota_parquet=ours_path
    )

    meta = {
        "train_start": args.train_start,
        "train_end": args.train_end,
        "valid_start": args.valid_start,
        "valid_end": args.valid_end,
        "holdout_start": args.holdout_start,
        "holdout_end": args.holdout_end,
        "requested_holdout_end": requested_holdout_end,
        "effective_holdout_end": args.holdout_end,
        "holdout_end_clamped": bool(clamped),
        "provider_uri": args.provider_uri,
        "topk": args.topk,
        "n_drop": args.n_drop,
        "vanilla_parquet": str(vanilla_path),
        "ours_parquet": str(ours_path),
        "arm_provenance": {
            "Vanilla_RD_Agent": vanilla_prov,
            "Ours_Modern_Agent": ours_prov,
        },
        "dry_run": bool(args.dry_run),
    }

    loop_stats = None
    if args.vanilla_log_dir or args.ours_log_dir:
        loop_stats = {
            "Vanilla_RD_Agent": parse_loop_stats(args.vanilla_log_dir) if args.vanilla_log_dir else {},
            "Ours_Modern_Agent": parse_loop_stats(args.ours_log_dir) if args.ours_log_dir else {},
        }

    if args.dry_run:
        summary = {
            "meta": meta,
            "envs": {arm: {k: str(v) for k, v in envs[arm].items()} for arm in ARMS},
            "mlflow_tracking_uris": {arm: envs[arm]["MLFLOW_TRACKING_URI"] for arm in ARMS},
            "workspaces": {arm: str(workspaces[arm]) for arm in ARMS},
            "loop_stats": loop_stats,
        }
        (out_dir / "dry_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"dry_run": True, "arms": ARMS, "output_dir": str(out_dir)}, ensure_ascii=False))
        return 0

    arm_metrics: dict[str, dict] = {}
    for arm in ARMS:
        arm_metrics[arm] = eh._run_workspace(workspaces[arm], envs[arm], qlib_bin_dir=args.qlib_bin_dir)

    markdown, summary = build_three_way_report(arm_metrics, meta, loop_stats)
    (out_dir / "three_way_holdout_report.md").write_text(markdown, encoding="utf-8")
    (out_dir / "three_way_holdout_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"report written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
