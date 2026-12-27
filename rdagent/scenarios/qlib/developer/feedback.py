import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rdagent.core.experiment import Experiment
from rdagent.core.proposal import Experiment2Feedback, HypothesisFeedback, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.experiment.quant_experiment import QlibQuantScenario
from rdagent.utils import convert2bool
from rdagent.utils.agent.tpl import T

DIRNAME = Path(__file__).absolute().resolve().parent

IMPORTANT_METRICS = [
    "IC",
    "ICIR",
    "Rank IC",
    "Rank ICIR",
    "1day.excess_return_with_cost.annualized_return",
    "1day.excess_return_with_cost.information_ratio",
    "1day.excess_return_with_cost.max_drawdown",
    "1day.turnover.mean",
]

DEFAULT_EVENT_DIGEST_PATH = "git_ignore_folder/modern_factor_data/daily_event_digest.parquet"
M_ARR = "1day.excess_return_with_cost.annualized_return"
M_MDD = "1day.excess_return_with_cost.max_drawdown"
M_IR = "1day.excess_return_with_cost.information_ratio"
M_TURNOVER = "1day.turnover.mean"
M_IC = "IC"

def _env_flag_enabled(name: str, default: bool) -> bool:
    """Read a boolean env toggle (`"0"/"false"/"no"/"off"` -> False)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    return default


SOTA_GATE_TURNOVER_CAP = 0.50
SOTA_GATE_MDD_TOLERANCE = 0.02
SOTA_GATE_MIN_IC = 0.005

# ---- feedback JSON schema (must match what each branch actually reads) ----
FACTOR_FEEDBACK_REQUIRED_KEYS = {
    "Observations",
    "Feedback for Hypothesis",
    "New Hypothesis",
    "Reasoning",
    "Replace Best Result",
}
FACTOR_FEEDBACK_BOOL_KEY = "Replace Best Result"
MODEL_FEEDBACK_REQUIRED_KEYS = {
    "Observations",
    "Feedback for Hypothesis",
    "New Hypothesis",
    "Reasoning",
    "Decision",
}
MODEL_FEEDBACK_BOOL_KEY = "Decision"
FEEDBACK_THINKING_END_MARKERS = ("<｜end▁of▁thinking｜>", "</think>")
FEEDBACK_BOOL_VALUES = {"yes", "no", "true", "false"}
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _candidate_after_thinking(raw_response: str) -> str:
    """Return the text after the LAST thinking-end marker (or the raw text if none)."""
    last_end = -1
    for marker in FEEDBACK_THINKING_END_MARKERS:
        pos = raw_response.rfind(marker)
        if pos >= 0:
            last_end = max(last_end, pos + len(marker))
    if last_end >= 0:
        return raw_response[last_end:]
    return raw_response


def parse_and_validate_feedback_json(raw_response: str, required_keys: set[str], bool_key: str) -> dict:
    """Strictly parse & validate the feedback JSON.

    When a thinking-end marker exists, only the body AFTER the last marker is considered.
    Draft objects inside the thinking chain are never accepted as a fallback: parse failure
    raises ValueError so the caller can retry.
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("feedback_response is empty; expected a JSON object")

    body = _strip_code_fence(_candidate_after_thinking(raw_response))
    if not body:
        raise ValueError("feedback JSON body after the thinking marker is empty")
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse feedback JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"feedback JSON must be an object, got {type(parsed).__name__}")

    missing = sorted(set(required_keys) - set(parsed.keys()))
    if missing:
        raise ValueError(f"feedback JSON missing required keys: {missing}")

    for key in sorted(required_keys):
        value = parsed[key]
        if key == bool_key:
            if isinstance(value, bool):
                continue
            if isinstance(value, str) and value.strip().lower() in FEEDBACK_BOOL_VALUES:
                continue
            raise ValueError(
                f"feedback JSON key {key!r} must be a boolean intent "
                f"(bool or one of {sorted(FEEDBACK_BOOL_VALUES)}), got {value!r}"
            )
        if not isinstance(value, str) or value.strip() == "":
            raise ValueError(f"feedback JSON key {key!r} must be a non-empty string, got {value!r}")
    return parsed


def _call_feedback_llm_with_validation(
    system_prompt: str,
    user_prompt: str,
    required_keys: set[str],
    bool_key: str,
    max_retries: int = 2,
) -> dict:
    """Call the LLM, strictly validate the feedback JSON, retry with a correction hint; fail fast.

    ``json_mode=False`` is intentional.  If ``json_mode=True`` were used, ``base.py`` would
    run its lenient ``JSONParser`` extraction (which happily returns a draft object found in
    the middle of a thinking chain) and its own ``TypeAdapter`` check *before* we ever see
    the text, and any JSON error raised there would be retried inside ``base.py``'s
    ``max_retry=10`` loop.  By requesting raw output, this layer owns the whole contract:
    thinking-tag stripping (``parse_and_validate_feedback_json``), strict schema validation,
    and a bounded correction retry budget of ``1 + max_retries``.  Network/auth failures
    raised by the backend still propagate untouched instead of being mistaken for bad JSON.
    """
    if not _env_flag_enabled("RDAGENT_FEEDBACK_STRICT_SCHEMA", default=True):
        # Legacy/vanilla path: json_mode=True + lenient .get()-style defaults.
        response = APIBackend().build_messages_and_create_chat_completion(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            json_mode=True,
            json_target_type=dict[str, str | bool | int],
        )
        try:
            parsed = json.loads(response)
        except (TypeError, ValueError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        fallback = {
            "Observations": "No observations provided",
            "Feedback for Hypothesis": "No feedback provided",
            "New Hypothesis": "No new hypothesis provided",
            "Reasoning": "No reasoning provided",
        }
        for key in required_keys:
            parsed.setdefault(key, fallback.get(key, "no" if key == bool_key else ""))
        return parsed

    attempts = 1 + max(0, int(max_retries))
    correction_suffix = ""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = APIBackend().build_messages_and_create_chat_completion(
                user_prompt=user_prompt + correction_suffix,
                system_prompt=system_prompt,
                json_mode=False,
            )
            return parse_and_validate_feedback_json(response, required_keys, bool_key)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            logger.warning(f"Feedback JSON validation failed (attempt {attempt + 1}/{attempts}): {exc}")
            correction_suffix = (
                f"\n\n[CORRECTION REQUIRED] Your previous answer was rejected: {exc}. "
                f"Return ONLY one valid JSON object containing ALL required keys {sorted(required_keys)} "
                f"(the boolean key {bool_key!r} must be yes/no/true/false). "
                "Do NOT repeat reasoning text, do NOT omit required keys, and do NOT output markdown."
            )
    raise ValueError(f"feedback JSON validation failed after {attempts} LLM attempt(s): {last_error}")


def _to_metric_series(result) -> pd.Series:
    """Normalize a metric container (Series/DataFrame/dict/None) to a float Series."""
    if result is None:
        return pd.Series(dtype="float64")
    if isinstance(result, pd.DataFrame):
        series = result.iloc[:, 0] if result.shape[1] > 0 else pd.Series(dtype="float64")
    else:
        series = pd.Series(result)
    if series.empty:
        return pd.Series(dtype="float64")
    return pd.to_numeric(series, errors="coerce")


def select_important_metrics(result) -> pd.Series | None:
    """Safe replacement for `.loc[IMPORTANT_METRICS]`: keeps only metrics actually present."""
    if result is None:
        return None
    series = _to_metric_series(result)
    available = [m for m in IMPORTANT_METRICS if m in series.index]
    if not available:
        return series
    return series.loc[available]


def process_results(current_result, sota_result):
    # Convert the results to dataframes
    current_df = pd.DataFrame(current_result)
    sota_df = pd.DataFrame(sota_result)

    # Set the metric as the index
    current_df.index.name = "metric"
    sota_df.index.name = "metric"

    # Rename the value column to reflect the result type
    if current_df.shape[1] > 0:
        current_df = current_df.rename(columns={current_df.columns[0]: "Current Result"})
    if sota_df.shape[1] > 0:
        sota_df = sota_df.rename(columns={sota_df.columns[0]: "SOTA Result"})

    # Combine the dataframes on the Metric index
    combined_df = pd.concat([current_df, sota_df], axis=1)

    # Only keep metrics present in BOTH results (keeps legacy 3-metric results working)
    available_metrics = [m for m in IMPORTANT_METRICS if m in current_df.index and m in sota_df.index]
    if not available_metrics:
        return ""
    filtered_combined_df = combined_df.loc[available_metrics]

    results = []
    for metric, row in filtered_combined_df.iterrows():
        current = float(row["Current Result"])
        sota = float(row["SOTA Result"])
        results.append(f"{metric} of Current Result is {current:.6f}, of SOTA Result is {sota:.6f}")
    return "; ".join(results)


def _get_finite(result: pd.Series, key: str) -> tuple[bool, float | None]:
    """Return (exists, finite_value). exists=True with val=None means present but not finite."""
    if key not in result.index:
        return False, None
    raw = result.loc[key]
    if isinstance(raw, pd.Series):
        raw = raw.iloc[-1] if len(raw) > 0 else None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return True, None
    if not np.isfinite(val):
        return True, None
    return True, val


def evaluate_sota_gate(current_result, sota_result) -> tuple[bool, str]:
    """Fail-closed referee gate that blocks reward-hacking replacements of the SOTA result."""
    if "RDAGENT_ENABLE_SOTA_GATE" in os.environ:
        gate_enabled = _env_flag_enabled("RDAGENT_ENABLE_SOTA_GATE", default=True)
    else:
        gate_enabled = os.environ.get("QLIB_STRICT_SOTA_GATE", "true").strip().lower() == "true"
    if not gate_enabled:
        return True, "gate_disabled"

    cur = _to_metric_series(current_result)
    sota = _to_metric_series(sota_result)
    if cur.empty or sota.empty:
        return False, "missing_result"

    # ---- required metric 1: max drawdown (both sides, finite, non-positive) ----
    cur_mdd_exists, cur_mdd = _get_finite(cur, M_MDD)
    sota_mdd_exists, sota_mdd = _get_finite(sota, M_MDD)
    if not (cur_mdd_exists and sota_mdd_exists):
        return False, f"max_drawdown_missing(cur={cur_mdd_exists},sota={sota_mdd_exists})"
    if cur_mdd is None or sota_mdd is None:
        return False, "max_drawdown_non_finite"
    if cur_mdd > 0 or sota_mdd > 0:
        return False, f"max_drawdown_positive(cur={cur_mdd:.4f},sota={sota_mdd:.4f})"
    if cur_mdd < sota_mdd - SOTA_GATE_MDD_TOLERANCE:
        return False, (
            f"max_drawdown_worsened({cur_mdd:.4f} < {sota_mdd:.4f} - {SOTA_GATE_MDD_TOLERANCE:.2f})"
        )

    # ---- required metric 2: IC must be finite and strictly positive enough ----
    cur_ic_exists, cur_ic = _get_finite(cur, M_IC)
    if not cur_ic_exists:
        return False, "ic_missing"
    if cur_ic is None:
        return False, "ic_non_finite"
    if cur_ic <= SOTA_GATE_MIN_IC:
        return False, f"ic_too_low({cur_ic:.4f} <= {SOTA_GATE_MIN_IC:.3f})"

    # ---- core return/risk metric: information ratio, legacy fallback to ARR ----
    cur_ir_exists, cur_ir = _get_finite(cur, M_IR)
    sota_ir_exists, sota_ir = _get_finite(sota, M_IR)
    if cur_ir_exists or sota_ir_exists:
        if not (cur_ir_exists and sota_ir_exists):
            return False, f"information_ratio_missing(cur={cur_ir_exists},sota={sota_ir_exists})"
        if cur_ir is None or sota_ir is None:
            return False, "information_ratio_non_finite"
        if cur_ir <= sota_ir:
            return False, f"information_ratio_not_improved({cur_ir:.4f} <= {sota_ir:.4f})"
    else:
        # legacy 3-metric results: explicit degraded rule, never silently pass
        cur_arr_exists, cur_arr = _get_finite(cur, M_ARR)
        sota_arr_exists, sota_arr = _get_finite(sota, M_ARR)
        if not (cur_arr_exists and sota_arr_exists):
            return False, f"legacy_annualized_return_missing(cur={cur_arr_exists},sota={sota_arr_exists})"
        if cur_arr is None or sota_arr is None:
            return False, "legacy_annualized_return_non_finite"
        if cur_arr <= sota_arr:
            return False, f"legacy_annualized_return_not_improved({cur_arr:.4f} <= {sota_arr:.4f})"

    # ---- optional turnover: must be finite and inside [0.0, 0.50] ----
    if M_TURNOVER in cur.index:
        _, cur_turnover = _get_finite(cur, M_TURNOVER)
        if cur_turnover is None:
            return False, "turnover_non_finite"
        if cur_turnover < 0.0 or cur_turnover > SOTA_GATE_TURNOVER_CAP:
            return False, f"turnover_out_of_range({cur_turnover:.4f} not in [0.0, {SOTA_GATE_TURNOVER_CAP:.2f}])"

    return True, "passed"


def _normalize_trade_date(value) -> str | None:
    """Parse a trade date to a Shanghai 'YYYY-MM-DD' string; None when invalid."""
    if value is None:
        return None
    try:
        if isinstance(value, float) and pd.isna(value):
            return None
        ts = pd.Timestamp(value)
    except Exception:  # noqa: BLE001
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return ts.strftime("%Y-%m-%d")


def _extract_drawdown_event_context_impl(workspace_path, digest_path, max_events: int) -> str:
    ret_path = Path(workspace_path) / "ret.parquet"
    if not ret_path.exists():
        return ""
    df = pd.read_parquet(ret_path)
    if df is None or len(df) == 0 or not {"return", "bench", "cost"}.issubset(df.columns):
        return ""

    # ---- index hygiene: parseable, tz-normalized to Shanghai, unique, sorted dates ----
    try:
        parsed_index = pd.to_datetime(df.index, errors="coerce")
    except Exception:  # noqa: BLE001
        return ""
    if parsed_index.isna().any():
        return ""
    if getattr(parsed_index, "tz", None) is not None:
        parsed_index = parsed_index.tz_convert("Asia/Shanghai").tz_localize(None)
    parsed_index = parsed_index.normalize()
    if parsed_index.has_duplicates:
        return ""

    frame = df.copy()
    frame.index = parsed_index
    frame = frame.sort_index()
    for col in ("return", "bench", "cost"):
        vals = pd.to_numeric(frame[col], errors="coerce")
        arr = vals.to_numpy(dtype="float64")
        if vals.isna().any() or not np.isfinite(arr).all():
            return ""
        frame[col] = vals.astype("float64")

    # ---- qlib risk_analysis(mode="sum") convention: arithmetic accumulation ----
    excess = frame["return"] - frame["bench"] - frame["cost"]
    if not np.isfinite(excess.to_numpy(dtype="float64")).all():
        return ""
    cum = excess.cumsum()
    running_max = cum.cummax()
    dd = cum - running_max
    dd_end = dd.idxmin()
    max_dd = float(dd.loc[dd_end])
    if not np.isfinite(max_dd) or max_dd >= 0:
        return ""
    dd_start = cum.loc[:dd_end].idxmax()
    dd_start_str = dd_start.strftime("%Y-%m-%d")
    dd_end_str = dd_end.strftime("%Y-%m-%d")

    header = (
        f"Max drawdown window: {dd_start_str} ~ {dd_end_str}, drawdown={max_dd:.4f} "
        "(net excess return incl. cost, qlib risk_analysis sum mode)."
    )

    if digest_path is None:
        digest_path = os.environ.get("MODERN_EVENT_DIGEST_PATH", DEFAULT_EVENT_DIGEST_PATH)
    digest_file = Path(digest_path)
    if not digest_file.exists():
        return header
    try:
        digest = pd.read_parquet(digest_file)
    except Exception:  # noqa: BLE001
        return header
    if digest is None or len(digest) == 0 or "trade_date" not in digest.columns:
        return header

    digest = digest.copy()
    digest["trade_date_str"] = [_normalize_trade_date(v) for v in digest["trade_date"]]
    digest = digest[digest["trade_date_str"].notna()]
    if digest.empty:
        return header
    window = digest[
        (digest["trade_date_str"] >= dd_start_str) & (digest["trade_date_str"] <= dd_end_str)
    ].head(max_events)
    if window.empty:
        return header + " No alert/market events were recorded inside the drawdown window."

    lines = [header, "Market/alert events inside the drawdown window:"]
    for row in window.itertuples(index=False):
        source = getattr(row, "source", "")
        title = getattr(row, "title", "")
        summary = str(getattr(row, "summary", ""))[:200]
        trade_date = getattr(row, "trade_date_str", "")
        lines.append(f"- {trade_date} [{source}] {title}: {summary}")
    return "\n".join(lines)


def extract_drawdown_event_context(workspace_path, digest_path=None, max_events: int = 5) -> str:
    """Safe wrapper: any malformed input degrades to "" instead of breaking feedback.

    `RDAGENT_ENABLE_DRAWDOWN_ATTR=0` disables the drawdown-window attribution (vanilla mode).
    """
    if not _env_flag_enabled("RDAGENT_ENABLE_DRAWDOWN_ATTR", default=True):
        return ""
    try:
        return _extract_drawdown_event_context_impl(workspace_path, digest_path, max_events)
    except Exception:  # noqa: BLE001
        return ""


class QlibFactorExperiment2Feedback(Experiment2Feedback):
    def generate_feedback(self, exp: Experiment, trace: Trace) -> HypothesisFeedback:
        """
        Generate feedback for the given experiment and hypothesis.

        Args:
            exp (QlibFactorExperiment): The experiment to generate feedback for.
            hypothesis (QlibFactorHypothesis): The hypothesis to generate feedback for.
            trace (Trace): The trace of the experiment.

        Returns:
            Any: The feedback generated for the given experiment and hypothesis.
        """
        hypothesis = exp.hypothesis
        logger.info("Generating feedback...")
        hypothesis_text = hypothesis.hypothesis
        current_result = exp.result
        tasks_factors = [task.get_task_information_and_implementation_result() for task in exp.sub_tasks]
        sota_result = exp.based_experiments[-1].result

        # Process the results to filter important metrics
        combined_result = process_results(current_result, sota_result)

        # Append the max-drawdown window + events context for attribution analysis
        dd_context = extract_drawdown_event_context(exp.experiment_workspace.workspace_path)
        if dd_context:
            combined_result = f"{combined_result}\n\n{dd_context}" if combined_result else dd_context

        # Prompt selection: default "ours" keeps the M3 risk-adjusted prompt; "vanilla"
        # switches to the original reward-hacking-prone prompt for a fair A/B baseline.
        prompt_key = (
            "factor_feedback_generation_vanilla"
            if os.environ.get("RDAGENT_FEEDBACK_PROMPT_MODE", "ours").strip().lower() == "vanilla"
            else "factor_feedback_generation"
        )

        # Generate the system prompt
        if isinstance(self.scen, QlibQuantScenario):
            sys_prompt = T(f"scenarios.qlib.prompts:{prompt_key}.system").r(
                scenario=self.scen.get_scenario_all_desc(action="factor")
            )
        else:
            sys_prompt = T(f"scenarios.qlib.prompts:{prompt_key}.system").r(
                scenario=self.scen.get_scenario_all_desc()
            )

        # Generate the user prompt
        usr_prompt = T(f"scenarios.qlib.prompts:{prompt_key}.user").r(
            hypothesis_text=hypothesis_text,
            task_details=tasks_factors,
            combined_result=combined_result,
        )

        # Call the LLM with strict JSON schema validation (retries on malformed output)
        response_json = _call_feedback_llm_with_validation(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            required_keys=FACTOR_FEEDBACK_REQUIRED_KEYS,
            bool_key=FACTOR_FEEDBACK_BOOL_KEY,
        )

        # Extract fields from the validated JSON response
        observations = response_json["Observations"]
        hypothesis_evaluation = response_json["Feedback for Hypothesis"]
        new_hypothesis = response_json["New Hypothesis"]
        reason = response_json["Reasoning"]
        llm_decision = convert2bool(response_json["Replace Best Result"])

        # Hard referee gate: never replace SOTA on reward-hacking signals
        gate_passed, gate_msg = evaluate_sota_gate(current_result, sota_result)
        decision = bool(llm_decision and gate_passed)
        if not gate_passed:
            reason = f"{reason} [SOTA Gate Blocked: {gate_msg}]"

        return HypothesisFeedback(
            observations=observations,
            hypothesis_evaluation=hypothesis_evaluation,
            new_hypothesis=new_hypothesis,
            reason=reason,
            decision=decision,
        )


class QlibModelExperiment2Feedback(Experiment2Feedback):
    def generate_feedback(self, exp: Experiment, trace: Trace) -> HypothesisFeedback:
        """
        Generate feedback for the given experiment and hypothesis.

        Args:
            exp (QlibModelExperiment): The experiment to generate feedback for.
            hypothesis (QlibModelHypothesis): The hypothesis to generate feedback for.
            trace (Trace): The trace of the experiment.

        Returns:
            HypothesisFeedback: The feedback generated for the given experiment and hypothesis.
        """
        hypothesis = exp.hypothesis
        logger.info("Generating feedback...")

        # Generate the system prompt
        if isinstance(self.scen, QlibQuantScenario):
            sys_prompt = T("scenarios.qlib.prompts:model_feedback_generation.system").r(
                scenario=self.scen.get_scenario_all_desc(action="model")
            )
        else:
            sys_prompt = T("scenarios.qlib.prompts:factor_feedback_generation.system").r(
                scenario=self.scen.get_scenario_all_desc()
            )

        # Generate the user prompt
        SOTA_hypothesis, SOTA_experiment = trace.get_sota_hypothesis_and_experiment()
        sota_result = SOTA_experiment.result if SOTA_hypothesis else None
        user_prompt = T("scenarios.qlib.prompts:model_feedback_generation.user").r(
            sota_hypothesis=SOTA_hypothesis,
            sota_task=SOTA_experiment.sub_tasks[0].get_task_information() if SOTA_hypothesis else None,
            sota_code=SOTA_experiment.sub_workspace_list[0].file_dict.get("model.py") if SOTA_hypothesis else None,
            sota_result=select_important_metrics(sota_result) if SOTA_hypothesis else None,
            hypothesis=hypothesis,
            exp=exp,
            exp_result=select_important_metrics(exp.result) if exp.result is not None else "execution failed",
        )

        # Single validated LLM call for hypothesis feedback (retries on malformed output)
        response_json_hypothesis = _call_feedback_llm_with_validation(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            required_keys=MODEL_FEEDBACK_REQUIRED_KEYS,
            bool_key=MODEL_FEEDBACK_BOOL_KEY,
        )
        observations = response_json_hypothesis["Observations"]
        hypothesis_evaluation = response_json_hypothesis["Feedback for Hypothesis"]
        new_hypothesis = response_json_hypothesis["New Hypothesis"]
        reason = response_json_hypothesis["Reasoning"]
        llm_decision = convert2bool(response_json_hypothesis["Decision"])

        # Hard referee gate shared with the factor branch: no reward-hacking replacements
        gate_passed, gate_msg = evaluate_sota_gate(exp.result, sota_result)
        decision = bool(llm_decision and gate_passed)
        if not gate_passed:
            reason = f"{reason} [SOTA Gate Blocked: {gate_msg}]"

        return HypothesisFeedback(
            observations=observations,
            hypothesis_evaluation=hypothesis_evaluation,
            new_hypothesis=new_hypothesis,
            reason=reason,
            decision=decision,
        )
