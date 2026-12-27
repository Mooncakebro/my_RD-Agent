#!/usr/bin/env bash
# Vanilla (original) RD-Agent factor loop on the same modern market snapshot.
# Uses the 6-column isolated data slice and disables all M3 referee toggles so the
# original reward-hacking-prone runtime behaviour is reproduced for a fair A/B comparison.
set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONUNBUFFERED=1

export FACTOR_COSTEER_DATA_FOLDER="git_ignore_folder/vanilla_6col_factor_data"
export FACTOR_COSTEER_DATA_FOLDER_DEBUG="git_ignore_folder/vanilla_6col_factor_data_debug"
export qlib_provider_uri="$HOME/.qlib/qlib_data/cn_data_modern"

# Same Train / Valid / Test split as the Ours run (Locked Holdout 2025-07-01 ~ 2026-12-24 untouched)
export QLIB_FACTOR_TRAIN_START="2018-01-01"
export QLIB_FACTOR_TRAIN_END="2022-12-31"
export QLIB_FACTOR_VALID_START="2023-01-01"
export QLIB_FACTOR_VALID_END="2023-12-31"
export QLIB_FACTOR_TEST_START="2024-01-01"
export QLIB_FACTOR_TEST_END="2025-06-30"

export topk="${TOPK:-10}"
export n_drop="${N_DROP:-2}"

# Explicitly disable every M3 referee toggle -> original vanilla behaviour
export RDAGENT_ENABLE_SOTA_GATE=0
export RDAGENT_DEDUP_USE_ABS=0
export RDAGENT_DEDUP_THRESHOLD=0.99
export RDAGENT_ENABLE_DRAWDOWN_ATTR=0
export RDAGENT_FEEDBACK_STRICT_SCHEMA=0
export RDAGENT_FEEDBACK_PROMPT_MODE=vanilla

exec "${RDAGENT_BIN:-/home/spc/anaconda3/envs/rdagent/bin/rdagent}" fin_factor --loop-n "${1:-5}" "${@:2}"
