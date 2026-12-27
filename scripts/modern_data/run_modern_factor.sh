#!/usr/bin/env bash
# Run the "Ours" RD-Agent factor loop against the modern data snapshot (all M3 switches on).
set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONUNBUFFERED=1

export FACTOR_COSTEER_DATA_FOLDER="git_ignore_folder/modern_factor_data"
export FACTOR_COSTEER_DATA_FOLDER_DEBUG="git_ignore_folder/modern_factor_data_debug"
export qlib_provider_uri="$HOME/.qlib/qlib_data/cn_data_modern"
export MODERN_EVENT_DIGEST_PATH="git_ignore_folder/modern_factor_data/daily_event_digest.parquet"

# Split: train 2018-01-01 ~ 2022-12-31 / valid 2023-01-01 ~ 2023-12-31 / test 2024-01-01 ~ 2025-06-30
# NOTE: 2025-07-01 ~ 2026-12-24 is the Locked Holdout (never used for training or model selection).
export QLIB_FACTOR_TRAIN_START="2018-01-01"
export QLIB_FACTOR_TRAIN_END="2022-12-31"
export QLIB_FACTOR_VALID_START="2023-01-01"
export QLIB_FACTOR_VALID_END="2023-12-31"
export QLIB_FACTOR_TEST_START="2024-01-01"
export QLIB_FACTOR_TEST_END="2025-06-30"

# Portfolio construction defaults tuned for the 20-stock smoke library;
# pass TOPK=50 N_DROP=5 when running against the full 300-stock CSI300 snapshot.
export topk="${TOPK:-10}"
export n_drop="${N_DROP:-2}"

# All M3 toggles explicitly ON (default-Ours behaviour)
export RDAGENT_DEDUP_USE_ABS=1
export RDAGENT_DEDUP_THRESHOLD=0.75
export RDAGENT_ENABLE_SOTA_GATE=1
export RDAGENT_ENABLE_DRAWDOWN_ATTR=1
export RDAGENT_FEEDBACK_STRICT_SCHEMA=1

# Direct binary invocation (no `conda run` wrapper -> avoids pipe buffering deadlocks)
exec "${RDAGENT_BIN:-/home/spc/anaconda3/envs/rdagent/bin/rdagent}" fin_factor --loop-n "${1:-5}" "${@:2}"
