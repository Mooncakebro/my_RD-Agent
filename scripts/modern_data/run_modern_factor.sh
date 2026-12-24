#!/usr/bin/env bash
# Run the RD-Agent factor loop against the *modern* data snapshot.
# All new env vars have safe defaults; unset them to fall back to the original cn_data setup.
set -euo pipefail

cd "$(dirname "$0")/../.."

export FACTOR_COSTEER_DATA_FOLDER="git_ignore_folder/modern_factor_data"
export FACTOR_COSTEER_DATA_FOLDER_DEBUG="git_ignore_folder/modern_factor_data_debug"
export qlib_provider_uri="$HOME/.qlib/qlib_data/cn_data_modern"
export MODERN_EVENT_DIGEST_PATH="git_ignore_folder/modern_factor_data/daily_event_digest.parquet"
export QLIB_FACTOR_DEDUP_THRESHOLD="0.75"
export QLIB_STRICT_SOTA_GATE="true"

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

exec conda run -n rdagent rdagent fin_factor --loop-n "${1:-1}"
