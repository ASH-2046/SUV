#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

# NAVSIM v1 data, SAM 3 / DA3 labels and validation metric cache.
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$REPO_ROOT/../navsim-v1.1}"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/path/to/navsim_data}"
export LABEL_ROOT="${LABEL_ROOT:-/path/to/suv_labels}"
export METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-/path/to/navtrain_metric_cache}"

# Wan2.2 weights, reusable training index and text embeddings.
export CKPT_LOCAL_DIR="${CKPT_LOCAL_DIR:-$REPO_ROOT/SUV_ckpt}"
export TRAIN_CACHE_DIR="${TRAIN_CACHE_DIR:-$REPO_ROOT/runs/navtrain_cache}"
export TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-$TRAIN_CACHE_DIR/text}"
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/runs/suv_navsimv1}"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1

# Training uses one process per visible GPU. Override settings with e.g. batch_size=1.
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SUV_ATTN_IMPL="${SUV_ATTN_IMPL:-flex}"
exec "${PYTHON_BIN:-python}" -m experiments.navsimv1.run_training "$@"
