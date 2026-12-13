#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# NAVSIM devkit, raw data and label output. Labels go to LABEL_ROOT/<split>.
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$REPO_ROOT/../navsim-v1.1}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/path/to/navsim_data}"
export LABEL_ROOT="${LABEL_ROOT:-/path/to/suv_labels}"

# SAM 3 handles segmentation and tracking. DA3 estimates relative depth.
WEIGHTS="${WEIGHTS:-/path/to/teacher_weights}"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$WEIGHTS/sam3/sam3.pt}"
export DA3_PRETRAINED="${DA3_PRETRAINED:-$WEIGHTS/DA3-LARGE}"

# Use all visible GPUs by default. Uncomment to select specific GPUs.
# export CUDA_VISIBLE_DEVICES=0,1,2,3

exec "${PYTHON_BIN:-python}" -m experiments.labeling --multi-gpu "$@"
