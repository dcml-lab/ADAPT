#!/bin/bash
# Shared configuration for the scripts in this directory.
# Edit these to match your environment, or export them beforehand to override.

# Repository root, so the scripts can be run from anywhere.
export REPO_ROOT=

# Where checkpoints and evaluation results are written.
export EXPERIMENT_DIR=
export RESULTS_DIR=

# GPUs to use, and how many.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NUM_GPUS="${NUM_GPUS:-$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")}"

# Weights & Biases. Set WANDB_MODE=disabled to turn off logging.
export WANDB_PROJECT=

cd "$REPO_ROOT"
