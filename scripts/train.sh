#!/bin/bash
# Two-phase distillation: pretraining corpus first, then instruction data.
#
# Phase 1 distills on The Pile with all three losses active; phase 2 switches to
# Nemotron and (by default) drops the KL and cosine terms, leaving cross-entropy.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

TEACHER="Qwen/Qwen3-4B-Instruct-2507"
DATASET="the_pile_and_nemotron_thinking_off"
SAVE_DIRECTORY="$EXPERIMENT_DIR/two_phase"
SEED=0

# Student initialization: keep every 2nd teacher layer, plus some layers at each
# end. How many at each end defaults to the teacher's family (llama 2/1, qwen and
# olmo 1/2); uncomment below to override.
ALTERNATE_EVERY_N_LAYERS=2
# FIRST_LAYERS_TO_KEEP=1
# LAST_LAYERS_TO_KEEP=2

MAX_LENGTH=1024
MAX_STEPS=533

# Phase boundaries. PHASE_1_STEPS + PHASE_2_STEPS should equal MAX_STEPS.
PHASE_1_STEPS=240
PHASE_2_STEPS=293

PHASE_1_BATCH_SIZE=2
PHASE_1_GRADIENT_ACCUMULATION_STEPS=256
PHASE_2_BATCH_SIZE=4
PHASE_2_GRADIENT_ACCUMULATION_STEPS=256

# Loss weights per phase.
PHASE_1_CROSS_ENTROPY_LOSS_WEIGHT=1.0
PHASE_1_KL_LOSS_WEIGHT=0.1
PHASE_1_COSINE_LOSS_WEIGHT=10.0
PHASE_2_CROSS_ENTROPY_LOSS_WEIGHT=1.0
PHASE_2_KL_LOSS_WEIGHT=0.0
PHASE_2_COSINE_LOSS_WEIGHT=0.0

torchrun --standalone --nnodes=1 --nproc-per-node="$NUM_GPUS" -m train.train \
    --teacher_model_name_or_path "$TEACHER" \
    --save_directory "$SAVE_DIRECTORY" \
    --dataset "$DATASET" \
    --fsdp_config "$TEACHER" \
    --teacher_fsdp True \
    --max_length "$MAX_LENGTH" \
    --max_steps "$MAX_STEPS" \
    --num_devices "$NUM_GPUS" \
    --alternate_every_n_layers "$ALTERNATE_EVERY_N_LAYERS" \
    --per_device_train_batch_size "$PHASE_1_BATCH_SIZE" \
    --gradient_accumulation_steps "$PHASE_1_GRADIENT_ACCUMULATION_STEPS" \
    --per_device_eval_batch_size 8 \
    --phase_1_steps "$PHASE_1_STEPS" \
    --phase_2_steps "$PHASE_2_STEPS" \
    --phase_1_batch_size "$PHASE_1_BATCH_SIZE" \
    --phase_1_gradient_accumulation_steps "$PHASE_1_GRADIENT_ACCUMULATION_STEPS" \
    --phase_2_batch_size "$PHASE_2_BATCH_SIZE" \
    --phase_2_gradient_accumulation_steps "$PHASE_2_GRADIENT_ACCUMULATION_STEPS" \
    --phase_1_cross_entropy_loss_weight "$PHASE_1_CROSS_ENTROPY_LOSS_WEIGHT" \
    --phase_1_kl_loss_weight "$PHASE_1_KL_LOSS_WEIGHT" \
    --phase_1_cosine_loss_weight "$PHASE_1_COSINE_LOSS_WEIGHT" \
    --phase_2_cross_entropy_loss_weight "$PHASE_2_CROSS_ENTROPY_LOSS_WEIGHT" \
    --phase_2_kl_loss_weight "$PHASE_2_KL_LOSS_WEIGHT" \
    --phase_2_cosine_loss_weight "$PHASE_2_COSINE_LOSS_WEIGHT" \
    --save_strategy steps \
    --save_steps 50 \
    --save_total_limit 1 \
    --save_phase_transition_checkpoint True \
    --report_to wandb \
    --seed "$SEED" \
    --run_name "train-$(basename "$TEACHER")-two-phase-seed-$SEED"
