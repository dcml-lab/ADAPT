#!/bin/bash
# Weight-delta transfer: carry a distillation delta learned against a base
# teacher onto a student pruned from the finetuned teacher, with no training.
#
#   theta_transferred = theta_untrained_finetuned
#                       + alpha * (theta_student_base - theta_untrained_base)
#
# The transferred student is then patched with FINETUNED teacher blocks, so an
# instruct-family intermediate model is obtained without ever distilling against
# the instruct teacher.
#
# Prerequisites (see scripts/README.md):
#   1. train/save_untrained_student.py for both untrained students
#   2. train.sh distilled against the BASE teacher
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

BASE_TEACHER="Qwen/Qwen3-4B-Base"
FINETUNED_TEACHER="Qwen/Qwen3-4B-Instruct-2507"

# Student distilled against BASE_TEACHER.
STUDENT_BASE="$EXPERIMENT_DIR/two_phase/models/<base-distilled-student>"

# Untrained students pruned from each teacher. The suffix encodes the pruning
# config and must match what save_untrained_student.py wrote -- for a llama
# teacher that is first_2_last_1, not first_1_last_2.
UNTRAINED_DIR="$EXPERIMENT_DIR/untrained_student"
PRUNE_SUFFIX="initialization_every_2_first_1_last_2_random_False"
UNTRAINED_BASE="$UNTRAINED_DIR/$(basename "$BASE_TEACHER")_$PRUNE_SUFFIX"
UNTRAINED_FINETUNED="$UNTRAINED_DIR/$(basename "$FINETUNED_TEACHER")_$PRUNE_SUFFIX"

WEIGHT_DELTA_ALPHA=1.0
TASKS="mmlu_redux"
SEED=0
MAX_NEW_TOKENS=16384

MIN_NUM_LAYERS_TO_PATCH=1
MAX_NUM_LAYERS_TO_PATCH=17

SAVE_DIRECTORY="$RESULTS_DIR/eval/$TASKS/$(basename "$FINETUNED_TEACHER")/weight_delta_student/alpha_$WEIGHT_DELTA_ALPHA/seed_$SEED"

for NUM_LAYERS_TO_PATCH in $(seq "$MIN_NUM_LAYERS_TO_PATCH" "$MAX_NUM_LAYERS_TO_PATCH"); do
    python3 -m evaluate.evaluate \
        --teacher_model_name_or_path "$FINETUNED_TEACHER" \
        --student_model_name_or_path "$STUDENT_BASE" \
        --weight_delta_student \
        --untrained_student_base "$UNTRAINED_BASE" \
        --untrained_student_finetuned "$UNTRAINED_FINETUNED" \
        --weight_delta_alpha "$WEIGHT_DELTA_ALPHA" \
        --save_directory "$SAVE_DIRECTORY" \
        --tasks "$TASKS" \
        --num_layers_to_patch "$NUM_LAYERS_TO_PATCH" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --temperature 0.7 --top_p 0.8 --top_k 20 --min_p 0.0 \
        --presence_penalty 0.5 \
        --seed "$SEED" \
        --log_n_results 10
done
