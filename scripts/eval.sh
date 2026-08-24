#!/bin/bash
# Evaluate intermediate models over a range of patch counts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

TEACHER="Qwen/Qwen3-4B-Instruct-2507"
STUDENT="$EXPERIMENT_DIR/two_phase/models/<student-checkpoint>"

TASKS="mmlu_redux"
SEED=0
MAX_NEW_TOKENS=16384

# Recommended Qwen3 sampling settings.
TEMPERATURE=0.7
TOP_P=0.8
TOP_K=20
MIN_P=0.0
PRESENCE_PENALTY=0.5

MIN_NUM_LAYERS_TO_PATCH=1
MAX_NUM_LAYERS_TO_PATCH=17

SAVE_DIRECTORY="$RESULTS_DIR/eval/$TASKS/$(basename "$TEACHER")/seed_$SEED/max_len_$MAX_NEW_TOKENS"

for NUM_LAYERS_TO_PATCH in $(seq "$MIN_NUM_LAYERS_TO_PATCH" "$MAX_NUM_LAYERS_TO_PATCH"); do
    python3 -m evaluate.evaluate \
        --teacher_model_name_or_path "$TEACHER" \
        --student_model_name_or_path "$STUDENT" \
        --save_directory "$SAVE_DIRECTORY" \
        --tasks "$TASKS" \
        --num_layers_to_patch "$NUM_LAYERS_TO_PATCH" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --temperature "$TEMPERATURE" \
        --top_p "$TOP_P" \
        --top_k "$TOP_K" \
        --min_p "$MIN_P" \
        --presence_penalty "$PRESENCE_PENALTY" \
        --seed "$SEED" \
        --log_n_results 10
done
