# Scripts

Plain bash wrappers around the two entrypoints. All of them source `env.sh`
first, so edit that once rather than each script.

| Script | What it does |
|---|---|
| `env.sh` | Shared config: repo root, output dirs, GPUs, W&B project |
| `train.sh` | Two-phase distillation (The Pile -> Nemotron) |
| `eval.sh` | Evaluate one task across a range of patch counts |
| `eval_weight_delta.sh` | Weight-delta transfer, evaluated with no training |

Each script has placeholder paths (`<student-checkpoint>`) that must be filled
in with your own checkpoints before running.

## Running on a cluster

These are ordinary shell scripts, not job submissions. To run under a scheduler,
wrap them — for example with SLURM:

```bash
sbatch --gres=gpu:4 --wrap="scripts/train.sh"
```

`env.sh` reads `CUDA_VISIBLE_DEVICES` from the environment, so a scheduler that
sets it will be respected automatically; `NUM_GPUS` is derived from it.

## Reproducing weight-delta transfer

Weight-delta transfer needs two untrained pruned students and one distilled
student. Build the untrained students first — this is cheap, no training:

```bash
for TEACHER in "Qwen/Qwen3-4B-Base" "Qwen/Qwen3-4B-Instruct-2507"; do
    python3 -m train.save_untrained_student \
        --teacher_model_name_or_path "$TEACHER" \
        --save_directory "$EXPERIMENT_DIR/untrained_student" \
        --alternate_every_n_layers 2
done
```

Then distill a student against the **base** teacher with `train.sh` (set
`TEACHER="Qwen/Qwen3-4B-Base"`), point `eval_weight_delta.sh` at the three
resulting directories, and run it. The pruning arguments must match across all
three, since the delta is applied parameter by parameter -- leaving
`--first_layers_to_keep` / `--last_layers_to_keep` unset keeps them consistent,
since both default from the teacher's family.

## Training data

`the_pile_and_nemotron_thinking_off` and `the_pile_and_nemotron_thinking` stream
from the Hugging Face hub and need no local files.

The two variants read different files from
`nvidia/Llama-Nemotron-Post-Training-Dataset`, because each holds only one side
of the `reasoning` column:

| Variant | File | `reasoning` |
|---|---|---|
| `thinking` | `SFT/math/math_v1.1.jsonl` (the `math` split) | `on` |
| `thinking_off` | `SFT/math/math_v1.jsonl` | `off` |

To train on a local Nemotron dump instead, point `ADAPT_NEMOTRON_JSONL` at a
JSONL file with the same schema (`input`, `output`, `reasoning`):

```bash
export ADAPT_NEMOTRON_JSONL=/path/to/nemotron_math.jsonl
```

## A note on phase steps

The two-phase mixture decides where to switch by counting examples, using
`phase_*_batch_size x phase_*_gradient_accumulation_steps x num_devices`. If
those differ between the dataset and the trainer, the data switch and the
trainer's phase transition will happen at different steps. `train.sh` passes the
same values to both; keep it that way when changing them.
