"""
Save an untrained student pruned from a teacher.

Weight-delta transfer needs a pruned-but-untrained student for each of the two
teachers it bridges: one pruned from the base teacher and one from the finetuned
teacher. This script produces them, writing the same ``student_config.json``
layout that ``patching.patch.build_intermediate_model`` reads.
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from train.model_args import resolve_layer_init
from train.train import get_layer_mappings, prepare_student


def build_output_dir(save_directory: str, args: argparse.Namespace) -> str:
    """Mirror the naming convention used by ``train.train.create_model_out_str``."""
    model_str = args.teacher_model_name_or_path.split("/")[-1]
    return os.path.join(
        save_directory,
        f"{model_str}_initialization_every_{args.alternate_every_n_layers}"
        f"_first_{args.first_layers_to_keep}_last_{args.last_layers_to_keep}"
        f"_random_{args.random_initialization}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher_model_name_or_path",
        type=str,
        required=True,
        help="Teacher to prune the student from.",
    )
    parser.add_argument(
        "--save_directory",
        type=str,
        required=True,
        help="Directory to write the untrained student into. A subdirectory "
        "named after the teacher and pruning configuration is created inside it.",
    )
    parser.add_argument(
        "--alternate_every_n_layers",
        type=int,
        default=2,
        help="Keep every n-th teacher layer between the first and last kept layers.",
    )
    parser.add_argument(
        "--first_layers_to_keep",
        type=int,
        default=None,
        help="Number of initial teacher layers to keep. Defaults per teacher "
        "family: 2 for llama, 1 for qwen and olmo.",
    )
    parser.add_argument(
        "--last_layers_to_keep",
        type=int,
        default=None,
        help="Number of final teacher layers to keep. Defaults per teacher "
        "family: 1 for llama, 2 for qwen and olmo.",
    )
    parser.add_argument(
        "--random_initialization",
        action="store_true",
        help="Initialize with random weights instead of copying the teacher's.",
    )
    args = parser.parse_args()

    # Must match the pruning config of the student it will be paired with.
    args.first_layers_to_keep, args.last_layers_to_keep = resolve_layer_init(
        args.teacher_model_name_or_path,
        args.first_layers_to_keep,
        args.last_layers_to_keep,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_name_or_path)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    _, layers_to_cut = get_layer_mappings(
        first_layers_to_keep=args.first_layers_to_keep,
        last_layers_to_keep=args.last_layers_to_keep,
        alternate_every_n_layers=args.alternate_every_n_layers,
        num_layers=teacher.config.num_hidden_layers,
    )

    student = prepare_student(
        teacher_model=teacher,
        layers_to_cut=layers_to_cut,
        random_initialization=args.random_initialization,
    )

    out_dir = build_output_dir(args.save_directory, args)
    os.makedirs(out_dir, exist_ok=True)

    student_config = {
        "init_teacher_model_name_or_path": args.teacher_model_name_or_path,
        "pruned_teacher_layers": layers_to_cut,
        "copied_teacher_layers": [
            layer
            for layer in range(teacher.config.num_hidden_layers)
            if layer not in layers_to_cut
        ],
    }
    with open(os.path.join(out_dir, "student_config.json"), "w") as f:
        json.dump(student_config, f)

    student.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved untrained student to: {out_dir}")


if __name__ == "__main__":
    main()
