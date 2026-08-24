"""
Evaluate intermediate models built by patching a distilled student with teacher
blocks, on generative benchmarks through vLLM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
from dotenv import load_dotenv
from vllm import LLM

from evaluate.system_prompts import SYSTEM_PROMPTS
from evaluate.tasks.aime import evaluate_aime
from evaluate.tasks.gsm8k import evaluate_gsm8k
from evaluate.tasks.humaneval_plus import evaluate_humaneval_plus
from evaluate.tasks.ifeval import evaluate_ifeval
from evaluate.tasks.livecodebench import evaluate_livecodebench
from evaluate.tasks.math500 import evaluate_math500
from evaluate.tasks.mbpp_plus import evaluate_mbpp_plus
from evaluate.tasks.mmlu_redux import evaluate_mmlu_redux
from evaluate.utils.utils import get_n_params, to_serializable
from patching.patch import build_intermediate_model

load_dotenv()


TASK_EVALUATORS = {
    "aime": evaluate_aime,
    "gsm8k": evaluate_gsm8k,
    "humaneval_plus": evaluate_humaneval_plus,
    "ifeval": evaluate_ifeval,
    "livecodebench": evaluate_livecodebench,
    "math500": evaluate_math500,
    "mbpp_plus": evaluate_mbpp_plus,
    "mmlu_redux": evaluate_mmlu_redux,
}

# Teacher families whose students are patched front-to-back by default.
FIRST_K_PATCHING_FAMILIES = ("llama", "olmo")

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_patch_first_k_layers(
    patch_first_k_layers: bool,
    teacher_name_or_path: str,
    overridden_families: frozenset = frozenset(),
) -> bool:
    """
    Apply the per-family default patching order.

    Llama and OLMo teachers patch from the first layers unless their override
    flag is passed, in which case ``patch_first_k_layers`` decides.
    """
    name = teacher_name_or_path.lower()
    for family in FIRST_K_PATCHING_FAMILIES:
        if family in name and family not in overridden_families:
            print(f"Using default patching order for {family} models (first k layers)")
            return True
    return patch_first_k_layers


@dataclass
class PatchSpec:
    """Everything needed to construct the intermediate model under evaluation."""

    teacher_name_or_path: str
    student_name_or_path: str
    num_layers_to_patch: int = 1
    patch_first_k_layers: bool = False
    dtype: torch.dtype = torch.bfloat16
    tokenizer_name_or_path: Optional[str] = None
    weight_delta_teacher: bool = False
    finetuned_teacher_name_or_path: Optional[str] = None
    weight_delta_student: bool = False
    untrained_student_base_name_or_path: Optional[str] = None
    untrained_student_finetuned_name_or_path: Optional[str] = None
    weight_delta_alpha: float = 1.0
    match_layers: str = "first"

    def build(self):
        """Build the intermediate model and its tokenizer."""
        print("Building intermediate model...")
        return build_intermediate_model(
            teacher_name_or_path=self.teacher_name_or_path,
            student_name_or_path=self.student_name_or_path,
            num_layers_to_patch=self.num_layers_to_patch,
            patch_first_k_layers=self.patch_first_k_layers,
            dtype=self.dtype,
            tokenizer_name_or_path=self.tokenizer_name_or_path,
            weight_delta_teacher=self.weight_delta_teacher,
            finetuned_teacher_name_or_path=self.finetuned_teacher_name_or_path,
            weight_delta_student=self.weight_delta_student,
            untrained_student_base_name_or_path=(
                self.untrained_student_base_name_or_path
            ),
            untrained_student_finetuned_name_or_path=(
                self.untrained_student_finetuned_name_or_path
            ),
            weight_delta_alpha=self.weight_delta_alpha,
            match_layers=self.match_layers,
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PatchSpec":
        return cls(
            teacher_name_or_path=args.teacher_model_name_or_path,
            student_name_or_path=args.student_model_name_or_path,
            num_layers_to_patch=args.num_layers_to_patch,
            patch_first_k_layers=args.patch_first_k_layers,
            dtype=DTYPE_MAP[args.dtype],
            tokenizer_name_or_path=args.tokenizer_name_or_path,
            weight_delta_teacher=args.weight_delta_teacher,
            finetuned_teacher_name_or_path=args.finetuned_teacher_model_name_or_path,
            weight_delta_student=args.weight_delta_student,
            untrained_student_base_name_or_path=args.untrained_student_base,
            untrained_student_finetuned_name_or_path=args.untrained_student_finetuned,
            weight_delta_alpha=args.weight_delta_alpha,
            match_layers=args.match_layers,
        )

    def describe(self) -> dict:
        """Record of the patching configuration, for the results file."""
        record = {
            "teacher": self.teacher_name_or_path,
            "student": self.student_name_or_path,
            "num_layers_to_patch": self.num_layers_to_patch,
            "patch_first_k_layers": self.patch_first_k_layers,
            "tokenizer_name_or_path": (
                self.tokenizer_name_or_path or self.teacher_name_or_path
            ),
        }
        if self.weight_delta_teacher:
            record["weight_delta_teacher"] = True
            record["finetuned_teacher"] = self.finetuned_teacher_name_or_path
            record["match_layers"] = self.match_layers
        if self.weight_delta_student:
            record["weight_delta_student"] = True
            record["untrained_student_base"] = (
                self.untrained_student_base_name_or_path
            )
            record["untrained_student_finetuned"] = (
                self.untrained_student_finetuned_name_or_path
            )
            record["weight_delta_alpha"] = self.weight_delta_alpha
        return record


def _parse_tasks(tasks: Union[str, List[str]]) -> List[str]:
    if isinstance(tasks, str):
        return [t.strip() for t in tasks.split(",")]
    return list(tasks)


def _flops_per_token(config, n_params: int, num_layers: int, context_len: int) -> float:
    """Approximate forward FLOPs per token for an autoregressive decoder."""
    d_attn = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    avg_context_len = min(context_len, config.max_position_embeddings) / 2
    return 2 * n_params + 2 * num_layers * avg_context_len * d_attn


def main(
    spec: PatchSpec,
    save_directory: str,
    tasks: Union[str, List[str]],
    split: str = "train",
    apply_chat_template: bool = True,
    max_new_tokens: int = 2048,
    min_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    limit: Optional[int] = None,
    vllm_tensor_parallel_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.9,
    vllm_max_model_len: int = 8192,
    use_system_prompts: bool = True,
    log_n_results: int = 0,
    enable_thinking: bool = True,
    seed: Optional[int] = None,
    livecodebench_release_version: str = "release_v6",
    livecodebench_only_new_since: Optional[str] = "release_v5",
) -> str:
    """
    Evaluate the intermediate model on generative benchmarks using vLLM.

    Args:
        spec: How to build the intermediate model.
        save_directory: Directory to write the results JSON into.
        tasks: Task name(s), comma-separated or a list.
        split: Dataset split to evaluate on.
        apply_chat_template: Whether to apply the tokenizer's chat template.
        max_new_tokens: Maximum tokens to generate.
        min_tokens: Minimum tokens before EOS may stop decoding.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling cutoff.
        min_p: Minimum probability threshold.
        presence_penalty: Presence penalty for repetition.
        limit: Cap on examples per task.
        vllm_tensor_parallel_size: vLLM tensor parallelism.
        vllm_gpu_memory_utilization: vLLM GPU memory fraction.
        vllm_max_model_len: vLLM max sequence length (KV cache sizing).
        use_system_prompts: Whether to use the per-task system prompts.
        log_n_results: Print this many samples per task (0 disables).
        enable_thinking: Whether to enable thinking in the chat template.
        seed: Sampling seed. None is non-deterministic.
        livecodebench_release_version: LiveCodeBench release tag.
        livecodebench_only_new_since: Restrict LiveCodeBench to problems added
            after this release.

    Returns:
        Path to the saved results file.
    """
    intermediate, tokenizer = spec.build()

    model_results = spec.describe()
    model_results["min_tokens"] = min_tokens
    model_results["parameters"] = get_n_params(intermediate)
    model_results["num_layers"] = intermediate.config.num_hidden_layers
    model_results["flops_per_token"] = _flops_per_token(
        intermediate.config,
        model_results["parameters"]["non_embedding_params"],
        model_results["num_layers"],
        max_new_tokens,
    )
    print(f"Final number of layers: {model_results['num_layers']}")

    # vLLM loads from disk, so the patched model is written to a temp directory.
    print("Saving intermediate model temporarily for vLLM...")
    temp_model_dir = tempfile.mkdtemp(prefix="vllm_eval_model_")
    intermediate.save_pretrained(temp_model_dir)
    tokenizer.save_pretrained(temp_model_dir)

    del intermediate
    gc.collect()
    torch.cuda.empty_cache()

    print("Loading model with vLLM...")
    llm = LLM(
        model=temp_model_dir,
        tensor_parallel_size=vllm_tensor_parallel_size,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        dtype=str(spec.dtype).replace("torch.", ""),
        trust_remote_code=True,
        max_model_len=vllm_max_model_len,
    )

    task_list = _parse_tasks(tasks)
    all_results = {}

    for task_name in task_list:
        if task_name not in TASK_EVALUATORS:
            print(f"Warning: Unknown task '{task_name}', skipping...")
            continue

        print(f"\nEvaluating on {task_name}...")
        try:
            extra_task_kwargs = {}
            if task_name == "livecodebench":
                extra_task_kwargs["release_version"] = livecodebench_release_version
                extra_task_kwargs["only_new_since_version"] = (
                    livecodebench_only_new_since
                )

            task_results = TASK_EVALUATORS[task_name](
                model=llm,
                tokenizer=tokenizer,
                split=split,
                apply_chat_template=apply_chat_template,
                max_new_tokens=max_new_tokens,
                min_tokens=min_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                limit=limit,
                system_prompt=(
                    SYSTEM_PROMPTS.get(task_name) if use_system_prompts else None
                ),
                log_n_results=log_n_results,
                enable_thinking=enable_thinking,
                seed=seed,
                **extra_task_kwargs,
            )
            all_results[task_name] = task_results
            score = task_results.get("accuracy", task_results.get("score", "N/A"))
            print(f"{task_name} results: {score}")
        except Exception as e:
            print(f"Error evaluating {task_name}: {e}")
            import traceback

            traceback.print_exc()
            all_results[task_name] = {"error": str(e)}

    model_results["results"] = all_results

    tasks_str = "_".join(task_list) if task_list else "all"
    out_file = os.path.join(
        save_directory,
        f"custom_eval_patch_first_{spec.patch_first_k_layers}"
        f"_n_layers_{model_results['num_layers']}_{tasks_str}.json",
    )
    os.makedirs(save_directory, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(model_results, f, default=to_serializable, indent=2)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    if os.path.exists(temp_model_dir):
        print(f"Cleaning up temporary model directory: {temp_model_dir}")
        shutil.rmtree(temp_model_dir)

    return out_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate patched intermediate models"
    )

    models = parser.add_argument_group("models")
    models.add_argument("--teacher_model_name_or_path", required=True)
    models.add_argument("--student_model_name_or_path", required=True)
    models.add_argument("--save_directory", required=True)
    models.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        default=None,
        help="Tokenizer/template path for prompt formatting. Defaults to the teacher.",
    )
    models.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=list(DTYPE_MAP),
        help="Data type used to load the model weights",
    )

    patching = parser.add_argument_group("patching")
    patching.add_argument(
        "--num_layers_to_patch",
        type=int,
        default=1,
        help="Number of student layers to patch with their teacher blocks",
    )
    patching.add_argument(
        "--patch_first_k_layers",
        action="store_true",
        default=False,
        help="Patch from the first student layers instead of the last",
    )
    patching.add_argument(
        "--override_llama_patching",
        action="store_true",
        help="Do not force first-k patching for llama teachers",
    )
    patching.add_argument(
        "--override_olmo_patching",
        action="store_true",
        help="Do not force first-k patching for olmo teachers",
    )

    delta = parser.add_argument_group("weight-delta transfer")
    delta.add_argument(
        "--weight_delta_teacher",
        action="store_true",
        default=False,
        help="Add the finetuned-minus-base teacher delta onto the student layers, "
        "then patch from the finetuned teacher",
    )
    delta.add_argument("--finetuned_teacher_model_name_or_path", type=str, default=None)
    delta.add_argument(
        "--weight_delta_student",
        action="store_true",
        default=False,
        help="Transfer the distillation delta learned against the base teacher "
        "onto an untrained student pruned from the finetuned teacher",
    )
    delta.add_argument(
        "--untrained_student_base",
        type=str,
        default=None,
        help="Untrained student pruned from the base teacher",
    )
    delta.add_argument(
        "--untrained_student_finetuned",
        type=str,
        default=None,
        help="Untrained student pruned from the finetuned teacher",
    )
    delta.add_argument(
        "--weight_delta_alpha",
        type=float,
        default=1.0,
        help="Scale on the student delta; 1.0 transfers it fully",
    )
    delta.add_argument(
        "--match_layers",
        type=str,
        default="first",
        choices=["first", "last", "average"],
        help="Which teacher layer of each block supplies the delta",
    )

    sampling = parser.add_argument_group("tasks and sampling")
    sampling.add_argument(
        "--tasks",
        required=True,
        help=f"Comma-separated list of tasks: {','.join(TASK_EVALUATORS)}",
    )
    sampling.add_argument("--split", type=str, default="train")
    sampling.add_argument(
        "--no_apply_chat_template",
        dest="apply_chat_template",
        action="store_false",
        default=True,
    )
    sampling.add_argument(
        "--no_use_system_prompts",
        dest="use_system_prompts",
        action="store_false",
        default=True,
    )
    sampling.add_argument("--enable_thinking", action="store_true", default=False)
    sampling.add_argument("--max_new_tokens", type=int, default=1024)
    sampling.add_argument(
        "--min_tokens",
        type=int,
        default=0,
        help="Minimum tokens to generate before EOS can stop decoding",
    )
    sampling.add_argument("--temperature", type=float, default=0.0)
    sampling.add_argument("--top_p", type=float, default=1.0)
    sampling.add_argument("--top_k", type=int, default=-1)
    sampling.add_argument("--min_p", type=float, default=0.0)
    sampling.add_argument("--presence_penalty", type=float, default=0.0)
    sampling.add_argument(
        "--limit", type=int, default=None, help="Limit examples per task"
    )
    sampling.add_argument(
        "--log_n_results",
        type=int,
        default=0,
        help="Number of results to print per task (0 disables)",
    )
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--livecodebench_release_version", type=str, default="release_v6")
    sampling.add_argument(
        "--livecodebench_only_new_since",
        type=str,
        default="release_v5",
        help="Restrict LiveCodeBench to problems added after this release",
    )

    vllm = parser.add_argument_group("vLLM")
    vllm.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    vllm.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.9)
    vllm.add_argument("--vllm_max_model_len", type=int, default=8192)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.weight_delta_teacher and args.finetuned_teacher_model_name_or_path is None:
        parser.error(
            "--finetuned_teacher_model_name_or_path is required when "
            "--weight_delta_teacher is set"
        )
    if args.weight_delta_student and (
        args.untrained_student_base is None or args.untrained_student_finetuned is None
    ):
        parser.error(
            "--untrained_student_base and --untrained_student_finetuned are "
            "required when --weight_delta_student is set"
        )
    if args.min_tokens < 0:
        parser.error("--min_tokens must be non-negative")
    if args.min_tokens > args.max_new_tokens:
        parser.error("--min_tokens cannot exceed --max_new_tokens")

    overridden_families = frozenset(
        family
        for family in FIRST_K_PATCHING_FAMILIES
        if getattr(args, f"override_{family}_patching", False)
    )
    args.patch_first_k_layers = resolve_patch_first_k_layers(
        patch_first_k_layers=args.patch_first_k_layers,
        teacher_name_or_path=args.teacher_model_name_or_path,
        overridden_families=overridden_families,
    )

    spec = PatchSpec.from_args(args)

    out_file = main(
        spec=spec,
        save_directory=args.save_directory,
        tasks=args.tasks,
        split=args.split,
        apply_chat_template=args.apply_chat_template,
        max_new_tokens=args.max_new_tokens,
        min_tokens=args.min_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        limit=args.limit,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        use_system_prompts=args.use_system_prompts,
        log_n_results=args.log_n_results,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
        livecodebench_release_version=args.livecodebench_release_version,
        livecodebench_only_new_since=(args.livecodebench_only_new_since or None),
    )

    print(f"\nResults saved to {out_file}")
