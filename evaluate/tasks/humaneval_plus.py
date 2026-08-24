"""HumanEval+ evaluation - EvalPlus's hardened HumanEval (greedy pass@1).

Uses the ``evalplus`` library for both the problem set and the sandboxed
execution/grading. Generation uses the shared greedy ``batch_generate`` path,
so this reports greedy pass@1 (one completion per problem).
"""

from typing import Dict, List, Optional

from vllm import LLM
from transformers import AutoTokenizer

from evaluate.utils.utils import batch_generate
from evaluate.utils.code_execution import extract_solution
from evaluate.utils.grade_evalplus import grade_via_subprocess


def evaluate_humaneval_plus(
    model: LLM,
    tokenizer: AutoTokenizer,
    split: str = "train",
    apply_chat_template: bool = True,
    max_new_tokens: int = 1024,
    min_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    limit: Optional[int] = None,
    system_prompt: Optional[str] = None,
    log_n_results: int = 100,
    enable_thinking: bool = True,
    seed: Optional[int] = None,
    selected_indices: Optional[List[int]] = None,
) -> Dict:
    """
    Evaluate model on HumanEval+ (EvalPlus) with greedy pass@1.

    Args:
        model: The vLLM LLM model
        tokenizer: The tokenizer
        split: Unused (HumanEval+ has a single test set); kept for signature parity
        apply_chat_template: Whether to apply chat template
        max_new_tokens: Maximum tokens to generate
        min_tokens: Minimum tokens to generate before EOS can stop decoding
        temperature: Sampling temperature (0.0 = greedy pass@1)
        top_p: Top-p (nucleus) sampling parameter
        top_k: Top-k sampling parameter
        min_p: Minimum probability threshold for sampling
        presence_penalty: Presence penalty for repetition
        limit: Limit number of examples
        system_prompt: Optional system prompt (see SYSTEM_PROMPTS["humaneval_plus"])
        log_n_results: Number of results to log
        enable_thinking: Whether to enable thinking
        seed: Random seed for sampling reproducibility
        selected_indices: Optional explicit subset of problem indices
    Returns:
        Dictionary with pass@1 (aliased to "accuracy") and detailed results
    """
    from evalplus.data import get_human_eval_plus

    print("Loading HumanEval+ dataset...")
    problems_dict = get_human_eval_plus()
    task_ids = list(problems_dict.keys())

    if selected_indices is not None:
        task_ids = [task_ids[i] for i in selected_indices]
    elif limit:
        task_ids = task_ids[: min(limit, len(task_ids))]

    problems = [problems_dict[tid] for tid in task_ids]

    # Build prompts: present the function stub, let the system prompt drive formatting.
    prompts = [
        f"Complete the following Python function:\n\n```python\n{p['prompt']}\n```"
        for p in problems
    ]

    print(f"Evaluating on {len(prompts)} HumanEval+ problems...")

    formatted_prompts, responses, token_counts = batch_generate(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        apply_chat_template=apply_chat_template,
        max_new_tokens=max_new_tokens,
        min_tokens=min_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        seed=seed,
    )

    total_tokens_generated = sum(token_counts)

    # Extract candidate solutions, then grade them in a *separate* GPU-less
    # process. EvalPlus sandboxes untrusted code with multiprocessing fork(), and
    # forking this CUDA/vLLM process deadlocks; grade_via_subprocess sidesteps
    # that by grading in an interpreter that never touched the GPU. See
    # evaluate/utils/grade_evalplus.py.
    solutions = [
        extract_solution(response, entrypoint=problem["entry_point"])
        for problem, response in zip(problems, responses)
    ]
    samples = [
        {"task_id": tid, "solution": sol} for tid, sol in zip(task_ids, solutions)
    ]

    print("Grading HumanEval+ solutions in isolated subprocess...", flush=True)
    graded = grade_via_subprocess("humaneval", samples)

    base_correct = 0
    plus_correct = 0
    results = []

    for i, (tid, problem, response, solution) in enumerate(
        zip(task_ids, problems, responses, solutions)
    ):
        grade = graded.get(tid, {"base_correct": False, "plus_correct": False})
        base_pass = grade["base_correct"]
        plus_pass = grade["plus_correct"]

        if base_pass:
            base_correct += 1
        if plus_pass:
            plus_correct += 1

        results.append({
            "task_id": tid,
            "problem": problem["prompt"],
            "formatted_problem": formatted_prompts[i],
            "entry_point": problem["entry_point"],
            "raw_response": response,
            "extracted_solution": solution,
            "base_correct": base_pass,
            "plus_correct": plus_pass,
        })

    total = len(results)
    base_pass_at_1 = base_correct / total if total else 0.0
    plus_pass_at_1 = plus_correct / total if total else 0.0

    # Headline metric is the hardened (plus) pass@1; alias to "accuracy" for the dispatcher.
    return {
        "accuracy": plus_pass_at_1,
        "pass@1": plus_pass_at_1,
        "base_pass@1": base_pass_at_1,
        "correct": plus_correct,
        "total": total,
        "total_tokens_generated": total_tokens_generated,
        "samples": results[: min(log_n_results, len(results))],
    }
