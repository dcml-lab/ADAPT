"""LiveCodeBench (code generation) evaluation - greedy pass@1.

Uses the official LiveCodeBench harness (``lcb_runner``) for both dataset loading
(with proper decoding of the compressed private test cases) and the sandboxed
execution/grading. Generation uses the shared greedy ``batch_generate`` path, so
this reports greedy pass@1 (one completion per problem).

``lcb_runner`` is not on PyPI. Install the official repo into the environment, e.g.::

    pip install "git+https://github.com/LiveCodeBench/LiveCodeBench.git"

(or clone it and add it to PYTHONPATH). See requirements.txt for the note.
"""

from typing import Dict, List, Optional

from vllm import LLM
from transformers import AutoTokenizer

from evaluate.utils.utils import batch_generate
from evaluate.utils.code_execution import extract_code, strip_thinking


_LCB_IMPORT_HINT = (
    "LiveCodeBench requires the official `lcb_runner` package, which is not on PyPI. "
    "Install it with:\n"
    '    pip install "git+https://github.com/LiveCodeBench/LiveCodeBench.git"\n'
    "or clone https://github.com/LiveCodeBench/LiveCodeBench and add it to PYTHONPATH."
)


def _build_prompt(question_content: str, starter_code: str) -> str:
    """Build a LiveCodeBench code-generation prompt.

    Follows the two official formats: call-based (a starter function is provided)
    vs stdin/stdout (the program must read input and print output).
    """
    if starter_code and starter_code.strip():
        return (
            "You will be given a question (problem specification) and will generate a "
            "correct Python program that matches the specification and passes all tests.\n\n"
            f"Question:\n{question_content}\n\n"
            "You will use the following starter code to write the solution to the problem "
            "and enclose your code within a ```python ... ``` block:\n"
            f"```python\n{starter_code}\n```"
        )
    return (
        "You will be given a question (problem specification) and will generate a correct "
        "Python program that matches the specification and passes all tests.\n\n"
        f"Question:\n{question_content}\n\n"
        "Read the inputs from stdin and write the answer to stdout (do not directly test on "
        "the sample inputs). Enclose your code within a ```python ... ``` block."
    )


def evaluate_livecodebench(
    model: LLM,
    tokenizer: AutoTokenizer,
    split: str = "train",
    apply_chat_template: bool = True,
    max_new_tokens: int = 4096,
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
    release_version: str = "release_v6",
    only_new_since_version: Optional[str] = "release_v5",
    num_process_evaluate: int = 12,
    eval_timeout: int = 6,
) -> Dict:
    """
    Evaluate model on LiveCodeBench code generation with greedy pass@1.

    Args:
        model: The vLLM LLM model
        tokenizer: The tokenizer
        split: Unused (LiveCodeBench uses release_version); kept for signature parity
        apply_chat_template: Whether to apply chat template
        max_new_tokens: Maximum tokens to generate (LCB problems/solutions are long)
        min_tokens: Minimum tokens to generate before EOS can stop decoding
        temperature: Sampling temperature (0.0 = greedy pass@1)
        top_p: Top-p (nucleus) sampling parameter
        top_k: Top-k sampling parameter
        min_p: Minimum probability threshold for sampling
        presence_penalty: Presence penalty for repetition
        limit: Limit number of examples
        system_prompt: Optional system prompt (see SYSTEM_PROMPTS["livecodebench"])
        log_n_results: Number of results to log
        enable_thinking: Whether to enable thinking
        seed: Random seed for sampling reproducibility
        selected_indices: Optional explicit subset of problem indices
        release_version: LiveCodeBench release tag (e.g. "release_v6")
        only_new_since_version: If set (e.g. "release_v5"), keep only the problems
            that are new in `release_version` relative to that earlier release
            (LiveCodeBench releases are cumulative). Set to None/"" to use the full
            release. This avoids evaluating on the full 1000+ problem set.
        num_process_evaluate: Parallel worker processes for the LCB execution harness
        eval_timeout: Per-test-case execution timeout (seconds)
    Returns:
        Dictionary with pass@1 (aliased to "accuracy") and detailed results
    """
    try:
        from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
        from lcb_runner.evaluation import codegen_metrics
    except ImportError as e:  # pragma: no cover - depends on optional install
        raise ImportError(_LCB_IMPORT_HINT) from e

    print(f"Loading LiveCodeBench dataset ({release_version})...")
    problems = load_code_generation_dataset(release_version=release_version)

    # LiveCodeBench releases are cumulative. To avoid evaluating on the full 1000+
    # problem set, optionally keep only the problems that are new relative to an
    # earlier release (diff on question_id). Only the lightweight question_id column
    # of the earlier release is loaded here.
    if only_new_since_version:
        from datasets import load_dataset

        prev = load_dataset(
            "livecodebench/code_generation_lite",
            split="test",
            version_tag=only_new_since_version,
            trust_remote_code=True,
        )
        prev_ids = set(prev["question_id"])
        before = len(problems)
        problems = [p for p in problems if p.question_id not in prev_ids]
        print(
            f"Filtered to {len(problems)} problems new in {release_version} "
            f"vs {only_new_since_version} (from {before} total)."
        )

    if selected_indices is not None:
        problems = [problems[i] for i in selected_indices]
    elif limit:
        problems = problems[: min(limit, len(problems))]

    prompts = [
        _build_prompt(p.question_content, getattr(p, "starter_code", "") or "")
        for p in problems
    ]

    print(f"Evaluating on {len(prompts)} LiveCodeBench problems...")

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

    # Extract code and shape inputs for the LCB grader:
    #   eval_samples: one per problem (with decoded public+private test cases)
    #   generations: list-of-lists (one candidate per problem for greedy pass@1)
    codes = [extract_code(strip_thinking(r)) for r in responses]
    eval_samples = [p.get_evaluation_sample() for p in problems]
    generations = [[c] for c in codes]

    print("Grading LiveCodeBench solutions (sandboxed execution)...")
    metrics, eval_results, _ = codegen_metrics(
        eval_samples,
        generations,
        k_list=[1],
        num_process_evaluate=num_process_evaluate,
        timeout=eval_timeout,
    )

    # LCB reports pass@1 as a percentage; normalize to a [0, 1] fraction.
    pass_at_1 = metrics.get("pass@1", 0.0)
    if pass_at_1 > 1.0:
        pass_at_1 = pass_at_1 / 100.0

    # Per-problem correctness (greedy: a single candidate). eval_results[i][0] is the
    # per-test-case result list for problem i; the candidate passes iff every entry is
    # truthy (== 1 / True). Fall back gracefully if the structure is unexpected.
    def _passed(idx: int) -> bool:
        try:
            per_tests = eval_results[idx][0]
            return len(per_tests) > 0 and all(x == True for x in per_tests)  # noqa: E712
        except Exception:
            return False

    correct = 0
    difficulty_stats: Dict[str, Dict[str, int]] = {}
    results = []
    for i, (problem, response) in enumerate(zip(problems, responses)):
        is_correct = _passed(i)
        if is_correct:
            correct += 1

        difficulty = str(getattr(problem, "difficulty", "unknown"))
        d = difficulty_stats.setdefault(difficulty, {"correct": 0, "total": 0})
        d["total"] += 1
        if is_correct:
            d["correct"] += 1

        results.append({
            "question_id": getattr(problem, "question_id", None),
            "platform": str(getattr(problem, "platform", "")),
            "difficulty": difficulty,
            "problem": problem.question_content,
            "formatted_problem": formatted_prompts[i],
            "raw_response": response,
            "extracted_code": codes[i],
            "correct": is_correct,
        })

    total = len(results)
    by_difficulty = {
        k: {
            "accuracy": v["correct"] / v["total"] if v["total"] else 0.0,
            "correct": v["correct"],
            "total": v["total"],
        }
        for k, v in sorted(difficulty_stats.items())
    }

    return {
        "accuracy": pass_at_1,
        "pass@1": pass_at_1,
        "correct": correct,
        "total": total,
        "total_tokens_generated": total_tokens_generated,
        "release_version": release_version,
        "by_difficulty": by_difficulty,
        "samples": results[: min(log_n_results, len(results))],
    }
