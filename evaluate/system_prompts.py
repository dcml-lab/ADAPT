"""System prompts for each benchmark task."""

_MATH_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}"
)
_MULTIPLE_CHOICE_PROMPT = (
    "Please reason step by step, and select the answer from the given choices "
    "A, B, C, or D. Respond only with the letter of the correct answer, from A "
    "to D, not with the answer itself. Put the index of the correct answer "
    "within \\boxed{}."
)
_CODE_PROMPT_PREFIX = "You are an expert Python programmer."

SYSTEM_PROMPTS = {
    "gsm8k": _MATH_PROMPT,
    "math500": _MATH_PROMPT,
    "aime": _MATH_PROMPT,
    "mmlu_redux": _MULTIPLE_CHOICE_PROMPT,
    "humaneval_plus": (
        f"{_CODE_PROMPT_PREFIX} Complete the given function. Return the "
        "complete, self-contained implementation (including the function "
        "signature and any needed imports) inside a single ```python ... ``` "
        "code block, and nothing else."
    ),
    "mbpp_plus": (
        f"{_CODE_PROMPT_PREFIX} Write a Python function that solves the "
        "described task and satisfies the given assertion(s). Return the "
        "complete, self-contained implementation (including any needed imports) "
        "inside a single ```python ... ``` code block, and nothing else."
    ),
    "livecodebench": (
        f"{_CODE_PROMPT_PREFIX} Read the problem carefully and write a correct, "
        "efficient solution. Return your final program inside a single "
        "```python ... ``` code block."
    ),
}
