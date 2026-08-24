"""Shared helpers for coding-benchmark evaluation (HumanEval+, MBPP+, LiveCodeBench).

These utilities only handle *extracting* code from model responses. Actual execution
and grading are delegated to the benchmark-specific libraries (``evalplus`` for
HumanEval+/MBPP+, the official ``lcb_runner`` harness for LiveCodeBench), which run
untrusted generated code inside their own sandboxed subprocesses.
"""

import regex as re
from typing import Optional

# Matches ```python ... ``` or ``` ... ``` fenced blocks (language tag optional).
_CODE_FENCE_RE = re.compile(
    r"```[ \t]*([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)


def strip_thinking(response: str) -> str:
    """Drop any reasoning trace so extraction only sees the final answer.

    Mirrors the handling in ``evaluate/tasks/ifeval.py`` (``split("</think>")[-1]``):
    for thinking models the useful output follows the final ``</think>`` tag.
    """
    if response is None:
        return ""
    return response.split("</think>")[-1].strip()


def extract_code(response: str) -> str:
    """Return the code from the last fenced block in ``response``.

    Prefers the last ```` ```python ```` block, then falls back to the last fenced
    block of any language, and finally to the whole (stripped) response when no fence
    is present. Returning the *last* block matches how instruct models typically emit
    their final solution after any explanatory prose.
    """
    if not response:
        return ""

    matches = list(_CODE_FENCE_RE.finditer(response))
    if matches:
        python_blocks = [m for m in matches if m.group(1).lower() in ("python", "py")]
        chosen = python_blocks[-1] if python_blocks else matches[-1]
        return chosen.group(2).strip()

    # No fenced block -- assume the response is already raw code.
    return response.strip()


def extract_solution(response: str, entrypoint: Optional[str] = None) -> str:
    """Extract a runnable solution from a model response for EvalPlus grading.

    Strips any thinking trace, pulls the fenced code block, then runs evalplus's
    ``sanitize`` to trim the block down to the target function/imports (best effort;
    falls back to the raw extracted code if sanitization yields nothing).
    """
    stripped = strip_thinking(response)
    code = extract_code(stripped)

    # If the response had no fenced block, `code` is the whole (prose/CoT) response
    # rather than a real solution -- this happens constantly when a reasoning trace
    # is truncated by max_model_len before it emits ```python. Running evalplus's
    # sanitize on such a large multi-line blob is pathologically slow (its dedup
    # pass is O(n^2) over lines -- ~50s on a truncated trace) and pointless, so
    # skip it. Likewise guard against oversized fenced blocks. In both cases the
    # raw text is returned and will simply fail grading fast.
    has_fence = bool(_CODE_FENCE_RE.search(stripped))
    if not has_fence or code.count("\n") > 2000 or len(code) > 100_000:
        return code

    try:
        from evalplus.sanitize import sanitize

        sanitized = sanitize(code, entrypoint=entrypoint)
        if sanitized and sanitized.strip():
            return sanitized
    except Exception:
        # sanitize is best-effort; fall back to the raw fenced code on any failure.
        pass
    return code
