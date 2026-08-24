"""Standalone EvalPlus grader (runs in a CUDA-free process).

EvalPlus executes untrusted generated code via ``multiprocessing.Process`` with
the default ``fork`` start method. Forking a process that has already initialized
CUDA/vLLM is unsafe: CUDA/NCCL register ``pthread_atfork`` handlers, and when a
background GPU thread holds a lock at fork time the ``fork()`` (or the child
touching an inherited-locked mutex) deadlocks in a way ``SIGKILL`` cannot reap.
That is why running HumanEval+/MBPP+ grading in the same process as the vLLM
model hangs indefinitely after generation finishes.

The fix is to grade in an interpreter that never touched the GPU. This module is
used two ways:

  * imported: :func:`grade_samples` grades an in-memory list of samples. Only
    safe to call from a process that has NOT initialized CUDA.
  * CLI / :func:`grade_via_subprocess`: spins up a fresh, GPU-less interpreter to
    do the grading, so the task evaluators can call it straight from the vLLM
    process without risk.

Grading is parallelized across problems (``ProcessPoolExecutor``, fork context)
and uses ``fast_check=True`` so a wrong solution bails on its first failing test
input instead of running the entire (large) hardened suite. Both are safe: the
pass/fail verdict is identical to the sequential/full-check path.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

# Per-check wall-clock backstop (seconds). EvalPlus's per-input SIGALRM handles
# most cases; this bounds the pathological ones (e.g. code that swallows the
# alarm). Default matches --timeout below.
DEFAULT_TIMEOUT_PER_TASK = 30

# Populated once in the parent before the worker pool forks; inherited by workers
# via copy-on-write so the (large) problem/ground-truth dicts are never pickled.
_PROBLEMS: Optional[dict] = None
_EXPECTED: Optional[dict] = None
_DATASET: Optional[str] = None


def _patch_evalplus_timeout(seconds: int) -> None:
    """Give EvalPlus a real per-check timeout backstop.

    EvalPlus computes ``min(os.getenv("EVALPLUS_TIMEOUT_PER_TASK", 60), ...)``,
    which raises ``TypeError`` when the env var is set (str vs float). Patch
    ``os.getenv`` so that one key returns an int, letting us lower the 60s
    default to ``seconds`` without tripping the bug. Applied in the parent before
    the pool forks, so workers inherit it.
    """
    if getattr(os.getenv, "_evalplus_patched", False):
        return

    _orig_getenv = os.getenv

    def getenv(key, default=None):  # type: ignore[override]
        if key == "EVALPLUS_TIMEOUT_PER_TASK":
            return seconds
        return _orig_getenv(key, default)

    getenv._evalplus_patched = True  # type: ignore[attr-defined]
    os.getenv = getenv  # type: ignore[assignment]


def _grade_one(item):
    """Grade a single ``(index, task_id, solution)`` against its problem.

    Runs in a fork-inherited worker; reads the module-global problem/ground-truth
    dicts. Never raises: on any error the solution is scored as failing.
    """
    i, tid, solution = item
    try:
        from evalplus.evaluate import check_correctness, PASS

        problem = _PROBLEMS[tid]
        res = check_correctness(
            _DATASET,
            i,
            problem,
            solution,
            _EXPECTED[tid],
            fast_check=True,  # stop at first failing input; verdict unchanged
            identifier=tid,
            min_time_limit=1.0,
            gt_time_limit_factor=4.0,
        )
        base_pass = res["base"][0] == PASS
        # A problem counts as "plus"-correct only if it also passes the base tests.
        plus_pass = base_pass and res.get("plus", (None,))[0] == PASS
    except BaseException:
        base_pass = plus_pass = False
    return tid, {"base_correct": bool(base_pass), "plus_correct": bool(plus_pass)}


def _resolve_num_workers(num_workers: Optional[int], n_items: int) -> int:
    if num_workers is None or num_workers <= 0:
        # Honour the Slurm CPU allocation; fall back to half the visible cores.
        num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or max(
            1, (os.cpu_count() or 2) // 2
        )
    return max(1, min(num_workers, n_items))


def grade_samples(
    dataset: str,
    samples: List[dict],
    num_workers: Optional[int] = None,
    timeout_per_task: int = DEFAULT_TIMEOUT_PER_TASK,
) -> Dict[str, dict]:
    """Grade ``{"task_id", "solution"}`` samples with EvalPlus, in parallel.

    Returns ``{task_id: {"base_correct": bool, "plus_correct": bool}}``.

    MUST run in a process that has not initialized CUDA (see module docstring);
    use :func:`grade_via_subprocess` from any process that owns a vLLM model.
    """
    global _PROBLEMS, _EXPECTED, _DATASET

    _patch_evalplus_timeout(timeout_per_task)

    if dataset == "humaneval":
        from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
        from evalplus.evaluate import get_groundtruth

        _PROBLEMS = get_human_eval_plus()
        _EXPECTED = get_groundtruth(_PROBLEMS, get_human_eval_plus_hash(), [])
    elif dataset == "mbpp":
        from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash
        from evalplus.evaluate import get_groundtruth, MBPP_OUTPUT_NOT_NONE_TASKS

        _PROBLEMS = get_mbpp_plus()
        _EXPECTED = get_groundtruth(
            _PROBLEMS, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset!r} (expected 'humaneval' or 'mbpp')")

    _DATASET = dataset

    items = [(i, s["task_id"], s["solution"]) for i, s in enumerate(samples)]
    n_workers = _resolve_num_workers(num_workers, len(items))

    graded: Dict[str, dict] = {}

    if n_workers == 1:
        for done, item in enumerate(items, 1):
            tid, g = _grade_one(item)
            graded[tid] = g
            if done % 25 == 0 or done == len(items):
                print(f"  graded {done}/{len(items)}", flush=True)
        return graded

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    print(
        f"  grading {len(items)} problems with {n_workers} workers "
        f"(fast_check, {timeout_per_task}s/check)...",
        flush=True,
    )
    # Explicit fork context: workers inherit the loaded problem/ground-truth dicts
    # (and the os.getenv patch) via copy-on-write instead of pickling them. Safe
    # here because this process never initialized CUDA.
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        future_to_tid = {ex.submit(_grade_one, item): item[1] for item in items}
        done = 0
        for fut in as_completed(future_to_tid):
            try:
                tid, g = fut.result()
            except BaseException:
                tid = future_to_tid[fut]
                g = {"base_correct": False, "plus_correct": False}
            graded[tid] = g
            done += 1
            if done % 25 == 0 or done == len(items):
                print(f"  graded {done}/{len(items)}", flush=True)

    return graded


def grade_via_subprocess(
    dataset: str,
    samples: List[dict],
    num_workers: Optional[int] = None,
    timeout_per_task: int = DEFAULT_TIMEOUT_PER_TASK,
) -> Dict[str, dict]:
    """Grade ``samples`` in a fresh GPU-less subprocess.

    Safe to call from the vLLM process: the grading (and therefore EvalPlus's
    fork-based sandbox) happens in an interpreter that never initializes CUDA.
    Raises ``subprocess.CalledProcessError`` if grading fails (fail fast rather
    than hang).
    """
    with tempfile.TemporaryDirectory() as tmp:
        samples_path = os.path.join(tmp, "samples.jsonl")
        output_path = os.path.join(tmp, "graded.json")

        with open(samples_path, "w") as f:
            for s in samples:
                f.write(
                    json.dumps({"task_id": s["task_id"], "solution": s["solution"]})
                    + "\n"
                )

        env = dict(os.environ)
        # Belt and suspenders: guarantee the grader never sees a GPU.
        env["CUDA_VISIBLE_DEVICES"] = ""

        cmd = [
            sys.executable,
            "-m",
            "evaluate.utils.grade_evalplus",
            "--dataset",
            dataset,
            "--samples",
            samples_path,
            "--output",
            output_path,
            "--timeout",
            str(timeout_per_task),
        ]
        if num_workers is not None:
            cmd += ["--workers", str(num_workers)]

        subprocess.run(cmd, check=True, env=env)

        with open(output_path) as f:
            return json.load(f)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["humaneval", "mbpp"])
    parser.add_argument("--samples", required=True, help="Input JSONL of {task_id, solution}")
    parser.add_argument("--output", required=True, help="Output JSON of per-task pass flags")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel grading workers (0 = auto: SLURM_CPUS_PER_TASK or cpu_count//2)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_PER_TASK,
        help=f"Per-check wall-clock backstop in seconds (default: {DEFAULT_TIMEOUT_PER_TASK})",
    )
    args = parser.parse_args()

    samples: List[dict] = []
    with open(args.samples) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    graded = grade_samples(
        args.dataset,
        samples,
        num_workers=args.workers,
        timeout_per_task=args.timeout,
    )

    with open(args.output, "w") as f:
        json.dump(graded, f)


if __name__ == "__main__":
    _main()
