"""Bounded Executable Tool Verification (`path_a/runtime/code_tool.py`).

Two strictly isolated, zero-leakage tools for Tier B consumer inference:
  1. `verify_and_repair_code`: Executes candidate Python against **VISIBLE prompt tests ONLY**
     (never hidden tests) and performs at most `max_repairs=1` error-conditioned repair turn.
  2. `solve_math_with_escalation`: Triggered ONLY on truncation or empty final answer; asks the
     model for a concise self-contained Python/SymPy script and executes it in an isolated
     `python -I` subprocess with strict wall-clock timeout.
"""
from __future__ import annotations

import subprocess
import sys
import time
from typing import Any, Callable

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import format_chat_prompt, greedy_generate


GenerateFn = Callable[[str, int], tuple[str, int, float]]


def _default_gen_fn(model: Any, tokenizer: Any) -> GenerateFn:
    def _fn(prompt_text: str, max_new_tokens: int) -> tuple[str, int, float]:
        return greedy_generate(model, tokenizer, prompt_text, max_new_tokens=max_new_tokens)

    return _fn


def verify_and_repair_code(
    model: Any,
    tokenizer: Any,
    task_prompt: str,
    initial_response: str,
    visible_tests: list[str],
    *,
    setup_code: str = "",
    max_new_tokens: int = 384,
    max_repairs: int = 1,
    timeout_s: float = 3.0,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Verify code against **visible prompt tests ONLY**, running at most `max_repairs` repair turn(s)."""
    t0 = time.perf_counter()
    gen_fn = generate_fn if generate_fn is not None else _default_gen_fn(model, tokenizer)

    initial_code = extract_python_code(initial_response)
    if not visible_tests:
        return {
            "final_code": initial_code,
            "final_response": initial_response,
            "initial_visible_pass": True,
            "final_visible_pass": True,
            "repaired": False,
            "tool_calls": 0,
            "extra_tokens": 0,
            "wall_s": round(time.perf_counter() - t0, 5),
            "initial_error": "",
            "final_error": "",
        }

    eval_init = evaluate_python_tests(
        initial_code, list(visible_tests), setup_code=setup_code, timeout_s=timeout_s
    )
    tool_calls = 1
    extra_tokens = 0
    best_code = initial_code
    best_response = initial_response
    best_eval = eval_init

    if eval_init["passed_all"] or max_repairs <= 0:
        return {
            "final_code": best_code,
            "final_response": best_response,
            "initial_visible_pass": bool(eval_init["passed_all"]),
            "final_visible_pass": bool(best_eval["passed_all"]),
            "repaired": False,
            "tool_calls": tool_calls,
            "extra_tokens": extra_tokens,
            "wall_s": round(time.perf_counter() - t0, 5),
            "initial_error": str(eval_init.get("error", "")),
            "final_error": str(best_eval.get("error", "")),
        }

    for _ in range(max_repairs):
        err_msg = str(best_eval.get("error", "") or "Failed visible assertion")
        tests_block = "\n".join(visible_tests)
        repair_user = (
            "Your previous Python solution failed a visible test. Fix the bug and output ONLY "
            "the corrected complete valid Python code inside a ```python``` block.\n\n"
            f"Original task:\n{task_prompt}\n\n"
            f"Previous code:\n```python\n{best_code}\n```\n\n"
            f"Visible test error:\n{err_msg}\n\n"
            f"Visible tests that MUST pass:\n{tests_block}"
        )
        repair_prompt = format_chat_prompt(tokenizer, repair_user) if tokenizer is not None else repair_user
        rep_txt, n_tok, _ = gen_fn(repair_prompt, max_new_tokens)
        extra_tokens += int(n_tok)
        rep_code = extract_python_code(rep_txt)
        rep_eval = evaluate_python_tests(
            rep_code, list(visible_tests), setup_code=setup_code, timeout_s=timeout_s
        )
        tool_calls += 1
        if rep_eval["passed_all"] or rep_eval["reward"] > best_eval["reward"]:
            best_code = rep_code
            best_response = rep_txt
            best_eval = rep_eval
        if best_eval["passed_all"]:
            break

    return {
        "final_code": best_code,
        "final_response": best_response,
        "initial_visible_pass": bool(eval_init["passed_all"]),
        "final_visible_pass": bool(best_eval["passed_all"]),
        "repaired": best_code != initial_code,
        "tool_calls": tool_calls,
        "extra_tokens": extra_tokens,
        "wall_s": round(time.perf_counter() - t0, 5),
        "initial_error": str(eval_init.get("error", "")),
        "final_error": str(best_eval.get("error", "")),
    }


def run_isolated_python_script(code: str, *, timeout_s: float = 3.0) -> dict[str, Any]:
    """Execute a bounded self-contained Python/SymPy calculation script in `python -I`."""
    if not code.strip():
        return {"ok": False, "stdout": "", "error": "EmptyScript"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            err = (proc.stderr or f"ExitCode {proc.returncode}").strip().splitlines()
            return {"ok": False, "stdout": out[:256], "error": (err[-1] if err else "RuntimeError")[:200]}
        return {"ok": bool(out), "stdout": out[:256], "error": "" if out else "EmptyOutput"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "error": "TimeoutExpired"}


def solve_math_with_escalation(
    model: Any,
    tokenizer: Any,
    problem_text: str,
    *,
    format_hint: str = "number",  # "number" | "math"
    max_new_tokens: int = 384,
    timeout_s: float = 3.0,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Escalate a truncated or unparseable math problem to a bounded Python/SymPy script."""
    t0 = time.perf_counter()
    gen_fn = generate_fn if generate_fn is not None else _default_gen_fn(model, tokenizer)

    user_msg = (
        "Write a short, self-contained Python script (standard library `math`/`fractions`/`itertools` "
        "or `sympy` if needed) that solves the math problem below and calls `print(answer)` as its "
        "ONLY output line. Output ONLY the code inside a ```python``` block.\n\n"
        f"Problem:\n{problem_text}"
    )
    prompt = format_chat_prompt(tokenizer, user_msg) if tokenizer is not None else user_msg
    script_txt, n_tok, _ = gen_fn(prompt, max_new_tokens)
    code = extract_python_code(script_txt)
    exec_res = run_isolated_python_script(code, timeout_s=timeout_s)

    answer = ""
    if exec_res["ok"]:
        lines = [ln.strip() for ln in exec_res["stdout"].splitlines() if ln.strip()]
        if lines:
            answer = lines[-1]
            if format_hint == "number":
                answer = answer.replace(",", "").strip()

    return {
        "ok": bool(answer),
        "answer": answer,
        "code": code,
        "stdout": exec_res["stdout"],
        "error": exec_res["error"],
        "tool_calls": 1,
        "extra_tokens": int(n_tok),
        "wall_s": round(time.perf_counter() - t0, 5),
    }


def synthesize_self_tests(
    model: Any,
    tokenizer: Any,
    task_prompt: str,
    *,
    max_tests: int = 4,
    max_new_tokens: int = 192,
    generate_fn: GenerateFn | None = None,
) -> tuple[list[str], int]:
    """Synthesize 3-4 syntax-valid `assert ...` sanity tests strictly from a public docstring/signature.

    Used as a bounded fallback ONLY when a coding task provides zero visible tests/doctests
    (e.g., doctest-free `HumanEval` items). Never touches hidden tests.
    """
    import ast

    gen_fn = generate_fn if generate_fn is not None else _default_gen_fn(model, tokenizer)
    user_msg = (
        f"Write {max_tests} short, independent Python `assert ...` unit test lines verifying normal "
        "and edge-case behavior for the function specification below. Output ONLY bare `assert ...` lines "
        "inside a ```python``` block (no function redefinition, no explanations).\n\n"
        f"{task_prompt}"
    )
    prompt = format_chat_prompt(tokenizer, user_msg) if tokenizer is not None else user_msg
    raw_txt, n_tok, _ = gen_fn(prompt, max_new_tokens)
    code = extract_python_code(raw_txt)
    valid: list[str] = []
    for ln in code.splitlines():
        s = ln.strip()
        if not s.startswith("assert "):
            continue
        try:
            mod = ast.parse(s)
            if len(mod.body) == 1 and isinstance(mod.body[0], ast.Assert):
                valid.append(s)
        except SyntaxError:
            continue
        if len(valid) >= max_tests:
            break
    return valid, int(n_tok)
