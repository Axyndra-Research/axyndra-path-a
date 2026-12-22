"""Executable ARC-AGI-1 Program-Synthesis Solver (`path_a/runtime/arc_solver.py`).

Replaces low-accuracy zero-shot token-grid generation (~0.83% on `PA-E005-CONFIRM-4B`) with
executable Python program synthesis verified ONLY against the **public train `(input, output)`
example pairs** inside the prompt (never touches test gold!).

Safety guarantees:
  - Executes candidate `def transform(grid):` inside isolated `python -I` subprocess with
    strict wall-clock timeout (`timeout_s=2.5`).
  - Zero test-time leakage: candidate selection and repair feedback inspect ONLY public train pairs.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from typing import Any, Callable

from path_a.eval.code_sandbox import check_python_syntax, extract_python_code
from path_a.eval.harness import format_chat_prompt, greedy_generate

GenerateFn = Callable[[str, int], tuple[str, int, float]]

_EX_PAIR_RE = re.compile(
    r"Example\s+\d+\s+Input:\s*\n([\d\s,|]+?)\n\s*Example\s+\d+\s+Output:\s*\n([\d\s,|]+?)(?=\n\s*(?:Example\s+\d+\s+Input:|Test\s+Input:))",
    flags=re.IGNORECASE,
)
_TEST_IN_RE = re.compile(
    r"Test\s+Input:\s*\n([\d\s,|]+?)(?=\n\s*Test\s+Output:|\Z)",
    flags=re.IGNORECASE,
)


def _parse_grid_block(block: str) -> list[list[int]]:
    rows: list[list[int]] = []
    for ln in block.strip().splitlines():
        s = re.sub(r"[\s,|]+", "", ln.strip())
        if s and s.isdigit():
            rows.append([int(ch) for ch in s])
    return rows


def format_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(c)) for c in row) for row in grid)


def parse_arc_prompt_examples(
    prompt: str,
) -> tuple[list[tuple[list[list[int]], list[list[int]]]], list[list[int]]]:
    """Extract public train `(input_grid, output_grid)` pairs and `test_input` grid from prompt."""
    pairs: list[tuple[list[list[int]], list[list[int]]]] = []
    for m in _EX_PAIR_RE.finditer(prompt):
        inp = _parse_grid_block(m.group(1))
        out = _parse_grid_block(m.group(2))
        if inp and out:
            pairs.append((inp, out))
    m_t = _TEST_IN_RE.search(prompt)
    test_inp = _parse_grid_block(m_t.group(1)) if m_t else []
    return pairs, test_inp


def evaluate_arc_program(
    code: str,
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_input: list[list[int]],
    *,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Run `transform(grid)` on all public train pairs and `test_input` in isolated `python -I`."""
    if not check_python_syntax(code):
        return {
            "ok": False,
            "n_passed": 0,
            "n_total": len(train_pairs),
            "all_train_passed": False,
            "mean_cell_acc": 0.0,
            "test_output": [],
            "error": "SyntaxError",
            "feedback": "Code failed Python syntax parsing (SyntaxError).",
        }

    runner = (
        "import json, copy, sys\n"
        f"code = {code!r}\n"
        f"pairs = {json.dumps(train_pairs)!r}\n"
        f"test_inp = {json.dumps(test_input)!r}\n"
        "pairs = json.loads(pairs)\n"
        "test_inp = json.loads(test_inp)\n"
        "ns = {}\n"
        "try:\n"
        "    exec(code, ns)\n"
        "except Exception as e:\n"
        "    print('__ARC__' + json.dumps({'ok': False, 'error': f'{type(e).__name__}: {e}'}))\n"
        "    sys.exit(0)\n"
        "fn = ns.get('transform')\n"
        "if not callable(fn):\n"
        "    print('__ARC__' + json.dumps({'ok': False, 'error': 'Missing callable transform(grid)'}))\n"
        "    sys.exit(0)\n"
        "n_pass = 0\n"
        "cell_accs = []\n"
        "first_fb = ''\n"
        "for i, (inp, gold) in enumerate(pairs):\n"
        "    try:\n"
        "        pred = fn(copy.deepcopy(inp))\n"
        "        if not isinstance(pred, list) or not all(isinstance(r, list) for r in pred):\n"
        "            raise TypeError('transform must return list[list[int]]')\n"
        "        pred = [[int(v) for v in r] for r in pred]\n"
        "    except Exception as e:\n"
        "        cell_accs.append(0.0)\n"
        "        if not first_fb:\n"
        "            first_fb = f'Example {i+1} raised {type(e).__name__}: {e}'\n"
        "        continue\n"
        "    if pred == gold:\n"
        "        n_pass += 1\n"
        "        cell_accs.append(1.0)\n"
        "    else:\n"
        "        gh, gw = len(gold), len(gold[0]) if gold else 0\n"
        "        ph, pw = len(pred), len(pred[0]) if pred else 0\n"
        "        if ph == gh and all(len(r) == gw for r in pred):\n"
        "            m = sum(int(pred[r][c] == gold[r][c]) for r in range(gh) for c in range(gw))\n"
        "            cell_accs.append(m / max(1, gh * gw))\n"
        "            if not first_fb:\n"
        "                ps = '\\n'.join(''.join(str(x) for x in r) for r in pred[:12])\n"
        "                first_fb = f'Example {i+1} shape matched ({gh}x{gw}) with {m}/{gh*gw} cells right. Got:\\n{ps}'\n"
        "        else:\n"
        "            cell_accs.append(0.0)\n"
        "            if not first_fb:\n"
        "                first_fb = f'Example {i+1} wrong shape: got {ph}x{pw}, expected {gh}x{gw}.'\n"
        "test_out = []\n"
        "test_err = ''\n"
        "if test_inp:\n"
        "    try:\n"
        "        raw_t = fn(copy.deepcopy(test_inp))\n"
        "        if isinstance(raw_t, list) and all(isinstance(r, list) for r in raw_t):\n"
        "            test_out = [[int(v) for v in r] for r in raw_t]\n"
        "    except Exception as e:\n"
        "        test_err = f'{type(e).__name__}: {e}'\n"
        "print('__ARC__' + json.dumps({\n"
        "    'ok': True, 'n_passed': n_pass, 'n_total': len(pairs),\n"
        "    'mean_cell_acc': sum(cell_accs) / max(1, len(cell_accs)),\n"
        "    'test_output': test_out, 'error': test_err, 'feedback': first_fb\n"
        "}))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", runner], capture_output=True, text=True, timeout=timeout_s)
        out = proc.stdout or ""
        idx = out.rfind("__ARC__")
        if idx == -1:
            return {
                "ok": False, "n_passed": 0, "n_total": len(train_pairs),
                "all_train_passed": False, "mean_cell_acc": 0.0, "test_output": [],
                "error": (proc.stderr or "NoResult")[:180], "feedback": "Execution produced no result.",
            }
        rec = json.loads(out[idx + 7 :].splitlines()[0])
        if not rec.get("ok"):
            err = str(rec.get("error", "ExecError"))[:180]
            return {
                "ok": False, "n_passed": 0, "n_total": len(train_pairs),
                "all_train_passed": False, "mean_cell_acc": 0.0, "test_output": [],
                "error": err, "feedback": err,
            }
        n_pass = int(rec["n_passed"])
        n_tot = int(rec["n_total"])
        return {
            "ok": True,
            "n_passed": n_pass,
            "n_total": n_tot,
            "all_train_passed": (n_tot > 0 and n_pass == n_tot),
            "mean_cell_acc": round(float(rec["mean_cell_acc"]), 5),
            "test_output": list(rec.get("test_output", [])),
            "error": str(rec.get("error", ""))[:180],
            "feedback": str(rec.get("feedback", ""))[:600],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False, "n_passed": 0, "n_total": len(train_pairs),
            "all_train_passed": False, "mean_cell_acc": 0.0, "test_output": [],
            "error": "TimeoutExpired", "feedback": "Program timed out (>2.5s).",
        }


def solve_arc_with_program_synthesis(
    model: Any,
    tokenizer: Any,
    arc_prompt: str,
    *,
    max_attempts: int = 3,
    max_new_tokens: int = 512,
    timeout_s: float = 2.5,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Synthesize and iteratively refine `transform(grid)` verified strictly on public train pairs."""
    t0 = time.perf_counter()
    train_pairs, test_inp = parse_arc_prompt_examples(arc_prompt)
    if not train_pairs or not test_inp:
        return {
            "used_synthesis": False,
            "all_train_passed": False,
            "best_n_passed": 0,
            "n_train": len(train_pairs),
            "best_cell_acc": 0.0,
            "test_output": [],
            "test_output_text": "",
            "attempts": 0,
            "tool_calls": 0,
            "extra_tokens": 0,
            "wall_s": round(time.perf_counter() - t0, 5),
        }

    gen_fn = generate_fn if generate_fn is not None else (lambda p, m: greedy_generate(model, tokenizer, p, max_new_tokens=m))
    ex_blocks = []
    for i, (inp, out) in enumerate(train_pairs, 1):
        ex_blocks.append(f"Example {i} ({len(inp)}x{len(inp[0])} -> {len(out)}x{len(out[0])}):\nInput:\n{format_grid(inp)}\nOutput:\n{format_grid(out)}")
    exs_str = "\n\n".join(ex_blocks)

    best_score = (-1, -1.0)
    best_code = ""
    best_eval: dict[str, Any] = {}
    extra_tokens = 0
    tool_calls = 0

    for attempt in range(max_attempts):
        if attempt == 0:
            user_msg = (
                "Analyze the grid transformation rule from the examples below. Write a clean, pure-Python "
                "function `def transform(grid: list[list[int]]) -> list[list[int]]:` implementing the exact "
                "rule (use only Python standard library). Output ONLY the code inside a ```python``` block.\n\n"
                f"{exs_str}"
            )
        else:
            user_msg = (
                "Your previous `transform(grid)` function did not match all training examples. "
                "Debug the rule carefully and output ONLY the corrected pure-Python code inside a ```python``` block.\n\n"
                f"{exs_str}\n\n"
                f"Previous code:\n```python\n{best_code}\n```\n\n"
                f"Verification feedback ({best_eval.get('n_passed', 0)}/{len(train_pairs)} passed, "
                f"mean_cell_acc={best_eval.get('mean_cell_acc', 0.0):.3f}):\n{best_eval.get('feedback', '')}"
            )
        prompt = format_chat_prompt(tokenizer, user_msg) if tokenizer is not None else user_msg
        raw_txt, n_tok, _ = gen_fn(prompt, max_new_tokens)
        extra_tokens += int(n_tok)
        code = extract_python_code(raw_txt)
        ev = evaluate_arc_program(code, train_pairs, test_inp, timeout_s=timeout_s)
        tool_calls += 1
        sc = (int(ev["n_passed"]), float(ev["mean_cell_acc"]) if ev["test_output"] else -0.5)
        if sc > best_score:
            best_score = sc
            best_code = code
            best_eval = ev
        if ev["all_train_passed"] and ev["test_output"]:
            break

    out_grid = best_eval.get("test_output", []) if best_eval else []
    return {
        "used_synthesis": bool(out_grid and best_eval.get("n_passed", 0) >= 1),
        "all_train_passed": bool(best_eval.get("all_train_passed", False)),
        "best_n_passed": int(best_eval.get("n_passed", 0)),
        "n_train": len(train_pairs),
        "best_cell_acc": float(best_eval.get("mean_cell_acc", 0.0)),
        "test_output": out_grid,
        "test_output_text": format_grid(out_grid) if out_grid else "",
        "best_code": best_code,
        "attempts": tool_calls,
        "tool_calls": tool_calls,
        "extra_tokens": extra_tokens,
        "wall_s": round(time.perf_counter() - t0, 5),
    }
