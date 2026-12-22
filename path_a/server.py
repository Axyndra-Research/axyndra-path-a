"""OpenAI-Compatible Local Serving Endpoint (`path_a/server.py` — `axyndra-serve`).

Wraps `AxyndraInferEngine` (TransactionalStateMemory, `axyndra-opt v0.4.0` RAG packer,
bounded visible-test/self-test code repair, Python/SymPy math escalation, and executable
ARC-AGI-1 program synthesis) behind standard HTTP endpoints:
  - `GET  /health`
  - `GET  /v1/models`
  - `POST /v1/chat/completions`

Supports TWO backends:
  - `--backend local`:  in-process HF `transformers` + `--merge-lora` (`unwrap_merged_lora` for 1.00x dense speed)
  - `--backend openai`: delegates generation to any high-speed OpenAI-compatible server
                        (vLLM / SGLang / llama.cpp / Ollama) over HTTP via stdlib `urllib.request`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from path_a.runtime.engine import AxyndraInferEngine
from path_a.runtime.router import RuntimeConfig


def make_openai_proxy_gen_fn(
    backend_url: str,
    backend_model: str,
    *,
    api_key: str = "EMPTY",
    timeout_s: float = 120.0,
) -> Callable[[str, int], tuple[str, int, float]]:
    """Build a `GenerateFn` delegating completions to an external OpenAI-compatible server."""
    url = backend_url.rstrip("/") + "/chat/completions"

    def _gen(prompt_text: str, max_new_tokens: int) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        payload = json.dumps({
            "model": backend_model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": int(max_new_tokens),
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data["choices"][0]["message"]["content"])
        n_tok = int(data.get("usage", {}).get("completion_tokens", max(1, len(text.split()))))
        return text, n_tok, time.perf_counter() - t0

    return _gen


def create_server(
    engine: AxyndraInferEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    model_id: str = "axyndra-4b-v1",
) -> ThreadingHTTPServer:
    """Create a threaded OpenAI-compatible HTTP server wrapping `engine`."""

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_id})
                return
            if self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "axyndra"}],
                })
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = req.get("messages", [])
                if not messages:
                    self._send_json(400, {"error": "messages must be non-empty"})
                    return
                # Concatenate conversation cleanly for single-turn engine interface
                user_prompt = "\n\n".join(
                    str(m.get("content", "")) if m.get("role") == "user" else f"[{m.get('role', 'msg')}] {m.get('content', '')}"
                    for m in messages
                )
                max_toks = int(req.get("max_tokens", 384))
                task_type = str(req.get("axyndra_task_type", "auto"))
                vis_tests = req.get("axyndra_visible_tests")
                rag_chunks = req.get("axyndra_rag_chunks")

                res = engine.generate_answer(
                    user_prompt,
                    max_new_tokens=max_toks,
                    task_type=task_type,
                    visible_tests=vis_tests,
                    rag_chunks=rag_chunks,
                )
                self._send_json(200, {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": res.text},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": res.tokens,
                        "total_tokens": res.tokens,
                    },
                    "axyndra_telemetry": {
                        "extracted_answer": res.extracted_answer,
                        "wall_s": res.wall_s,
                        "escalated": res.escalated,
                        "escalation_reason": res.escalation_reason,
                        "tool_calls": res.tool_calls,
                        "kv_mode_used": res.kv_mode_used,
                        "tx_memory_hit": res.tx_memory_hit,
                        "peak_vram_gib": res.peak_vram_gib,
                    },
                })
            except Exception as e:
                self._send_json(500, {"error": f"{type(e).__name__}: {e}"})

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="axyndra-serve", description="OpenAI-compatible server for Axyndra Path A runtime")
    ap.add_argument("--backend", choices=("local", "openai"), default="local")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--backend-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--backend-model", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-id", default="axyndra-4b-v1")
    ap.add_argument("--enable-arc-synthesis", action="store_true")
    ap.add_argument("--enable-self-tests", action="store_true")
    ap.add_argument("--rag-budget", type=int, default=512)
    args = ap.parse_args(argv)

    cfg = RuntimeConfig(
        use_tier_a_rlvr=bool(args.ckpt),
        use_tx_memory=True,
        use_rag_packer=True,
        use_code_repair=True,
        use_math_escalation=True,
        use_self_test_fallback=args.enable_self_tests,
        use_arc_program_synthesis=args.enable_arc_synthesis,
        rag_token_budget=args.rag_budget,
    )
    if args.backend == "openai":
        b_model = args.backend_model or args.model
        engine = AxyndraInferEngine(config=cfg, generate_fn=make_openai_proxy_gen_fn(args.backend_url, b_model))
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, merge_lora_weights, unwrap_merged_lora

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        load_kw: dict[str, Any] = {"device_map": {"": "cuda:0"}, "trust_remote_code": False}
        try:
            import triton  # noqa: F401
        except ImportError:
            load_kw["use_kernels"] = False
        if args.load_4bit:
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            load_kw["dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
        lora_mods = []
        if args.ckpt:
            ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
            se = next(iter(ck["adapters"].values()))
            lora_mods, lora_names = inject_lora(model, r=int(se["r"]), alpha=float(se["alpha"]))
            load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
            if args.merge_lora:
                merge_lora_weights(model, lora_mods)
                unwrap_merged_lora(model)
                lora_mods = []
        model.eval()
        engine = AxyndraInferEngine(model, tokenizer, lora_mods, cfg)

    srv = create_server(engine, host=args.host, port=args.port, model_id=args.model_id)
    print(f"[axyndra-serve] Listening on http://{args.host}:{args.port} (backend={args.backend}, model={args.model_id})", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
