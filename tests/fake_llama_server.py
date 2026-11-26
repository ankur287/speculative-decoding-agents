#!/usr/bin/env python3
"""Stand-in for ``llama-server`` used only by the tests (no model, no GPU).

Implements --help, --version, GET /health, POST /apply-template, /tokenize,
/completion (streamed with chunked transfer, like the real server) and
/v1/chat/completions. Output is deterministic in the prompt. When started with
a draft model or --spec-type, timings include draft_n / draft_n_accepted.

Environment knobs:
  FAKE_LLAMA_HELP=old         print an older-style --help (no --spec-type, --draft-max)
  FAKE_LLAMA_MISMATCH=1       speculative runs change the last output token
  FAKE_LLAMA_FAIL_START=1     exit with an error instead of serving
  FAKE_LLAMA_STARTUP_DELAY=s  /health returns 503 for s seconds
  FAKE_LLAMA_TOKEN_DELAY=s    sleep between streamed tokens
  FAKE_LLAMA_LOG_LINE=text    print this line at startup (to test log scanning)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HELP_NEW = """\
----- common params -----
-h,    --help, --usage                  print usage and exit
--version                               show version and build info
-m,    --model FNAME                    model path
-c,    --ctx-size N                     size of the prompt context
-ngl,  --gpu-layers, --n-gpu-layers N   number of layers to store in VRAM
-np,   --parallel N                     number of parallel sequences to decode
--host HOST                             ip address to listen (default: 127.0.0.1)
--port PORT                             port to listen (default: 8080)
--jinja                                 use jinja template for chat
----- speculative params -----
-md,   --model-draft FNAME              draft model for speculative decoding
-ngld, --gpu-layers-draft, --n-gpu-layers-draft N
--spec-draft-n-max N                    max number of tokens to draft (default: 16)
--spec-draft-n-min N                    min number of draft tokens (default: 0)
--spec-type [none|ngram-simple|ngram-mod]  type of draft-free speculation
"""

HELP_OLD = """\
-h,    --help, --usage                  print usage and exit
--version                               show version and build info
-m,    --model FNAME                    model path
-c,    --ctx-size N                     size of the prompt context
-ngl,  --gpu-layers, --n-gpu-layers N   number of layers to store in VRAM
--host HOST                             ip address to listen
--port PORT                             port to listen
-md,   --model-draft FNAME              draft model for speculative decoding
--draft-max, --draft, --draft-n N       number of tokens to draft (default: 16)
--draft-min, --draft-n-min N            minimum number of draft tokens (default: 0)
"""


def fake_tokenize(text: str) -> list[int]:
    return [(ord(c) * 7 + 3) % 997 for c in text]


def fake_generate(prompt_tokens: list[int], n_predict: int) -> list[int]:
    s = sum(prompt_tokens)
    n = max(1, min(n_predict, 6 + s % 7))
    return [(s + 31 * i) % 997 for i in range(n)]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: dict = {}

    def log_message(self, fmt, *args):  # keep test logs quiet
        pass

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            if time.monotonic() < self.state["ready_at"]:
                return self._json(503, {"error": {"code": 503, "message": "Loading model"}})
            return self._json(200, {"status": "ok"})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        body = self._body()
        if self.path == "/apply-template":
            prompt = "".join(f"<|{m['role']}|>{m.get('content') or ''}\n" for m in body.get("messages", []))
            if body.get("tools"):
                prompt += f"<tools>{json.dumps(body['tools'])}</tools>\n"
            return self._json(200, {"prompt": prompt + "<|assistant|>"})
        if self.path == "/tokenize":
            return self._json(200, {"tokens": fake_tokenize(body.get("content", ""))})
        if self.path == "/completion":
            return self._completion(body)
        if self.path == "/v1/chat/completions":
            return self._chat(body)
        self._json(404, {"error": "not found"})

    def _completion(self, body: dict) -> None:
        st = self.state
        prompt = body.get("prompt")
        toks = prompt if isinstance(prompt, list) else fake_tokenize(str(prompt))
        n_predict = int(body.get("n_predict", 16))
        out = fake_generate(toks, n_predict)
        speculative = bool(st["draft"] or st["spec_type"])
        if speculative and st["mismatch"]:
            out = out[:-1] + [(out[-1] + 1) % 997]
        n = len(out)
        timings = {"prompt_n": len(toks), "prompt_ms": 0.5 * len(toks), "predicted_n": n,
                   "predicted_ms": (3.0 if speculative else 5.0) * n}
        if speculative:
            timings["draft_n"] = 2 * n
            timings["draft_n_accepted"] = n
        stop_type = "limit" if n >= n_predict else "eos"
        ret_tokens = bool(body.get("return_tokens"))
        if not body.get("stream"):
            obj = {"content": "".join(f"<{t}>" for t in out), "stop": True, "stop_type": stop_type,
                   "timings": timings, "tokens_predicted": n}
            if ret_tokens:
                obj["tokens"] = out
            return self._json(200, obj)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        for t in out:
            chunk = {"content": f"<{t}>", "stop": False}
            if ret_tokens:
                chunk["tokens"] = [t]
            self._chunk(f"data: {json.dumps(chunk)}\n\n".encode())
            if st["token_delay"]:
                time.sleep(st["token_delay"])
        final = {"content": "", "stop": True, "stop_type": stop_type, "tokens_predicted": n, "timings": timings}
        self._chunk(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    def _chat(self, body: dict) -> None:
        msgs = body.get("messages", [])
        tools = body.get("tools") or []
        last = msgs[-1] if msgs else {}
        if tools and last.get("role") == "user":
            name = tools[0]["function"]["name"]
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{len(msgs)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps({"path": "notes.txt"})}}]}
        else:
            message = {"role": "assistant", "content": "done"}
        self._json(200, {
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": len(json.dumps(msgs)), "completion_tokens": 5},
        })


def main() -> int:
    argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        print(HELP_OLD if os.environ.get("FAKE_LLAMA_HELP") == "old" else HELP_NEW)
        return 0
    if "--version" in argv:
        print("version: 4242 (abc1234)", file=sys.stderr)
        print("built with fake-cc for testing", file=sys.stderr)
        return 0
    if os.environ.get("FAKE_LLAMA_FAIL_START"):
        print("error: failed to load model 'nope.gguf'", file=sys.stderr, flush=True)
        return 1
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-m", "--model")
    ap.add_argument("-md", "--model-draft")
    ap.add_argument("--spec-draft-n-max", "--draft-max", dest="draft_max", type=int)
    ap.add_argument("--spec-type")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args, _ = ap.parse_known_args(argv)
    Handler.state = {
        "draft": bool(args.model_draft),
        "spec_type": args.spec_type,
        "k": args.draft_max,
        "mismatch": bool(os.environ.get("FAKE_LLAMA_MISMATCH")),
        "token_delay": float(os.environ.get("FAKE_LLAMA_TOKEN_DELAY", "0")),
        "ready_at": time.monotonic() + float(os.environ.get("FAKE_LLAMA_STARTUP_DELAY", "0")),
    }
    print(f"fake llama-server: model={args.model} draft={args.model_draft} k={args.draft_max} "
          f"spec_type={args.spec_type}", flush=True)
    if os.environ.get("FAKE_LLAMA_LOG_LINE"):
        print(os.environ["FAKE_LLAMA_LOG_LINE"], flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
