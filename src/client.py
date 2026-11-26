"""HTTP client for llama-server: render, tokenize, stream one completion, record timings.

One timed request is a streamed ``POST /completion`` with token IDs as the
prompt. Rendering the chat template (``/apply-template``) and tokenizing
(``/tokenize``) happen before the timer starts, so latency covers only what an
agent waits for: prompt processing plus generation.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

import requests

from src.common import sha256_json, sha256_text


class ClientError(RuntimeError):
    pass


@dataclass
class StreamResult:
    content: str
    tokens: list[int] | None
    final: dict
    ttft_s: float | None
    latency_s: float
    n_chunks: int


# ------------------------------------------------------------------ parsing
def iter_sse_data(lines: Iterable[bytes | str]) -> Iterator[dict]:
    """Yield JSON objects from server-sent-event lines (``data: {...}``)."""
    for raw in lines:
        if raw is None:
            continue
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith(("event:", "id:", "retry:")):
            continue
        payload = line[5:].strip() if line.startswith("data:") else line
        if payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as e:
            raise ClientError(f"bad stream line: {payload[:200]!r}") from e
        if isinstance(obj, dict) and "error" in obj and not obj.get("content"):
            raise ClientError(f"server error: {obj['error']}")
        yield obj


def _norm_tokens(toks: Any) -> list[int] | None:
    if toks is None:
        return None
    out = []
    for t in toks:
        if isinstance(t, dict):
            t = t.get("id")
        out.append(int(t))
    return out


def consume_stream(
    lines: Iterable[bytes | str], t0: float, clock: Callable[[], float] = time.perf_counter
) -> StreamResult:
    """Accumulate a streamed completion. ``t0`` is the clock value when the request was sent."""
    parts: list[str] = []
    tokens: list[int] = []
    saw_tokens = False
    ttft: float | None = None
    final: dict | None = None
    end = t0
    n = 0
    for obj in iter_sse_data(lines):
        n += 1
        now = clock()
        piece = obj.get("content") or ""
        toks = _norm_tokens(obj.get("tokens"))
        if obj.get("stop"):
            final = obj
            end = now
            so_far = "".join(parts)
            if piece and piece != so_far:
                if so_far and piece.startswith(so_far):
                    parts.append(piece[len(so_far):])  # final carries the full text
                else:
                    parts.append(piece)  # final carries a tail
            if toks:
                if not tokens or toks[: len(tokens)] == tokens:
                    tokens = list(toks)
                elif toks != tokens:
                    tokens.extend(toks)
                saw_tokens = True
            if ttft is None and (piece or toks):
                ttft = now - t0
            break
        if piece or toks:
            if ttft is None:
                ttft = now - t0
            if piece:
                parts.append(piece)
            if toks is not None:
                tokens.extend(toks)
                saw_tokens = True
    if final is None:
        raise ClientError("stream ended without a final (stop=true) chunk")
    return StreamResult(
        content="".join(parts),
        tokens=tokens if saw_tokens else None,
        final=final,
        ttft_s=ttft,
        latency_s=end - t0,
        n_chunks=n,
    )


def stop_type_of(final: dict) -> str | None:
    if final.get("stop_type"):
        return final["stop_type"]
    if final.get("stopped_eos"):
        return "eos"
    if final.get("stopped_word"):
        return "word"
    if final.get("stopped_limit"):
        return "limit"
    return None


def summarize_completion(sr: StreamResult) -> dict:
    """Turn a stream result into the per-request metric fields (see README)."""
    t = sr.final.get("timings") or {}
    draft_n = t.get("draft_n")
    accepted = t.get("draft_n_accepted")
    acceptance = None
    if isinstance(draft_n, (int, float)) and draft_n > 0 and accepted is not None:
        acceptance = accepted / draft_n
    predicted_n = t.get("predicted_n")
    predicted_ms = t.get("predicted_ms")
    gen_tps = predicted_n / (predicted_ms / 1000.0) if predicted_n and predicted_ms else None
    if sr.tokens is not None:
        n_out = len(sr.tokens)
    else:
        n_out = predicted_n if predicted_n is not None else sr.final.get("tokens_predicted")
    client_tps = None
    if sr.ttft_s is not None and n_out and n_out > 1 and sr.latency_s > sr.ttft_s:
        client_tps = (n_out - 1) / (sr.latency_s - sr.ttft_s)
    return {
        "output_text": sr.content,
        "output_tokens": sr.tokens,
        "n_output_tokens": n_out,
        "output_sha256": sha256_json(sr.tokens) if sr.tokens is not None else sha256_text(sr.content),
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "acceptance_rate": acceptance,
        "mean_accepted_len": None,  # llama-server timings do not expose verification steps
        "gen_tokens_per_s": gen_tps,
        "client_decode_tokens_per_s": client_tps,
        "server_prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "predicted_ms": predicted_ms,
        "ttft_s": sr.ttft_s,
        "latency_s": sr.latency_s,
        "stop_type": stop_type_of(sr.final),
        "truncated": sr.final.get("truncated"),
        "timings": t,
        "n_stream_chunks": sr.n_chunks,
    }


# ------------------------------------------------------------------- client
class LlamaClient:
    def __init__(self, base_url: str, timeout_s: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.session = requests.Session()

    def _post(self, path: str, body: dict, **kw) -> requests.Response:
        r = self.session.post(self.base_url + path, json=body, timeout=self.timeout_s, **kw)
        if r.status_code != 200:
            text = r.text[:1000] if not kw.get("stream") else r.raw.read(1000).decode("utf-8", "replace")
            raise ClientError(f"POST {path} -> HTTP {r.status_code}: {text}")
        return r

    def health(self) -> bool:
        try:
            return self.session.get(self.base_url + "/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def render(self, messages: list[dict], tools: list[dict] | None = None,
               chat_template_kwargs: dict | None = None) -> str:
        """Render messages (+ tool schemas) with the model's own chat template."""
        body: dict[str, Any] = {"messages": messages}
        if tools:
            body["tools"] = tools
        if chat_template_kwargs:
            body["chat_template_kwargs"] = chat_template_kwargs
        data = self._post("/apply-template", body).json()
        if "prompt" not in data:
            raise ClientError(f"/apply-template returned no prompt: {str(data)[:300]}")
        return data["prompt"]

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        # The rendered template already contains BOS/special tokens as text.
        data = self._post("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}).json()
        return _norm_tokens(data.get("tokens")) or []

    def complete(self, prompt: list[int] | str, max_new_tokens: int, temperature: float = 0.0,
                 seed: int = 0, extra: dict | None = None) -> StreamResult:
        body: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": True,
            "cache_prompt": False,  # every request pays full prompt processing
            "return_tokens": True,
            "n_probs": 0,
        }
        if temperature == 0:
            body["top_k"] = 1  # greedy
        if extra:
            body.update(extra)
        t0 = time.perf_counter()
        r = self._post("/completion", body, stream=True)
        with r:
            # chunk_size=None: yield chunked-transfer pieces as they arrive (accurate TTFT)
            return consume_stream(r.iter_lines(chunk_size=None), t0)

    def chat(self, messages: list[dict], tools: list[dict] | None, max_tokens: int,
             temperature: float = 0.0, seed: int = 0, chat_template_kwargs: dict | None = None) -> dict:
        """Non-streamed OpenAI-style chat call (used to build W5 trajectories)."""
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if chat_template_kwargs:
            body["chat_template_kwargs"] = chat_template_kwargs
        return self._post("/v1/chat/completions", body).json()
