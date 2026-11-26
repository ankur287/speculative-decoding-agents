"""Optional MLX backend (Apple Silicon only; RQ6): in-process generation with mlx_lm's Python API.

``mlx_lm.stream_generate`` with a ``draft_model`` marks each yielded token with
``from_draft``. That gives accepted draft tokens and verification steps per
request. It does not report how many tokens were *proposed*, so ``draft_n`` and
``acceptance_rate`` stay ``None`` for MLX rather than being estimated.

"Restarting the server" for MLX means unloading and reloading the models
between batches (``stop()`` then ``start()``).

The API differs a little between mlx-lm versions; confirm the installed one
exposes ``stream_generate(..., draft_model=, num_draft_tokens=, sampler=)`` and
``GenerationResponse.from_draft`` before relying on it (see README).
"""
from __future__ import annotations

import gc
import time
from typing import Any, Callable, Iterable

from src.backends import PreparedPrompt
from src.common import sha256_json, sha256_text
from src.configs import PairConfig, SpecConfig
from src.models import resolve_mlx_model
from src.server import UnsupportedConfig


def _mx_call(mx: Any, name: str, *args):
    fn = getattr(mx, name, None)
    if fn is None and getattr(mx, "metal", None) is not None:
        fn = getattr(mx.metal, name, None)
    return fn(*args) if fn is not None else None


def consume_mlx_stream(responses: Iterable[Any], t0: float, max_tokens: int,
                       clock: Callable[[], float] = time.perf_counter) -> dict:
    """Collect tokens, draft flags and timings from mlx_lm GenerationResponse objects.

    mlx_lm ends a stream with a response that has ``finish_reason`` set. Its token
    is EOS when finish_reason == "stop" (not part of the output). For "length"
    it is either a repeat of the last token (older versions) or the final new
    token (newer versions); it is counted only while fewer than ``max_tokens``
    tokens have been collected.
    """
    tokens: list[int] = []
    from_draft: list[bool] = []
    parts: list[str] = []
    token_texts: list[str] = []
    ttft = None
    last = None
    finish = None
    for resp in responses:
        now = clock()
        if ttft is None:
            ttft = now - t0
        last = resp
        parts.append(getattr(resp, "text", "") or "")
        fr = getattr(resp, "finish_reason", None)
        if fr is not None:
            finish = fr
            if fr != "stop" and len(tokens) < max_tokens:
                tokens.append(int(resp.token))
                from_draft.append(bool(getattr(resp, "from_draft", False)))
                token_texts.append(getattr(resp, "text", "") or "")
            elif token_texts:
                token_texts[-1] += getattr(resp, "text", "") or ""  # flushed detokenizer tail
            break
        tokens.append(int(resp.token))
        from_draft.append(bool(getattr(resp, "from_draft", False)))
        token_texts.append(getattr(resp, "text", "") or "")
    latency = clock() - t0
    accepted = sum(from_draft)
    steps = len(from_draft) - accepted  # each verification step emits one target token
    peak_gb = getattr(last, "peak_memory", None) if last is not None else None
    p_tok = getattr(last, "prompt_tokens", None) if last is not None else None
    p_tps = getattr(last, "prompt_tps", None) if last is not None else None
    g_tps = getattr(last, "generation_tps", None) if last is not None else None
    prompt_ms = 1000.0 * p_tok / p_tps if p_tok and p_tps else None
    predicted_ms = 1000.0 * len(tokens) / g_tps if tokens and g_tps else None
    return {
        "output_text": "".join(parts),
        "output_tokens": tokens,
        "n_output_tokens": len(tokens),
        "output_sha256": sha256_json(tokens),
        "draft_n": None,
        "draft_n_accepted": accepted,
        "acceptance_rate": None,
        "mean_accepted_len": (accepted / steps) if steps > 0 else None,
        "gen_tokens_per_s": getattr(last, "generation_tps", None) if last is not None else None,
        "client_decode_tokens_per_s": ((len(tokens) - 1) / (latency - ttft))
        if ttft is not None and len(tokens) > 1 and latency > ttft else None,
        "server_prompt_n": getattr(last, "prompt_tokens", None) if last is not None else None,
        "prompt_ms": prompt_ms,
        "prompt_tps": getattr(last, "prompt_tps", None) if last is not None else None,
        "predicted_ms": predicted_ms,
        "ttft_s": ttft,
        "latency_s": latency,
        "stop_type": finish,
        "truncated": None,
        "timings": {},
        "n_stream_chunks": len(parts),
        "peak_rss_bytes": int(peak_gb * 1e9) if isinstance(peak_gb, (int, float)) else None,
        # per-token draft provenance, for the structure-vs-value analysis (analysis/agent_metrics.py)
        "from_draft": from_draft,
        "token_texts": token_texts,
    }


class MLXBackend:
    name = "mlx"

    def __init__(self, pair: PairConfig, spec: SpecConfig, model_resolver: Callable | None = None):
        if spec.backend != "mlx":
            raise ValueError(f"{spec.name} is not an MLX config")
        if pair.mlx_target is None:
            raise UnsupportedConfig(f"pair {pair.name} has no mlx_target")
        if spec.kind == "mlx_draft" and pair.mlx_draft is None:
            raise UnsupportedConfig(f"pair {pair.name} has no mlx_draft")
        self.pair = pair
        self.spec = spec
        self.model_resolver = model_resolver or resolve_mlx_model
        self.model = self.tokenizer = self.draft_model = None
        self._loaded = False
        self.info: dict = {"backend": "mlx"}

    def start(self) -> None:
        try:
            import mlx.core as mx
            import mlx_lm
            from mlx_lm import load
        except ImportError as e:
            raise UnsupportedConfig(f"mlx-lm is not installed: {e}") from e
        tpath, tinfo = self.model_resolver(self.pair.mlx_target)
        self.model, self.tokenizer = load(tpath)
        dinfo = None
        if self.spec.kind == "mlx_draft":
            dpath, dinfo = self.model_resolver(self.pair.mlx_draft)
            self.draft_model, _ = load(dpath)
        self._loaded = True
        self.info = {
            "backend": "mlx",
            "version": {"mlx_lm": getattr(mlx_lm, "__version__", None), "mlx": getattr(mx, "__version__", None)},
            "target": tinfo,
            "draft": dinfo,
            "num_draft_tokens": self.spec.k,
            "chat_template_kwargs": self.pair.chat_template_kwargs,
        }

    def is_alive(self) -> bool:
        return self._loaded

    def prepare(self, rec: dict) -> PreparedPrompt:
        assert self.tokenizer is not None, "backend not started"
        kwargs = dict(self.pair.chat_template_kwargs or {})
        text = self.tokenizer.apply_chat_template(
            rec["messages"], tools=rec.get("tools") or None,
            add_generation_prompt=True, tokenize=False, **kwargs,
        )
        toks = [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]
        return PreparedPrompt(rec["id"], toks, len(toks), sha256_json(toks), text)

    def generate(self, prepared: PreparedPrompt, max_new_tokens: int, temperature: float, seed: int) -> dict:
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(int(seed))
        kwargs: dict[str, Any] = {"max_tokens": int(max_new_tokens), "sampler": make_sampler(temp=float(temperature))}
        if self.draft_model is not None:
            kwargs.update(draft_model=self.draft_model, num_draft_tokens=int(self.spec.k))
        _mx_call(mx, "reset_peak_memory")
        t0 = time.perf_counter()
        stream = stream_generate(self.model, self.tokenizer, prepared.prompt, **kwargs)
        return consume_mlx_stream(stream, t0, int(max_new_tokens))

    def stop(self) -> None:
        self.model = self.tokenizer = self.draft_model = None
        self._loaded = False
        gc.collect()
        try:
            import mlx.core as mx

            _mx_call(mx, "clear_cache")
        except ImportError:
            pass
