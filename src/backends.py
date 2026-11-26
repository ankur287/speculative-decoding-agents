"""Backend interface used by the sweep runner, and the llama.cpp implementation.

A backend has: ``start()``, ``stop()``, ``is_alive()``, ``prepare(prompt_record)``
(untimed rendering + tokenizing), ``generate(prepared, max_new_tokens,
temperature, seed)`` (one timed request returning metric fields) and an
``info`` dict recorded in each batch's metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.client import LlamaClient, summarize_completion
from src.common import sha256_json, sha256_text
from src.configs import LlamaCppSettings, PairConfig, SpecConfig
from src.memory import PeakRSSSampler
from src.models import resolve_model
from src.server import (
    FlagSet,
    LlamaServer,
    UnsupportedConfig,
    build_llamacpp_command,
    get_help,
    get_version,
)


@dataclass
class PreparedPrompt:
    prompt_id: str
    prompt: Any  # token IDs (list[int]) or text
    n_prompt_tokens: int
    prompt_sha256: str
    rendered_text: str


class LlamaCppBackend:
    name = "llamacpp"
    supports_cache_prompt = True

    def __init__(
        self,
        pair: PairConfig,
        spec: SpecConfig,
        settings: LlamaCppSettings,
        log_path: str | Path,
        port: int | None = None,
        model_resolver: Callable = resolve_model,
    ):
        if spec.backend != "llamacpp":
            raise ValueError(f"{spec.name} is not a llama.cpp config")
        self.pair = pair
        self.spec = spec
        self.settings = settings
        self.log_path = Path(log_path)
        self.port = port
        self.model_resolver = model_resolver
        self.server: LlamaServer | None = None
        self.client: LlamaClient | None = None
        self.sampler: PeakRSSSampler | None = None
        self.info: dict = {"backend": "llamacpp"}
        self.cache_prompt = False  # True: let llama-server reuse the KV prefix across requests

    def start(self) -> None:
        binary = self.settings.binary
        help_text = get_help(binary)
        flags = FlagSet.from_help(help_text)
        version = get_version(binary)
        target_path, target_info = self.model_resolver(self.pair.target)
        draft_path = draft_info = None
        if self.spec.kind in ("draft", "draft+ngram"):
            if self.pair.draft is None:
                raise UnsupportedConfig(f"pair {self.pair.name} has no draft model")
            draft_path, draft_info = self.model_resolver(self.pair.draft)
        port = self.port or self.settings.port
        cmd = build_llamacpp_command(
            binary, flags, self.spec, self.settings,
            target_path=target_path, draft_path=draft_path, port=port,
            pair_extra_args=self.pair.extra_args,
        )
        self.server = LlamaServer(cmd, self.settings.host, port, self.log_path,
                                  health_timeout_s=self.settings.health_timeout_s)
        self.server.start()
        self.client = LlamaClient(self.server.base_url, timeout_s=self.settings.request_timeout_s)
        self.sampler = PeakRSSSampler(self.server.pid).start()
        self.info = {
            "backend": "llamacpp",
            "version": version,
            "help_sha256": sha256_text(help_text),
            "flags": flags.resolved_map(),
            "command": cmd,
            "target": target_info,
            "draft": draft_info,
            "log_path": str(self.log_path),
            "log_problems": self.server.log_problems(),
            "chat_template_kwargs": self.pair.chat_template_kwargs,
        }

    def is_alive(self) -> bool:
        return self.server is not None and self.server.is_running()

    def prepare(self, rec: dict) -> PreparedPrompt:
        assert self.client is not None, "backend not started"
        text = self.client.render(rec["messages"], rec.get("tools"), self.pair.chat_template_kwargs)
        toks = self.client.tokenize(text)
        return PreparedPrompt(rec["id"], toks, len(toks), sha256_json(toks), text)

    def generate(self, prepared: PreparedPrompt, max_new_tokens: int, temperature: float, seed: int) -> dict:
        assert self.client is not None and self.sampler is not None, "backend not started"
        self.sampler.reset()
        extra = {"cache_prompt": True} if self.cache_prompt else None
        sr = self.client.complete(prepared.prompt, max_new_tokens, temperature, seed, extra=extra)
        out = summarize_completion(sr)
        out["peak_rss_bytes"] = self.sampler.reset()
        return out

    def stop(self) -> None:
        if self.sampler is not None:
            self.info["peak_rss_bytes_batch"] = self.sampler.overall_peak()
            self.sampler.stop()
            self.sampler = None
        if self.server is not None:
            self.info["log_problems"] = self.server.log_problems()
            self.server.stop()
            self.server = None


def make_backend(pair: PairConfig, spec: SpecConfig, settings: LlamaCppSettings,
                 log_path: str | Path, port: int | None = None):
    if spec.backend == "mlx":
        from src.mlx_backend import MLXBackend

        return MLXBackend(pair, spec)
    return LlamaCppBackend(pair, spec, settings, log_path, port=port)
