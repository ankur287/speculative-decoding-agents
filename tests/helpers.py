"""Synthetic records and prompt sets shared by tests."""
from __future__ import annotations

import json
from pathlib import Path


def make_record(**kw) -> dict:
    rec = {
        "schema_version": 1, "batch_id": "b", "pair": "A", "backend": "llamacpp", "workload": "W1",
        "config": "BASE", "config_kind": "base", "k": None, "spec_type": None, "repeat": 0,
        "temperature": 0.0, "seed": 1, "prompt_id": "p0", "order_index": 0, "max_new_tokens": 64,
        "prompt_tokens": 50, "prompt_sha256": "h0", "context_tokens": None,
        "output_text": "abc", "output_tokens": [1, 2, 3], "n_output_tokens": 3,
        "draft_n": None, "draft_n_accepted": None, "acceptance_rate": None, "mean_accepted_len": None,
        "gen_tokens_per_s": 20.0, "ttft_s": 0.05, "latency_s": 1.0, "error": None,
        "_source": "results/raw/x.jsonl",
    }
    rec.update(kw)
    return rec


def draft_record(k: int, latency: float, accepted: int, drafted: int, **kw) -> dict:
    fields = dict(config=f"DRAFT-{k}", config_kind="draft", k=k, latency_s=latency,
                  draft_n=drafted, draft_n_accepted=accepted,
                  acceptance_rate=accepted / drafted if drafted else None)
    fields.update(kw)
    return make_record(**fields)


def chat_prompt(pid: str, workload: str = "W1", text: str = "hello", tools=None, max_new: int = 32,
                meta: dict | None = None) -> dict:
    return {"id": pid, "workload": workload, "messages": [{"role": "user", "content": text}],
            "tools": tools, "max_new_tokens": max_new, "meta": meta or {}}


SAMPLE_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
