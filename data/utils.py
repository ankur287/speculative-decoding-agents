"""Small helpers shared by the workload builders."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import requests


def download_cached(url: str, cache_dir: Path, timeout: float = 120.0) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / url.rsplit("/", 1)[-1]
    if not dest.exists():
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
    return dest


def update_manifest(path: Path, key: str, value: Any) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def length_stats(values: Sequence[float]) -> dict:
    if not values:
        return {"count": 0}
    v = sorted(values)
    n = len(v)

    def q(p: float) -> float:
        return v[min(n - 1, int(round(p * (n - 1))))]

    return {"count": n, "min": v[0], "median": q(0.5), "p90": q(0.9), "max": v[-1],
            "mean": round(sum(v) / n, 1)}


def prompt_chars(rec: dict) -> int:
    n = sum(len(m.get("content") or "") for m in rec["messages"])
    if rec.get("tools"):
        n += len(json.dumps(rec["tools"]))
    return n


def describe_prompts(records: list[dict]) -> dict:
    return {
        "count": len(records),
        "prompt_chars": length_stats([prompt_chars(r) for r in records]),
        "n_messages": length_stats([len(r["messages"]) for r in records]),
    }


def print_description(name: str, desc: dict) -> None:
    pc = desc["prompt_chars"]
    if desc["count"] == 0:
        print(f"{name}: 0 prompts")
        return
    print(f"{name}: {desc['count']} prompts; prompt chars min={pc['min']} median={pc['median']} "
          f"p90={pc['p90']} max={pc['max']}")
