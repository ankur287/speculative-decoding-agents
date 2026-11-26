"""Load configs/pairs.yaml and configs/sweeps.yaml and parse configuration names.

Configuration names follow the spec's experiment matrix:

    BASE                  no speculation (llama.cpp)
    DRAFT-<k>             draft model, max draft tokens k
    NGRAM-<mode>          draft-free n-gram speculation (``--spec-type ngram-<mode>``)
    DRAFT-<k>+NGRAM-<mode> draft model combined with an n-gram mode
    MLX-BASE              no speculation (MLX)
    MLX-DRAFT-<k>         MLX with a draft model, k draft tokens

Explicit entries under ``configs:`` in sweeps.yaml override the pattern parsing.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.common import load_yaml

KINDS = ("base", "draft", "ngram", "draft+ngram", "mlx_base", "mlx_draft")
DRAFT_KINDS = ("draft", "draft+ngram", "mlx_draft")
WORKLOADS = ("W1", "W2", "W3", "W4", "W5")


@dataclass(frozen=True)
class ModelRef:
    repo: str | None = None
    file: str | None = None
    revision: str | None = None
    path: str | None = None


@dataclass
class PairConfig:
    name: str
    target: ModelRef
    draft: ModelRef | None = None
    mlx_target: ModelRef | None = None
    mlx_draft: ModelRef | None = None
    chat_template_kwargs: dict = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class LlamaCppSettings:
    binary: list[str] = field(default_factory=lambda: ["llama-server"])
    host: str = "127.0.0.1"
    port: int = 8090
    ctx_size: int = 32768
    n_gpu_layers: int = 99
    health_timeout_s: float = 900.0
    request_timeout_s: float = 900.0
    extra_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SpecConfig:
    name: str
    kind: str
    k: int | None = None
    spec_type: str | None = None
    draft_min: int | None = None
    extra_args: tuple[str, ...] = ()

    @property
    def backend(self) -> str:
        return "mlx" if self.kind.startswith("mlx") else "llamacpp"

    @property
    def baseline_name(self) -> str:
        return baseline_name(self.backend)

    @property
    def is_baseline(self) -> bool:
        return self.kind in ("base", "mlx_base")


@dataclass
class SweepSpec:
    name: str
    pairs: list[str]
    workloads: dict[str, int | None]
    configs: list[str]
    repeats: int = 3
    temperatures: list[float] = field(default_factory=lambda: [0.0])
    seed: int = 1234
    warmup: bool = True
    # Follow-up options (phase6_cache). Defaults keep the original behaviour.
    cache_prompt: bool = False   # send cache_prompt: true so llama-server reuses the KV prefix
    ordered: bool = False        # run prompts in episode order (entry_id, step_index), not shuffled
    tag: str = ""                # appended to batch ids so they never collide with other sweeps
    out_dir: str | None = None   # results directory for this sweep, relative to the repo root


def baseline_name(backend: str) -> str:
    return "MLX-BASE" if backend == "mlx" else "BASE"


# ------------------------------------------------------------------ name parsing
_DRAFT_RE = re.compile(r"^DRAFT-(\d+)$")
_MLX_DRAFT_RE = re.compile(r"^MLX-DRAFT-(\d+)$")
_NGRAM_RE = re.compile(r"^NGRAM-([A-Za-z0-9][A-Za-z0-9-]*)$")
_DRAFT_NGRAM_RE = re.compile(r"^DRAFT-(\d+)\+NGRAM-([A-Za-z0-9][A-Za-z0-9-]*)$")


def _ngram_type(suffix: str) -> str:
    s = suffix.lower()
    return s if s.startswith("ngram") else f"ngram-{s}"


def parse_config_name(name: str, declared: dict[str, Any] | None = None) -> SpecConfig:
    declared = declared or {}
    if name in declared:
        d = declared[name] or {}
        kind = d.get("kind")
        if kind not in KINDS:
            raise ValueError(f"config {name!r}: kind must be one of {KINDS}, got {kind!r}")
        spec = SpecConfig(
            name=name,
            kind=kind,
            k=int(d["k"]) if d.get("k") is not None else None,
            spec_type=d.get("spec_type"),
            draft_min=int(d["draft_min"]) if d.get("draft_min") is not None else None,
            extra_args=tuple(str(a) for a in d.get("extra_args", []) or []),
        )
    elif name == "BASE":
        spec = SpecConfig(name=name, kind="base")
    elif name == "MLX-BASE":
        spec = SpecConfig(name=name, kind="mlx_base")
    elif m := _DRAFT_RE.match(name):
        spec = SpecConfig(name=name, kind="draft", k=int(m.group(1)))
    elif m := _MLX_DRAFT_RE.match(name):
        spec = SpecConfig(name=name, kind="mlx_draft", k=int(m.group(1)))
    elif m := _DRAFT_NGRAM_RE.match(name):
        spec = SpecConfig(name=name, kind="draft+ngram", k=int(m.group(1)), spec_type=_ngram_type(m.group(2)))
    elif m := _NGRAM_RE.match(name):
        spec = SpecConfig(name=name, kind="ngram", spec_type=_ngram_type(m.group(1)))
    else:
        raise ValueError(
            f"cannot parse config name {name!r}; use BASE, DRAFT-<k>, NGRAM-<mode>, "
            "DRAFT-<k>+NGRAM-<mode>, MLX-BASE, MLX-DRAFT-<k>, or declare it under configs:"
        )
    if spec.kind in DRAFT_KINDS and (spec.k is None or spec.k < 1):
        raise ValueError(f"config {name!r} needs k >= 1")
    if spec.kind in ("ngram", "draft+ngram") and not spec.spec_type:
        raise ValueError(f"config {name!r} needs spec_type")
    return spec


# --------------------------------------------------------------------- loading
def _model_ref(d: dict | None) -> ModelRef | None:
    if not d:
        return None
    return ModelRef(repo=d.get("repo"), file=d.get("file"), revision=d.get("revision"), path=d.get("path"))


def _as_cmd(v: Any) -> list[str]:
    if isinstance(v, str):
        return shlex.split(v)
    return [str(x) for x in v]


def load_pairs_file(path: str | Path) -> tuple[dict[str, PairConfig], LlamaCppSettings]:
    raw = load_yaml(path)
    lc = raw.get("llamacpp") or {}
    settings = LlamaCppSettings(
        binary=_as_cmd(lc.get("binary", ["llama-server"])),
        host=str(lc.get("host", "127.0.0.1")),
        port=int(lc.get("port", 8090)),
        ctx_size=int(lc.get("ctx_size", 32768)),
        n_gpu_layers=int(lc.get("n_gpu_layers", 99)),
        health_timeout_s=float(lc.get("health_timeout_s", 900)),
        request_timeout_s=float(lc.get("request_timeout_s", 900)),
        extra_args=[str(a) for a in lc.get("extra_args", []) or []],
    )
    pairs: dict[str, PairConfig] = {}
    for name, d in (raw.get("pairs") or {}).items():
        if not d or "target" not in d:
            raise ValueError(f"pair {name!r} needs a target")
        pairs[str(name)] = PairConfig(
            name=str(name),
            target=_model_ref(d["target"]),
            draft=_model_ref(d.get("draft")),
            mlx_target=_model_ref(d.get("mlx_target")),
            mlx_draft=_model_ref(d.get("mlx_draft")),
            chat_template_kwargs=dict(d.get("chat_template_kwargs") or {}),
            extra_args=[str(a) for a in d.get("extra_args", []) or []],
            description=str(d.get("description", "")),
        )
    return pairs, settings


def load_sweeps_file(path: str | Path) -> tuple[dict[str, SweepSpec], dict[str, Any], dict[str, Any]]:
    raw = load_yaml(path)
    defaults = raw.get("defaults") or {}
    declared = raw.get("configs") or {}
    sweeps: dict[str, SweepSpec] = {}
    for name, d in (raw.get("sweeps") or {}).items():
        wl = d.get("workloads", list(WORKLOADS))
        if isinstance(wl, list):
            workloads = {str(w): None for w in wl}
        else:
            workloads = {str(w): (int(v) if v is not None else None) for w, v in wl.items()}
        for w in workloads:
            if w not in WORKLOADS:
                raise ValueError(f"sweep {name!r}: unknown workload {w!r}")
        temps = d.get("temperatures", defaults.get("temperatures", [0.0]))
        sweeps[str(name)] = SweepSpec(
            name=str(name),
            pairs=[str(p) for p in d.get("pairs", ["A"])],
            workloads=workloads,
            configs=[str(c) for c in d["configs"]],
            repeats=int(d.get("repeats", defaults.get("repeats", 3))),
            temperatures=[float(t) for t in temps],
            seed=int(d.get("seed", defaults.get("seed", 1234))),
            warmup=bool(d.get("warmup", defaults.get("warmup", True))),
            cache_prompt=bool(d.get("cache_prompt", False)),
            ordered=bool(d.get("ordered", False)),
            tag=str(d.get("tag", "") or ""),
            out_dir=str(d["out_dir"]) if d.get("out_dir") else None,
        )
        if sweeps[str(name)].cache_prompt and not sweeps[str(name)].tag:
            raise ValueError(f"sweep {name!r}: cache_prompt sweeps need a tag so batch ids stay distinct")
    return sweeps, declared, defaults
