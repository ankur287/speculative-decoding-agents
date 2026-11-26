"""Run pairs x workloads x configs x repeats (x temperatures). Resumable and shuffled.

Each *batch* is one (pair, workload, config, temperature, repeat). For each batch:
the server is started fresh for that config, one warm-up request is sent and
discarded, then every prompt runs once in a seeded shuffled order. One JSON line
is written per request to ``results/raw/<batch_id>.jsonl``, with metadata
(start/end time, thermal state, versions, command line) in
``<batch_id>.meta.json``. A batch is written to ``.partial`` first and renamed
when complete, so a finished file always means a finished batch. Re-running the
same command skips finished batches.

    python -m src.run_sweep --sweep phase2
    python -m src.run_sweep --sweep phase0 --dry-run
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.common import (
    ROOT,
    append_jsonl,
    git_commit,
    host_info,
    machine_label,
    now_iso,
    read_jsonl,
    thermal_snapshot,
)
from src.configs import (
    SpecConfig,
    SweepSpec,
    load_pairs_file,
    load_sweeps_file,
    parse_config_name,
)
from src.server import UnsupportedConfig

WARMUP_MAX_TOKENS = 32
RENDERED_SAMPLES = 3

RESULT_KEYS = (
    "output_text", "output_tokens", "n_output_tokens", "output_sha256",
    "draft_n", "draft_n_accepted", "acceptance_rate", "mean_accepted_len",
    "gen_tokens_per_s", "client_decode_tokens_per_s", "server_prompt_n",
    "prompt_ms", "predicted_ms", "ttft_s", "latency_s", "stop_type", "truncated",
    "timings", "n_stream_chunks", "peak_rss_bytes",
)


@dataclass(frozen=True)
class Batch:
    pair: str
    workload: str
    config: str
    temperature: float
    repeat: int
    tag: str = ""

    @property
    def batch_id(self) -> str:
        t = f"{self.temperature:.2f}".replace(".", "p")
        bid = f"{self.pair}__{self.workload}__{self.config}__t{t}__r{self.repeat}"
        return f"{bid}__{self.tag}" if self.tag else bid


DEFAULT_OUT_DIR = ROOT / "results" / "raw"


# ------------------------------------------------------------------ planning
def expand_plan(sweep: SweepSpec, configs: list[str] | None = None) -> list[Batch]:
    configs = configs if configs is not None else sweep.configs
    plan = [
        Batch(pair, wl, cfg, float(temp), rep, sweep.tag)
        for pair in sweep.pairs
        for wl in sweep.workloads
        for cfg in configs
        for temp in sweep.temperatures
        for rep in range(sweep.repeats)
    ]
    random.Random(sweep.seed).shuffle(plan)
    return plan


def batch_paths(out_dir: Path, batch: Batch) -> tuple[Path, Path, Path]:
    base = Path(out_dir) / batch.batch_id
    return (base.with_name(base.name + ".jsonl"),
            base.with_name(base.name + ".jsonl.partial"),
            base.with_name(base.name + ".meta.json"))


def is_done(out_dir: Path, batch: Batch, n_expected: int | None = None) -> bool:
    """A batch is done when its JSONL and meta exist and, if ``n_expected`` is given, it covered
    that many prompts. The prompt check matters because sweeps share batch ids: a 5-prompt
    phase0 batch must not count as a finished full-size phase2 batch."""
    final, _, meta = batch_paths(out_dir, batch)
    if not (final.exists() and meta.exists()):
        return False
    if n_expected is None:
        return True
    try:
        return json.loads(meta.read_text()).get("n_prompts") == n_expected
    except (OSError, ValueError):
        return False


def load_workload(data_dir: Path, workload: str, limit: int | None = None) -> list[dict]:
    path = Path(data_dir) / f"{workload.lower()}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build workloads first (data/build_w1_w4.py, data/build_w5.py)")
    recs = sorted(read_jsonl(path), key=lambda r: r["id"])
    return recs[:limit] if limit else recs


def shuffled_prompts(prompts: list[dict], seed: int, batch: Batch) -> list[dict]:
    order = sorted(prompts, key=lambda r: r["id"])
    random.Random(f"{seed}:{batch.batch_id}").shuffle(order)
    return order


def episode_ordered_prompts(prompts: list[dict]) -> list[dict]:
    """Prompts in agent order: episode by episode (meta.entry_id), steps in meta.step_index order.
    This is the order a real agent sends them in, so a prompt cache can reuse the previous step."""
    def key(r: dict) -> tuple:
        m = r.get("meta") or {}
        if m.get("entry_id") is None or m.get("step_index") is None:
            raise ValueError(f"prompt {r['id']} has no meta.entry_id/step_index; cannot run in episode order")
        return (str(m["entry_id"]), int(m["step_index"]), r["id"])
    return sorted(prompts, key=key)


def request_seed(seed: int, prompt_id: str, repeat: int) -> int:
    """Sampling seed per prompt and repeat, identical across configs."""
    return int(hashlib.sha256(f"{seed}:{prompt_id}:{repeat}".encode()).hexdigest()[:8], 16)


def resolve_dynamic_configs(names: list[str], raw_dir: Path) -> list[str]:
    """Expand "@best_k:N[:PAIR]" / "@best_k_mlx:N[:PAIR]" from measured phase-2 results."""
    out: list[str] = []
    for name in names:
        if not name.startswith("@"):
            out.append(name)
            continue
        parts = name[1:].split(":")
        kind = parts[0]
        if kind not in ("best_k", "best_k_mlx") or len(parts) < 2:
            raise ValueError(f"unknown dynamic config {name!r}")
        n = int(parts[1])
        ref_pair = parts[2] if len(parts) > 2 else "A"
        from analysis.stats import best_k_values, load_raw, speedup_table

        rows = speedup_table(load_raw(raw_dir), n_boot=200)
        ks = best_k_values(rows, pair=ref_pair, backend="llamacpp", n=n)
        if len(ks) < n:
            raise SystemExit(
                f"{name}: found {len(ks)} measured DRAFT-k configs for pair {ref_pair} in {raw_dir}; "
                "run phase2 first"
            )
        prefix = "MLX-DRAFT" if kind == "best_k_mlx" else "DRAFT"
        out.extend(f"{prefix}-{k}" for k in ks)
    seen: set[str] = set()
    return [c for c in out if not (c in seen or seen.add(c))]


# ------------------------------------------------------------------- running
def make_row(batch: Batch, spec: SpecConfig, rec: dict, prepared: Any, gen: dict,
             error: str | None, order_index: int, req_seed: int, started_at: str,
             backend_info: dict, machine: str | None = None, cache_prompt: bool = False,
             ordered: bool = False) -> dict:
    row: dict[str, Any] = {
        "schema_version": 1,
        "batch_id": batch.batch_id,
        "pair": batch.pair,
        "backend": spec.backend,
        "workload": batch.workload,
        "config": batch.config,
        "config_kind": spec.kind,
        "k": spec.k,
        "spec_type": spec.spec_type,
        "repeat": batch.repeat,
        "temperature": batch.temperature,
        "seed": req_seed,
        "prompt_id": rec["id"],
        "order_index": order_index,
        "max_new_tokens": int(rec["max_new_tokens"]),
        "prompt_tokens": prepared.n_prompt_tokens if prepared is not None else None,
        "prompt_sha256": prepared.prompt_sha256 if prepared is not None else None,
        "context_tokens": (rec.get("meta") or {}).get("context_tokens"),
        "episode_id": (rec.get("meta") or {}).get("entry_id"),
        "step_index": (rec.get("meta") or {}).get("step_index"),
        "started_at": started_at,
        "backend_version": backend_info.get("version"),
        "machine": machine,
        "cache_prompt": bool(cache_prompt),
        "ordered": bool(ordered),
    }
    for k in RESULT_KEYS:
        row[k] = gen.get(k)
    for k, v in gen.items():  # backend-specific extras (e.g. prompt_tps on MLX)
        row.setdefault(k, v)
    timings = gen.get("timings") or {}
    row["server_cache_n"] = timings.get("cache_n")  # prompt tokens reused from the KV cache
    row["error"] = error
    return row


def summarize_rows(batch: Batch, rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    gen = [r["gen_tokens_per_s"] for r in ok if r.get("gen_tokens_per_s")]
    drafted = sum(r["draft_n"] for r in ok if r.get("draft_n"))
    accepted = sum(r["draft_n_accepted"] for r in ok if r.get("draft_n") and r.get("draft_n_accepted") is not None)
    return {
        "batch_id": batch.batch_id,
        "n": len(rows),
        "n_ok": len(ok),
        "n_errors": len(rows) - len(ok),
        "median_latency_s": statistics.median(lat) if lat else None,
        "median_gen_tokens_per_s": statistics.median(gen) if gen else None,
        "acceptance_pooled": accepted / drafted if drafted else None,
    }


def _fmt(x: Any, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def format_summary(s: dict) -> str:
    return (f"{s['batch_id']}: ok={s['n_ok']}/{s['n']} "
            f"median_latency={_fmt(s['median_latency_s'], '.3f')}s "
            f"median_gen={_fmt(s['median_gen_tokens_per_s'], '.1f')} tok/s "
            f"acceptance={_fmt(s['acceptance_pooled'], '.3f')}")


def _dump_rendered(path: Path, prepared: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"===== {prepared.prompt_id} ({prepared.n_prompt_tokens} tokens) =====\n")
        f.write(prepared.rendered_text)
        f.write("\n\n")


def run_batch(batch: Batch, prompts: list[dict], backend: Any, spec: SpecConfig, out_dir: Path, *,
              seed: int, warmup: bool = True, thermal_note: str = "", rendered_dir: Path | None = None,
              extra_meta: dict | None = None, cache_prompt: bool = False, ordered: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path, partial_path, meta_path = batch_paths(out_dir, batch)
    if partial_path.exists():
        partial_path.unlink()
    order = episode_ordered_prompts(prompts) if ordered else shuffled_prompts(prompts, seed, batch)
    if cache_prompt:
        if not getattr(backend, "supports_cache_prompt", False):
            raise ValueError(f"backend {type(backend).__name__} does not support cache_prompt")
        backend.cache_prompt = True
    dump_path = None
    if rendered_dir is not None:
        p = Path(rendered_dir) / f"{batch.pair}__{spec.backend}__{batch.workload}.txt"
        dump_path = None if p.exists() else p

    meta: dict[str, Any] = {
        **dataclasses.asdict(batch),
        "batch_id": batch.batch_id,
        "config_kind": spec.kind,
        "k": spec.k,
        "spec_type": spec.spec_type,
        "backend": spec.backend,
        "n_prompts": len(order),
        "prompt_order": [p["id"] for p in order],
        "seed": seed,
        "cache_prompt": bool(cache_prompt),
        "ordered": bool(ordered),
        "thermal_note": thermal_note,
        "started_at": now_iso(),
        "thermal_start": thermal_snapshot(),
        "host": host_info(),
        "machine": machine_label(),
        "git_commit": git_commit(),
        **(extra_meta or {}),
    }
    rows: list[dict] = []
    backend.start()
    try:
        meta["backend_info"] = backend.info
        if warmup and order:
            # With a prompt cache, warming up on the first prompt would pre-fill its prefix and make
            # the first measured step look cached. Warm up on the last prompt (another episode) instead.
            w = order[-1] if cache_prompt else order[0]
            meta["warmup"] = {"prompt_id": w["id"], "discarded": True, "error": None}
            try:
                wp = backend.prepare(w)
                backend.generate(wp, min(WARMUP_MAX_TOKENS, int(w["max_new_tokens"])), batch.temperature, seed)
            except Exception as e:
                if not backend.is_alive():
                    raise
                meta["warmup"]["error"] = f"{type(e).__name__}: {e}"
        with open(partial_path, "w", encoding="utf-8") as fh:
            for i, rec in enumerate(order):
                started = now_iso()
                req_seed = request_seed(seed, rec["id"], batch.repeat)
                prepared = None
                gen: dict = {}
                error = None
                try:
                    prepared = backend.prepare(rec)
                    if dump_path is not None and i < RENDERED_SAMPLES:
                        _dump_rendered(dump_path, prepared)
                    gen = backend.generate(prepared, int(rec["max_new_tokens"]), batch.temperature, req_seed)
                except Exception as e:  # recorded per request; a dead server aborts the batch
                    if not backend.is_alive():
                        raise RuntimeError(f"backend died during {batch.batch_id} at {rec['id']}: {e}") from e
                    error = f"{type(e).__name__}: {e}"
                row = make_row(batch, spec, rec, prepared, gen, error, i, req_seed, started, backend.info,
                               machine=meta.get("machine"), cache_prompt=cache_prompt, ordered=ordered)
                append_jsonl(fh, row)
                rows.append(row)
    finally:
        backend.stop()
        meta["backend_info"] = backend.info
    meta["finished_at"] = now_iso()
    meta["thermal_end"] = thermal_snapshot()
    summary = summarize_rows(batch, rows)
    meta["summary"] = summary
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    partial_path.replace(final_path)
    return summary


def _record_skip(out_dir: Path, batch: Batch, reason: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "_skipped.jsonl", "a", encoding="utf-8") as fh:
        append_jsonl(fh, {"batch_id": batch.batch_id, "reason": reason, "at": now_iso()})


def start_keep_awake() -> subprocess.Popen | None:
    """Stop the OS from sleeping while this process lives. Never raises.

    macOS: ``caffeinate -dims -w <pid>``. Linux: ``systemd-inhibit`` holding a
    sleep/idle lock until this process exits. Elsewhere: nothing (keep the
    machine awake yourself)."""
    pid = str(os.getpid())
    try:
        if sys.platform == "darwin":
            return subprocess.Popen(["caffeinate", "-dims", "-w", pid])
        if sys.platform.startswith("linux") and shutil.which("systemd-inhibit"):
            waiter = f"while kill -0 {pid} 2>/dev/null; do sleep 5; done"
            return subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", "--who=spec-decode-agents",
                                     "--why=benchmark running", "sh", "-c", waiter],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    return None


start_caffeinate = start_keep_awake  # backward-compatible name


# ---------------------------------------------------------------------- main
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True, help="sweep name in sweeps.yaml")
    ap.add_argument("--pairs-config", default=str(ROOT / "configs" / "pairs.yaml"))
    ap.add_argument("--sweeps-config", default=str(ROOT / "configs" / "sweeps.yaml"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--log-dir", default=str(ROOT / "results" / "logs"))
    ap.add_argument("--rendered-dir", default=str(ROOT / "results" / "rendered"))
    ap.add_argument("--pairs", nargs="+")
    ap.add_argument("--workloads", nargs="+")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--temperatures", nargs="+", type=float)
    ap.add_argument("--limit", type=int, help="max prompts per workload")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--port", type=int)
    ap.add_argument("--thermal-note", default="", help="free-text note stored with every batch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-keep-awake", "--no-caffeinate", dest="no_caffeinate", action="store_true",
                    help="do not hold a sleep inhibitor while running")
    ap.add_argument("--machine", help="machine label stored on every record (default: derived from host info)")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    return ap.parse_args(argv)


def apply_overrides(sweep: SweepSpec, args: argparse.Namespace) -> SweepSpec:
    changes: dict[str, Any] = {}
    if args.pairs:
        changes["pairs"] = args.pairs
    if args.workloads:
        changes["workloads"] = {w: sweep.workloads.get(w) for w in args.workloads}
    if args.configs:
        changes["configs"] = args.configs
    if args.repeats is not None:
        changes["repeats"] = args.repeats
    if args.temperatures:
        changes["temperatures"] = args.temperatures
    if args.seed is not None:
        changes["seed"] = args.seed
    if args.no_warmup:
        changes["warmup"] = False
    return dataclasses.replace(sweep, **changes)


def main(argv: list[str] | None = None, backend_factory: Callable | None = None) -> int:
    args = parse_args(argv)
    pairs, settings = load_pairs_file(args.pairs_config)
    sweeps, declared, _ = load_sweeps_file(args.sweeps_config)
    if args.sweep not in sweeps:
        print(f"unknown sweep {args.sweep!r}; available: {', '.join(sweeps)}", file=sys.stderr)
        return 2
    sweep = apply_overrides(sweeps[args.sweep], args)
    out_dir, log_dir = Path(args.out_dir), Path(args.log_dir)
    if sweep.out_dir and args.out_dir == str(DEFAULT_OUT_DIR):
        out_dir = ROOT / sweep.out_dir  # e.g. phase6_cache keeps its records out of results/raw
    configs = resolve_dynamic_configs(sweep.configs, out_dir)
    specs = {c: parse_config_name(c, declared) for c in configs}
    for p in sweep.pairs:
        if p not in pairs:
            print(f"unknown pair {p!r}; available: {', '.join(pairs)}", file=sys.stderr)
            return 2

    plan = expand_plan(sweep, configs)

    def expected_n(workload: str) -> int | None:
        limit = sweep.workloads.get(workload)
        if args.limit:
            limit = min(limit, args.limit) if limit else args.limit
        path = Path(args.data_dir) / f"{workload.lower()}.jsonl"
        if not path.exists():
            return -1  # workload not built yet: nothing can count as done
        n = sum(1 for line in path.open(encoding="utf-8") if line.strip())
        return min(n, limit) if limit else n

    n_by_wl = {wl: expected_n(wl) for wl in {b.workload for b in plan}}
    pending = [b for b in plan if not is_done(out_dir, b, n_by_wl[b.workload])]
    print(f"sweep {sweep.name}: {len(plan)} batches planned, {len(plan) - len(pending)} done, "
          f"{len(pending)} to run")
    if args.dry_run:
        for b in plan:
            print(f"  {'done ' if b not in pending else 'todo '} {b.batch_id}")
        return 0

    if backend_factory is None:
        from src.backends import make_backend

        backend_factory = make_backend
    caff = None if args.no_caffeinate else start_keep_awake()
    machine = args.machine or machine_label()
    prompts_cache: dict[str, list[dict]] = {}
    summaries, n_skipped = [], 0
    try:
        for i, batch in enumerate(pending, 1):
            spec = specs[batch.config]
            limit = sweep.workloads.get(batch.workload)
            if args.limit:
                limit = min(limit, args.limit) if limit else args.limit
            key = f"{batch.workload}:{limit}"
            if key not in prompts_cache:
                prompts_cache[key] = load_workload(Path(args.data_dir), batch.workload, limit)
            print(f"[{i}/{len(pending)}] {batch.batch_id} ({len(prompts_cache[key])} prompts) started {now_iso()}")
            try:
                backend = backend_factory(pairs[batch.pair], spec, settings,
                                          log_dir / f"{batch.batch_id}.log", args.port)
                summary = run_batch(
                    batch, prompts_cache[key], backend, spec, out_dir,
                    seed=sweep.seed, warmup=sweep.warmup, thermal_note=args.thermal_note,
                    rendered_dir=Path(args.rendered_dir) if args.rendered_dir else None,
                    extra_meta={"sweep": sweep.name, "machine": machine},
                    cache_prompt=sweep.cache_prompt, ordered=sweep.ordered,
                )
            except UnsupportedConfig as e:
                print(f"  skipped (unsupported): {e}")
                _record_skip(out_dir, batch, f"unsupported: {e}")
                n_skipped += 1
                continue
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                _record_skip(out_dir, batch, f"error: {type(e).__name__}: {e}")
                n_skipped += 1
                if args.stop_on_error:
                    raise
                continue
            summaries.append(summary)
            print("  " + format_summary(summary))
    finally:
        if caff is not None:
            caff.terminate()
    print(f"finished: {len(summaries)} batches run, {n_skipped} skipped/failed")
    return 0 if n_skipped == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
