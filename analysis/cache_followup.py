"""Follow-up (phase6_cache): does a prompt cache rescue speculation on long agent contexts (W5)?

The main sweeps send ``cache_prompt: false``, so every W5 step re-reads its whole context.
Real agents keep the KV cache between steps; then each step only prefills the new tokens.
phase6_cache replays W5 in episode order with ``cache_prompt: true`` (records in
``results/raw_cache``). This module compares it with the uncached phase2 W5 records:

1. Cache hit rate: llama-server reports ``timings.prompt_n`` (tokens actually processed)
   and ``timings.cache_n`` (tokens reused). Hit rate = 1 - sum(prompt_n) / sum(prompt tokens).
2. Per-step and per-episode speedup of the speculative config vs BASE, cached and uncached,
   plus the time split and the Amdahl check (same code as the main tables).
3. Draft-context check: speculative requests' ``prompt_ms`` includes the draft model's own
   prefill. If the draft re-read the whole context while the target used the cache,
   the speculative/BASE prefill ratio would jump in the cached run.

    python -m analysis.cache_followup
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from analysis.agent_metrics import episode_table, time_split_table
from analysis.stats import bootstrap_ratio_ci, fmt, load_raw, per_prompt_median, usable, write_csv
from src.common import ROOT, display_path

SUMMARY_START = "<!-- cache_followup:start -->"
SUMMARY_END = "<!-- cache_followup:end -->"


def select(records: Iterable[dict], pair: str, configs: tuple[str, ...], workload: str = "W5",
           temperature: float = 0.0) -> list[dict]:
    return [r for r in usable(records)
            if r["pair"] == pair and r["workload"] == workload and r["backend"] == "llamacpp"
            and r["config"] in configs and float(r["temperature"]) == temperature]


def cache_hit_table(records: Iterable[dict]) -> list[dict]:
    """Per config: share of prompt tokens served from the KV cache, overall and for the
    first step of an episode vs later steps."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in usable(records):
        if r.get("prompt_tokens") is None or r.get("server_prompt_n") is None:
            continue
        step = r.get("step_index")
        kind = "first step" if step == 0 else "later steps"
        groups[(r["config"], "all steps")].append(r)
        groups[(r["config"], kind)].append(r)
    rows = []
    for (cfg, kind), rs in sorted(groups.items()):
        total = sum(r["prompt_tokens"] for r in rs)
        processed = sum(r["server_prompt_n"] for r in rs)
        cached = sum(r.get("server_cache_n") or 0 for r in rs)
        per_req = [1 - r["server_prompt_n"] / r["prompt_tokens"] for r in rs if r["prompt_tokens"]]
        rows.append({
            "config": cfg, "steps": kind, "n_requests": len(rs),
            "prompt_tokens_mean": total / len(rs), "processed_tokens_mean": processed / len(rs),
            "hit_rate_pooled": 1 - processed / total if total else None,
            "hit_rate_median": float(np.median(per_req)) if per_req else None,
            "cache_n_mean": cached / len(rs),
        })
    return rows


def step_speedup(records: list[dict], config: str, base: str = "BASE", n_boot: int = 2000,
                 seed: int = 0) -> dict:
    """Mean BASE step latency / mean config step latency over the same steps (median over repeats)."""
    lat = per_prompt_median(records, "latency_s")
    by_cfg = {cfg: d for (g, cfg), d in lat.items()}
    if base not in by_cfg or config not in by_cfg:
        return {}
    common = sorted(set(by_cfg[base]) & set(by_cfg[config]))
    b = [by_cfg[base][p] for p in common]
    c = [by_cfg[config][p] for p in common]
    point, lo, hi = bootstrap_ratio_ci(b, c, n_boot, seed)
    return {"n_steps": len(common), "base_step_s_mean": float(np.mean(b)), "config_step_s_mean": float(np.mean(c)),
            "step_speedup": point, "ci_lo": lo, "ci_hi": hi,
            "share_steps_faster": float(np.mean([x / y > 1 for x, y in zip(b, c)]))}


def cross_speedup(num_recs: list[dict], den_recs: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Speedup of one record set over another on the same prompts (e.g. cached BASE vs uncached BASE)."""
    a = next(iter(per_prompt_median(num_recs, "latency_s").values()), {})
    b = next(iter(per_prompt_median(den_recs, "latency_s").values()), {})
    common = sorted(set(a) & set(b))
    point, lo, hi = bootstrap_ratio_ci([a[p] for p in common], [b[p] for p in common], n_boot, seed)
    return {"n_steps": len(common), "speedup": point, "ci_lo": lo, "ci_hi": hi}


def prefill_check(records: list[dict], config: str, base: str = "BASE") -> dict:
    """Mean prefill time per request and per processed token, config vs BASE."""
    out = {}
    for cfg in (base, config):
        rs = [r for r in records if r["config"] == cfg and r.get("prompt_ms") is not None]
        if not rs:
            return {}
        n_proc = sum(r.get("server_prompt_n") or 0 for r in rs)
        out[cfg] = {"prefill_ms_mean": float(np.mean([r["prompt_ms"] for r in rs])),
                    "ms_per_processed_token": sum(r["prompt_ms"] for r in rs) / n_proc if n_proc else None}
    return {"base_prefill_ms_mean": out[base]["prefill_ms_mean"],
            "config_prefill_ms_mean": out[config]["prefill_ms_mean"],
            "config_over_base_prefill": out[config]["prefill_ms_mean"] / out[base]["prefill_ms_mean"],
            "base_ms_per_processed_token": out[base]["ms_per_processed_token"],
            "config_ms_per_processed_token": out[config]["ms_per_processed_token"]}


def compare(uncached: list[dict], cached: list[dict], config: str = "DRAFT-4", n_boot: int = 2000) -> dict:
    """Everything the follow-up reports, for one speculative config vs BASE."""
    res: dict = {"config": config, "cache_hits": cache_hit_table(cached)}
    for name, recs in (("uncached", uncached), ("cached", cached)):
        ts = time_split_table(recs, min(n_boot, 1000))
        split = [r for r in ts if r["config"] == config]
        split_base = [r for r in ts if r["config"] == "BASE"]
        eps = [r for r in episode_table(recs, min(n_boot, 1000)) if r["config"] == config]
        res[name] = {
            "step": step_speedup(recs, config, n_boot=n_boot),
            "time_split": split[0] if split else {},
            "time_split_base": split_base[0] if split_base else {},
            "episodes": eps[0] if eps else {},
            "prefill_check": prefill_check(recs, config),
        }
    pick = lambda recs, cfg: [r for r in recs if r["config"] == cfg]  # noqa: E731
    res["cache_effect"] = {
        "BASE cached vs BASE uncached": cross_speedup(pick(uncached, "BASE"), pick(cached, "BASE"), n_boot),
        f"{config} cached vs {config} uncached": cross_speedup(pick(uncached, config), pick(cached, config), n_boot),
        f"{config} cached vs BASE uncached": cross_speedup(pick(uncached, "BASE"), pick(cached, config), n_boot),
    }
    res["per_episode"] = per_episode_rows(uncached, cached, config)
    return res


def per_episode_rows(uncached: list[dict], cached: list[dict], config: str) -> list[dict]:
    """Episode-level speedup (sum of BASE step latencies / sum of config step latencies), both runs."""
    out: dict[str, dict] = defaultdict(dict)
    for name, recs in (("uncached", uncached), ("cached", cached)):
        lat = {cfg: d for (g, cfg), d in per_prompt_median(recs, "latency_s").items()}
        ep_of = {r["prompt_id"]: r.get("episode_id") for r in recs}
        if "BASE" not in lat or config not in lat:
            continue
        sums: dict = defaultdict(lambda: [0.0, 0.0, 0])
        for pid in set(lat["BASE"]) & set(lat[config]):
            s = sums[ep_of[pid]]
            s[0] += lat["BASE"][pid]
            s[1] += lat[config][pid]
            s[2] += 1
        for ep, (b, c, n) in sums.items():
            out[ep].update({"episode_id": ep, "n_steps": n, f"{name}_base_s": b, f"{name}_config_s": c,
                            f"{name}_speedup": b / c if c else None})
    return sorted(out.values(), key=lambda r: r["episode_id"] or "")


def summary_lines(res: dict, sources: dict[str, str]) -> list[str]:
    cfg = res["config"]
    L = [SUMMARY_START, "", f"## Follow-up: prompt cache on W5 ({cfg} vs BASE, pair A)", "",
         "phase6_cache replays W5 episode by episode with `cache_prompt: true` (2 repeats), so each step reuses "
         "the KV cache of the previous one. The uncached reference is phase2 (same steps, `cache_prompt: false`, "
         f"3 repeats). Records: [{sources['cached']}] and [{sources['uncached']}]. Tables: [{sources['table']}].", "",
         "Cache hit rate (share of prompt tokens served from the KV cache, cached run):", "",
         "| Config | Steps | Requests | Mean prompt tokens | Mean tokens processed | Hit rate (pooled) | Hit rate (median step) |",
         "|---|---|---|---|---|---|---|"]
    for r in res["cache_hits"]:
        L.append(f"| {r['config']} | {r['steps']} | {r['n_requests']} | {r['prompt_tokens_mean']:.0f} | "
                 f"{r['processed_tokens_mean']:.0f} | {fmt(r['hit_rate_pooled'])} | {fmt(r['hit_rate_median'])} |")
    L += ["", f"{cfg} vs BASE, uncached vs cached:", "",
          "| Run | Step speedup [95% CI] | Episode speedup [95% CI] | Episodes faster | BASE prefill share | "
          "Decode speedup | Amdahl prediction | BASE mean step (s) | Spec/BASE prefill time |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in ("uncached", "cached"):
        s, e, t, p = (res[name][k] for k in ("step", "episodes", "time_split", "prefill_check"))
        L.append(
            f"| {name} | {fmt(s.get('step_speedup'))} [{fmt(s.get('ci_lo'))}, {fmt(s.get('ci_hi'))}] | "
            f"{fmt(e.get('episode_speedup'))} [{fmt(e.get('ci_lo'))}, {fmt(e.get('ci_hi'))}] | "
            f"{fmt(e.get('share_episodes_faster'))} | {fmt(t.get('base_prefill_share'))} | "
            f"{fmt(t.get('decode_speedup'))} | {fmt(t.get('amdahl_predicted_e2e'))} | "
            f"{fmt(s.get('base_step_s_mean'))} | {fmt(p.get('config_over_base_prefill'))} |")
    L += ["", "Effect of the cache itself (same steps, latency ratio):", ""]
    for k, v in res["cache_effect"].items():
        L.append(f"- {k}: {fmt(v.get('speedup'))}x [{fmt(v.get('ci_lo'))}, {fmt(v.get('ci_hi'))}] over "
                 f"{v.get('n_steps')} steps")
    L += ["", SUMMARY_END]
    return L


def update_summary(path: Path, lines: list[str]) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    block = "\n".join(lines) + "\n"
    if SUMMARY_START in text and SUMMARY_END in text:
        pre, rest = text.split(SUMMARY_START, 1)
        post = rest.split(SUMMARY_END, 1)[1].lstrip("\n")
        text = pre + block + post
    else:
        text = text.rstrip("\n") + "\n\n" + block
    path.write_text(text, encoding="utf-8")


def plot(res: dict, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plots import color, save

    cfg = res["config"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    labels, pre, dec = [], [], []
    for name in ("uncached", "cached"):
        t, tb = res[name]["time_split"], res[name]["time_split_base"]
        if not t or not tb:
            continue
        labels += [f"BASE\n{name}", f"{cfg}\n{name}"]
        pre += [tb["prefill_s_mean"], t["prefill_s_mean"]]
        dec += [tb["decode_s_mean"], t["decode_s_mean"]]
    x = np.arange(len(labels))
    c = color("W5")
    a1.bar(x, pre, color=c, alpha=0.95, label="prefill (reading the prompt)")
    a1.bar(x, dec, bottom=pre, color=c, alpha=0.35, label="decode (writing the answer)")
    a1.set_xticks(x, labels, fontsize=8)
    a1.set_ylabel("Mean time per agent step (s)")
    a1.set_title("A prompt cache removes most of the prefill")
    a1.legend(fontsize=8, frameon=False)
    a1.grid(axis="y", alpha=0.3)

    names, vals, los, his = [], [], [], []
    for name in ("uncached", "cached"):
        for kind, key, row in (("per step", "step_speedup", res[name]["step"]),
                               ("per episode", "episode_speedup", res[name]["episodes"])):
            if not row:
                continue
            names.append(f"{name}\n{kind}")
            vals.append(row[key])
            los.append(row[key] - row["ci_lo"] if row.get("ci_lo") is not None else 0)
            his.append(row["ci_hi"] - row[key] if row.get("ci_hi") is not None else 0)
    x2 = np.arange(len(names))
    a2.bar(x2, vals, color=[c if "cached" == n.split("\n")[0] else "#bbbbbb" for n in names],
           yerr=[los, his], capsize=3)
    for i, v in enumerate(vals):
        a2.text(i, v + his[i] + 0.02, f"{v:.2f}×", ha="center", fontsize=8)
    a2.axhline(1.0, color="black", linestyle="--", linewidth=1)
    a2.set_xticks(x2, names, fontsize=8)
    a2.set_ylabel(f"{cfg} speedup vs BASE (×), 95% CI")
    a2.set_title("With a prompt cache, speculation wins on W5")
    a2.grid(axis="y", alpha=0.3)
    return save(fig, out_dir, "fig9_prompt_cache")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--cache-dir", default=str(ROOT / "results" / "raw_cache"))
    ap.add_argument("--tables-dir", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--fig-dir", default=str(ROOT / "figures"))
    ap.add_argument("--summary", default=str(ROOT / "results" / "SUMMARY.md"))
    ap.add_argument("--pair", default="A")
    ap.add_argument("--config", default="DRAFT-4")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    configs = ("BASE", args.config)
    uncached = select(load_raw(args.raw_dir), args.pair, configs)
    cached = select(load_raw(args.cache_dir, include_cached=True), args.pair, configs)
    if not cached or not uncached:
        print("no cached or uncached W5 records found")
        return 1
    res = compare(uncached, cached, args.config, args.n_boot)
    tables = Path(args.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    jpath = tables / "cache_followup.json"
    jpath.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    write_csv(res["cache_hits"], tables / "cache_hits.csv")
    write_csv(res["per_episode"], tables / "cache_episodes.csv")
    sources = {"cached": display_path(Path(args.cache_dir)), "uncached": display_path(Path(args.raw_dir)),
               "table": display_path(jpath)}
    update_summary(Path(args.summary), summary_lines(res, sources))
    for p in [jpath, *plot(res, Path(args.fig_dir))]:
        print("wrote", display_path(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
