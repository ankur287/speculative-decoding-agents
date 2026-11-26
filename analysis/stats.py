"""Speedups with bootstrap CIs, acceptance tables, break-even fit, length buckets, drift.

Definitions (also in README):
  * per-prompt latency  = median end-to-end latency over repeats
  * speedup (workload)  = mean BASE latency / mean config latency over the same
                          prompts; 95% CI by bootstrap resampling of prompts (paired)
  * request speedup     = BASE per-prompt median latency / this request's latency
  * break-even          = acceptance where a fit of request speedup on acceptance
                          crosses 1.0 (RQ2's rule of thumb)

    python -m analysis.stats            # writes results/tables/* and results/SUMMARY.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.common import ROOT, display_path, now_iso, read_jsonl
from src.configs import baseline_name

WORKLOAD_ORDER = ["W1", "W2", "W3", "W4", "W5"]
LENGTH_BUCKETS = [(0, 32, "<32"), (32, 128, "32-127"), (128, 256, "128-255"), (256, 10**9, "256+")]
SPECULATIVE_KINDS = ("draft", "ngram", "draft+ngram")


# ------------------------------------------------------------------- loading
def load_raw(raw_dir: str | Path, include_cached: bool = False) -> list[dict]:
    """All request records under ``raw_dir``. Records made with ``cache_prompt: true`` (the phase6_cache
    follow-up) measure a different thing, so they are left out unless ``include_cached``."""
    recs: list[dict] = []
    for p in sorted(Path(raw_dir).glob("*.jsonl")):
        if p.name.startswith("_"):
            continue
        src = display_path(p)
        for r in read_jsonl(p):
            if r.get("cache_prompt") and not include_cached:
                continue
            r["_source"] = src
            recs.append(r)
    return recs


def usable(records: Iterable[dict]) -> list[dict]:
    return [r for r in records if not r.get("error") and isinstance(r.get("latency_s"), (int, float))
            and r["latency_s"] > 0]


def _gkey(r: dict) -> tuple:
    return (r["pair"], r["backend"], r["workload"], float(r["temperature"]))


def _wl_index(w: str) -> int:
    return WORKLOAD_ORDER.index(w) if w in WORKLOAD_ORDER else len(WORKLOAD_ORDER)


def per_prompt_median(records: Iterable[dict], field: str = "latency_s") -> dict[tuple, dict[str, float]]:
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        v = r.get(field)
        if v is None:
            continue
        buckets[(_gkey(r), r["config"])][r["prompt_id"]].append(float(v))
    return {k: {pid: float(np.median(v)) for pid, v in d.items()} for k, d in buckets.items()}


# ----------------------------------------------------------------- bootstrap
def bootstrap_ratio_ci(num: Sequence[float], den: Sequence[float], n_boot: int = 2000, seed: int = 0,
                       alpha: float = 0.05) -> tuple[float | None, float | None, float | None]:
    """Ratio of means num/den with a paired bootstrap CI over items."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if len(num) == 0 or len(num) != len(den) or den.mean() == 0:
        return None, None, None
    point = float(num.mean() / den.mean())
    if len(num) < 2:
        return point, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.percentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> tuple[float | None, float | None, float | None]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return None, None, None
    point = float(v.mean())
    if len(v) < 2:
        return point, None, None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


# -------------------------------------------------------------------- tables
def _config_meta(records: Iterable[dict]) -> dict[tuple, dict]:
    meta: dict[tuple, dict] = {}
    for r in records:
        m = meta.setdefault((_gkey(r), r["config"]), {
            "config_kind": r.get("config_kind"), "k": r.get("k"), "spec_type": r.get("spec_type"),
            "sources": set(), "accepted": 0, "drafted": 0, "n_requests": 0, "gen_tps": [],
        })
        m["sources"].add(r.get("_source") or "?")
        m["n_requests"] += 1
        if r.get("draft_n") and r.get("draft_n_accepted") is not None:
            m["accepted"] += r["draft_n_accepted"]
            m["drafted"] += r["draft_n"]
        if r.get("gen_tokens_per_s"):
            m["gen_tps"].append(float(r["gen_tokens_per_s"]))
    return meta


def speedup_table(records: Iterable[dict], n_boot: int = 2000, seed: int = 0) -> list[dict]:
    recs = usable(records)
    lat = per_prompt_median(recs, "latency_s")
    meta = _config_meta(recs)
    rows = []
    for (g, cfg), cfg_lat in lat.items():
        pair, backend, workload, temp = g
        base = baseline_name(backend)
        if cfg == base or (g, base) not in lat:
            continue
        base_lat = lat[(g, base)]
        common = sorted(set(base_lat) & set(cfg_lat))
        if not common:
            continue
        b = np.array([base_lat[p] for p in common])
        c = np.array([cfg_lat[p] for p in common])
        point, lo, hi = bootstrap_ratio_ci(b, c, n_boot, seed)
        m, bm = meta[(g, cfg)], meta[(g, base)]
        rows.append({
            "pair": pair, "backend": backend, "workload": workload, "temperature": temp,
            "config": cfg, "config_kind": m["config_kind"], "k": m["k"], "spec_type": m["spec_type"],
            "n_prompts": len(common), "n_requests": m["n_requests"],
            "base_latency_mean_s": float(b.mean()), "config_latency_mean_s": float(c.mean()),
            "speedup": point, "ci_lo": lo, "ci_hi": hi,
            "acceptance_pooled": m["accepted"] / m["drafted"] if m["drafted"] else None,
            "gen_tps_median": float(np.median(m["gen_tps"])) if m["gen_tps"] else None,
            "base_gen_tps_median": float(np.median(bm["gen_tps"])) if bm["gen_tps"] else None,
            "sources": ";".join(sorted(m["sources"] | bm["sources"])),
        })
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], _wl_index(r["workload"]),
                             r["config_kind"] or "", r["k"] or 0, r["config"]))
    return rows


def acceptance_table(records: Iterable[dict], n_boot: int = 2000, seed: int = 0) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in usable(records):
        if r.get("acceptance_rate") is not None and r.get("draft_n"):
            groups[(_gkey(r), r["config"])].append(r)
    rows = []
    for (g, cfg), rs in groups.items():
        by_prompt: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for r in rs:
            by_prompt[r["prompt_id"]][0] += r["draft_n_accepted"]
            by_prompt[r["prompt_id"]][1] += r["draft_n"]
        vals = [a / d for a, d in by_prompt.values() if d > 0]
        mean, lo, hi = bootstrap_mean_ci(vals, n_boot, seed)
        acc = sum(r["draft_n_accepted"] for r in rs)
        drafted = sum(r["draft_n"] for r in rs)
        rows.append({
            "pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
            "config_kind": rs[0].get("config_kind"), "k": rs[0].get("k"), "spec_type": rs[0].get("spec_type"),
            "n_prompts": len(vals), "n_requests": len(rs),
            "acceptance_mean": mean, "ci_lo": lo, "ci_hi": hi,
            "acceptance_pooled": acc / drafted if drafted else None,
            "sources": ";".join(sorted({r.get("_source") or "?" for r in rs})),
        })
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], _wl_index(r["workload"]),
                             r["config_kind"] or "", r["k"] or 0, r["config"]))
    return rows


def request_points(records: Iterable[dict]) -> list[dict]:
    recs = usable(records)
    lat = per_prompt_median(recs, "latency_s")
    pts = []
    for r in recs:
        base = baseline_name(r["backend"])
        if r["config"] == base:
            continue
        bl = lat.get((_gkey(r), base), {}).get(r["prompt_id"])
        if bl is None:
            continue
        pts.append({
            "pair": r["pair"], "backend": r["backend"], "workload": r["workload"],
            "temperature": float(r["temperature"]), "config": r["config"],
            "config_kind": r.get("config_kind"), "k": r.get("k"), "spec_type": r.get("spec_type"),
            "prompt_id": r["prompt_id"], "repeat": r.get("repeat"),
            "acceptance": r.get("acceptance_rate"), "speedup": bl / r["latency_s"],
            "latency_s": r["latency_s"], "base_latency_s": bl,
            "n_output_tokens": r.get("n_output_tokens"), "prompt_tokens": r.get("prompt_tokens"),
            "context_tokens": r.get("context_tokens") or r.get("prompt_tokens"),
            "_source": r.get("_source"),
        })
    return pts


# ----------------------------------------------------------------- break-even
def fit_break_even(acceptance: Sequence[float], speedup: Sequence[float], method: str = "linear",
                   n_boot: int = 1000, seed: int = 0) -> dict:
    """Fit speedup ~ acceptance and return where the fit crosses speedup = 1.0.

    method="linear":    speedup = a + b * acceptance
    method="loglinear": log(speedup) = a + b * acceptance   (crossing where log = 0)
    """
    if method not in ("linear", "loglinear"):
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(acceptance, dtype=float)
    y = np.asarray(speedup, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[ok], y[ok]
    res: dict[str, Any] = {"method": method, "n": int(len(x)), "intercept": None, "slope": None, "r2": None,
                           "break_even": None, "ci_lo": None, "ci_hi": None, "in_range": False}
    if len(x) < 3 or np.ptp(x) == 0:
        return res

    def fit(xx: np.ndarray, yy: np.ndarray) -> tuple[float, float, float | None]:
        yt = np.log(yy) if method == "loglinear" else yy
        target = 0.0 if method == "loglinear" else 1.0
        slope, intercept = np.polyfit(xx, yt, 1)
        if slope == 0:
            return float(slope), float(intercept), None
        return float(slope), float(intercept), float((target - intercept) / slope)

    slope, intercept, be = fit(x, y)
    yt = np.log(y) if method == "loglinear" else y
    pred = intercept + slope * x
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    res.update(slope=slope, intercept=intercept, break_even=be,
               r2=(1 - float(((yt - pred) ** 2).sum()) / ss_tot) if ss_tot > 0 else None)
    if be is not None:
        res["in_range"] = bool(0.0 <= be <= 1.0)
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(x), len(x))
            if np.ptp(x[idx]) == 0:
                continue
            _, _, b = fit(x[idx], y[idx])
            if b is not None and np.isfinite(b):
                boots.append(b)
        if len(boots) >= 10:
            lo, hi = np.percentile(boots, [2.5, 97.5])
            res["ci_lo"], res["ci_hi"] = float(lo), float(hi)
    return res


def break_even_report(points: Iterable[dict], method: str = "linear", n_boot: int = 1000,
                      seed: int = 0, temperature: float = 0.0) -> dict:
    """Per pair (llama.cpp, given temperature): overall fit and one fit per k."""
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for p in points:
        if (p["backend"] == "llamacpp" and p["temperature"] == temperature
                and p["config_kind"] in SPECULATIVE_KINDS and p.get("acceptance") is not None):
            by_pair[p["pair"]].append(p)
    out = {}
    for pair, pts in sorted(by_pair.items()):
        overall = fit_break_even([p["acceptance"] for p in pts], [p["speedup"] for p in pts], method, n_boot, seed)
        by_k = {}
        for k in sorted({p["k"] for p in pts if p.get("k")}):
            sub = [p for p in pts if p.get("k") == k and p["config_kind"] == "draft"]
            if sub:
                by_k[str(k)] = fit_break_even([p["acceptance"] for p in sub], [p["speedup"] for p in sub],
                                              method, n_boot, seed)
        out[pair] = {"overall": overall, "by_k": by_k, "temperature": temperature,
                     "sources": sorted({p.get("_source") or "?" for p in pts})}
    return out


def best_k_values(speedup_rows: Iterable[dict], pair: str = "A", backend: str = "llamacpp", n: int = 2,
                  temperature: float = 0.0) -> list[int]:
    """k values ranked by geometric-mean speedup across workloads (measured rows only)."""
    scores: dict[int, list[float]] = defaultdict(list)
    for r in speedup_rows:
        if (r["pair"] == pair and r["backend"] == backend and r["config_kind"] in ("draft", "mlx_draft")
                and float(r["temperature"]) == temperature and r.get("k") and r.get("speedup")):
            scores[int(r["k"])].append(math.log(r["speedup"]))
    ranked = sorted(scores, key=lambda k: (-float(np.mean(scores[k])), k))
    return ranked[:n]


# ------------------------------------------------------- buckets and drift
def bucket_of(n_tokens: float) -> str:
    for lo, hi, label in LENGTH_BUCKETS:
        if lo <= n_tokens < hi:
            return label
    return LENGTH_BUCKETS[-1][2]


def bucket_table(records: Iterable[dict], n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Speedup by output-length bucket. The bucket comes from BASE's output length."""
    recs = usable(records)
    lat = per_prompt_median(recs, "latency_s")
    outlen = per_prompt_median(recs, "n_output_tokens")
    rows = []
    for (g, cfg), cfg_lat in lat.items():
        base = baseline_name(g[1])
        if cfg == base or (g, base) not in lat:
            continue
        base_lat, base_len = lat[(g, base)], outlen.get((g, base), {})
        by_bucket: dict[str, list[str]] = defaultdict(list)
        for pid in sorted(set(base_lat) & set(cfg_lat)):
            if pid in base_len:
                by_bucket[bucket_of(base_len[pid])].append(pid)
        for _, _, label in LENGTH_BUCKETS:
            pids = by_bucket.get(label)
            if not pids:
                continue
            point, lo, hi = bootstrap_ratio_ci([base_lat[p] for p in pids], [cfg_lat[p] for p in pids], n_boot, seed)
            rows.append({"pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
                         "bucket": label, "n_prompts": len(pids), "speedup": point, "ci_lo": lo, "ci_hi": hi})
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], _wl_index(r["workload"]), r["config"],
                             [b[2] for b in LENGTH_BUCKETS].index(r["bucket"])))
    return rows


def drift_table(records: Iterable[dict], threshold: float = 0.05) -> list[dict]:
    """Spread of per-repeat median generation speed; flagged when above threshold."""
    groups: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in usable(records):
        if r.get("gen_tokens_per_s"):
            groups[(_gkey(r), r["config"])][int(r.get("repeat", 0))].append(float(r["gen_tokens_per_s"]))
    rows = []
    for (g, cfg), reps in groups.items():
        if len(reps) < 2:
            continue
        meds = {rep: float(np.median(v)) for rep, v in sorted(reps.items())}
        vals = list(meds.values())
        spread = (max(vals) - min(vals)) / float(np.median(vals))
        rows.append({"pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
                     "repeat_median_gen_tps": json.dumps(meds), "rel_spread": spread,
                     "flagged": spread > threshold})
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], _wl_index(r["workload"]), r["config"]))
    return rows


# -------------------------------------------------------------------- output
def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def write_summary(path: Path, *, raw_dir: Path, n_records: int, tables: dict[str, Path], speedups: list[dict],
                  acceptance: list[dict], break_even: dict, best_k: dict, drift: list[dict],
                  verify_summary: dict, ref_k: int, time_split: list[dict] | None = None,
                  episodes: list[dict] | None = None, token_classes: list[dict] | None = None,
                  machines: list[str] | None = None) -> None:
    src = {k: display_path(v) for k, v in tables.items()}
    L = [
        "# Results summary", "",
        f"Generated {now_iso()} from {n_records} request records in `{display_path(raw_dir)}`.",
        "Every number below was computed from the measured logs. The file it came from is in brackets.",
        f"Machine: {', '.join(machines or ['unknown'])}", "",
        "## Greedy output match vs BASE", "",
    ]
    t = verify_summary.get("totals", {})
    L.append(f"- Totals: {t.get('match', 0)} match, {t.get('mismatch', 0)} mismatch, "
             f"{t.get('prompt_mismatch', 0)} prompt mismatch, {t.get('no_baseline', 0)} without baseline "
             f"[`{src['verify']}`]")
    for g in verify_summary.get("groups", []):
        if g["n_mismatch"] or g["n_prompt_mismatch"]:
            L.append(f"- MISMATCH {g['pair']}/{g['backend']}/{g['workload']}/{g['config']}: "
                     f"{g['n_mismatch']} of {g['n_compared']} [`{src['verify']}`]")

    L += ["", f"## Acceptance by workload at k={ref_k} (RQ1, temperature 0)", ""]
    for r in acceptance:
        if r["config"] == f"DRAFT-{ref_k}" and r["temperature"] == 0.0:
            L.append(f"- pair {r['pair']} {r['workload']}: {fmt(r['acceptance_mean'])} "
                     f"(95% CI {fmt(r['ci_lo'])}-{fmt(r['ci_hi'])}, pooled {fmt(r['acceptance_pooled'])}, "
                     f"n={r['n_prompts']} prompts) [`{src['acceptance']}`]")

    L += ["", "## End-to-end speedup vs baseline (RQ2/RQ3)", ""]
    for r in speedups:
        L.append(f"- pair {r['pair']} {r['backend']} T={r['temperature']} {r['workload']} {r['config']}: "
                 f"{fmt(r['speedup'])}x (95% CI {fmt(r['ci_lo'])}-{fmt(r['ci_hi'])}, n={r['n_prompts']}, "
                 f"acceptance {fmt(r['acceptance_pooled'])}) [`{src['speedup']}`]")

    L += ["", "## Break-even acceptance (rule of thumb)", ""]
    for pair, rep in break_even.items():
        o = rep["overall"]
        status = "within [0,1]" if o["in_range"] else "outside [0,1] or undefined"
        L.append(f"- pair {pair}, all speculative configs: break-even acceptance {fmt(o['break_even'])} "
                 f"(95% CI {fmt(o['ci_lo'])}-{fmt(o['ci_hi'])}, {o['method']} fit, slope {fmt(o['slope'])}, "
                 f"R² {fmt(o['r2'])}, n={o['n']}; {status}) [`{src['break_even']}`]")
        for k, f in rep["by_k"].items():
            L.append(f"  - k={k}: {fmt(f['break_even'])} (95% CI {fmt(f['ci_lo'])}-{fmt(f['ci_hi'])}, n={f['n']}) "
                     f"[`{src['break_even']}`]")

    L += ["", "## Best draft lengths (by geometric-mean speedup across workloads)", ""]
    for pair, ks in best_k.items():
        L.append(f"- pair {pair}: {', '.join(f'k={k}' for k in ks) or 'n/a'} [`{src['speedup']}`]")

    if time_split:
        L += ["", "## Where the time goes: prefill vs decode", ""]
        for r in time_split:
            L.append(f"- pair {r['pair']} {r['backend']} T={r['temperature']} {r['workload']} {r['config']}: "
                     f"prefill share {fmt(r['prefill_share'])}, decode speedup {fmt(r['decode_speedup'])}x, "
                     f"end-to-end {fmt(r['e2e_speedup'])}x (Amdahl prediction {fmt(r['amdahl_predicted_e2e'])}x), "
                     f"n={r['n_prompts']} [`{src['time_split']}`]")
    if episodes:
        L += ["", "## Whole agent episodes (W5)", ""]
        for r in episodes:
            L.append(f"- pair {r['pair']} {r['backend']} T={r['temperature']} {r['config']}: episode speedup "
                     f"{fmt(r['episode_speedup'])}x (95% CI {fmt(r['ci_lo'])}-{fmt(r['ci_hi'])}, "
                     f"{r['n_episodes']} episodes, {fmt(r['steps_per_episode_mean'], 1)} steps each, "
                     f"mean saved {fmt(r['saved_s_per_episode_mean'], 2)} s) [`{src['episodes']}`]")
    if token_classes:
        L += ["", "## Draft share by token class (MLX)", ""]
        for r in token_classes:
            L.append(f"- pair {r['pair']} T={r['temperature']} {r['workload']} {r['config']} {r['token_class']}: "
                     f"{fmt(r['draft_share_pooled'])} of {r['n_tokens']} tokens from the draft "
                     f"[`{src['token_classes']}`]")

    flagged = [d for d in drift if d["flagged"]]
    L += ["", "## Drift across repeats", ""]
    if flagged:
        for d in flagged:
            L.append(f"- {d['pair']}/{d['backend']}/{d['workload']}/{d['config']} T={d['temperature']}: "
                     f"relative spread {fmt(d['rel_spread'])} of per-repeat median tok/s "
                     f"{d['repeat_median_gen_tps']} [`{src['drift']}`]")
    else:
        L.append(f"- No group exceeded the drift threshold [`{src['drift']}`]")
    L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def machine_slug(m: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]+", "-", m).strip("-").lower() or "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-k", type=int, default=4, help="k used for the acceptance-by-workload headline")
    ap.add_argument("--fit-method", choices=["linear", "loglinear"], default="linear")
    ap.add_argument("--drift-threshold", type=float, default=0.05)
    ap.add_argument("--machine", help="only records from this machine label")
    args = ap.parse_args(argv)

    raw_dir, results_dir = Path(args.raw_dir), Path(args.results_dir)
    records = load_raw(raw_dir)
    if args.machine:
        records = [r for r in records if r.get("machine") == args.machine]
    if not records:
        print(f"no records in {raw_dir}")
        return 1
    machines = sorted({r.get("machine") or "unknown" for r in records})
    if len(machines) > 1 and not args.machine:
        # results from several machines are never pooled: one results tree per machine
        rc = 0
        for m in machines:
            print(f"== machine {m}")
            sub = results_dir / "by_machine" / machine_slug(m)
            if m == "unknown":
                continue
            rc |= main(["--raw-dir", str(raw_dir), "--results-dir", str(sub), "--machine", m,
                        "--n-boot", str(args.n_boot), "--seed", str(args.seed), "--ref-k", str(args.ref_k),
                        "--fit-method", args.fit_method, "--drift-threshold", str(args.drift_threshold)])
        write_csv([{"machine": m, "results_dir": display_path(results_dir / "by_machine" / machine_slug(m))}
                   for m in machines], results_dir / "tables" / "machines.csv")
        return rc
    tables_dir = results_dir / "tables"
    sp = speedup_table(records, args.n_boot, args.seed)
    acc = acceptance_table(records, args.n_boot, args.seed)
    pts = request_points(records)
    be = break_even_report(pts, args.fit_method, min(args.n_boot, 1000), args.seed)
    buckets = bucket_table(records, args.n_boot, args.seed)
    drift = drift_table(records, args.drift_threshold)
    best = {p: best_k_values(sp, pair=p, n=2) for p in sorted({r["pair"] for r in sp if r["backend"] == "llamacpp"})}

    from analysis.agent_metrics import episode_table, time_split_table, token_class_table
    from src.verify_match import verify

    split = time_split_table(records, min(args.n_boot, 1000), args.seed)
    episodes = episode_table(records, min(args.n_boot, 1000), args.seed)
    tok_classes = token_class_table(records, min(args.n_boot, 1000), args.seed)

    _, vsummary = verify(records)

    tables = {
        "speedup": tables_dir / "speedup.csv",
        "acceptance": tables_dir / "acceptance.csv",
        "points": tables_dir / "request_points.csv",
        "buckets": tables_dir / "speedup_by_length.csv",
        "drift": tables_dir / "drift.csv",
        "break_even": tables_dir / "break_even.json",
        "verify": tables_dir / "verify_summary.json",
        "time_split": tables_dir / "time_split.csv",
        "episodes": tables_dir / "episodes.csv",
        "token_classes": tables_dir / "token_classes.csv",
    }
    write_csv(split, tables["time_split"])
    write_csv(episodes, tables["episodes"])
    write_csv(tok_classes, tables["token_classes"])
    write_csv(sp, tables["speedup"])
    write_csv(acc, tables["acceptance"])
    write_csv(pts, tables["points"])
    write_csv(buckets, tables["buckets"])
    write_csv(drift, tables["drift"])
    tables["break_even"].write_text(json.dumps(be, indent=2), encoding="utf-8")
    tables["verify"].write_text(json.dumps(vsummary, indent=2), encoding="utf-8")
    write_summary(results_dir / "SUMMARY.md", raw_dir=raw_dir, n_records=len(records), tables=tables,
                  speedups=sp, acceptance=acc, break_even=be, best_k=best, drift=drift,
                  verify_summary=vsummary, ref_k=args.ref_k, time_split=split, episodes=episodes,
                  token_classes=tok_classes, machines=sorted({r.get("machine") or "unknown" for r in records}))

    print(f"{len(records)} records -> {len(sp)} speedup rows, {len(acc)} acceptance rows, {len(pts)} points")
    for pair, rep in be.items():
        o = rep["overall"]
        print(f"pair {pair}: break-even acceptance {fmt(o['break_even'])} "
              f"(95% CI {fmt(o['ci_lo'])}-{fmt(o['ci_hi'])}, n={o['n']})")
    print(f"wrote {display_path(results_dir / 'SUMMARY.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
