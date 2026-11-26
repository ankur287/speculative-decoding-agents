"""Article figures (PNG + SVG). One fixed color per workload across all charts.

  fig1_acceptance_by_workload   acceptance rate for W1-W5 at a fixed k (RQ1)
  fig2_verdict                  end-to-end speedup by workload, reference line at 1.0 (RQ2)
  fig3_break_even               speedup vs acceptance per request, fitted crossing marked
  fig4_k_sweep                  speedup vs k, one line per workload (RQ3)
  fig5_context_payoff           W5 n-gram speedup vs context length (RQ4, stretch)
  fig6_time_split               prefill vs decode time per workload; decode vs end-to-end speedup
  fig7_episodes                 W5 whole-episode time, BASE vs speculative configs
  fig8_token_classes            share of tokens the draft supplied: JSON structure vs values (MLX)

    python -m analysis.plots [--k 4] [--pair A]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.stats import (  # noqa: E402
    WORKLOAD_ORDER,
    acceptance_table,
    best_k_values,
    break_even_report,
    load_raw,
    request_points,
    speedup_table,
)
from src.common import ROOT, display_path  # noqa: E402

WORKLOAD_COLORS = {"W1": "#4C72B0", "W2": "#55A868", "W3": "#C44E52", "W4": "#8172B2", "W5": "#DD8452"}
WORKLOAD_LABELS = {"W1": "W1 chat", "W2": "W2 code", "W3": "W3 tool call",
                   "W4": "W4 JSON extraction", "W5": "W5 long agent context"}
MARKERS = ["o", "s", "^", "D", "v", "P"]


def color(w: str) -> str:
    return WORKLOAD_COLORS.get(w, "#7f7f7f")


def label(w: str) -> str:
    return WORKLOAD_LABELS.get(w, w)


def _order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: WORKLOAD_ORDER.index(r["workload"]) if r["workload"] in WORKLOAD_ORDER else 99)


def _yerr(rows: list[dict], key: str, scale: float = 1.0):
    if any(r.get("ci_lo") is None or r.get("ci_hi") is None for r in rows):
        return None
    lo = [max(0.0, (r[key] - r["ci_lo"]) * scale) for r in rows]
    hi = [max(0.0, (r["ci_hi"] - r[key]) * scale) for r in rows]
    return [lo, hi]


def save(fig: Any, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def plot_acceptance_by_workload(acc_rows: list[dict], k: int | None, out_dir: Path, pair: str = "A",
                                temperature: float = 0.0) -> list[Path]:
    rows = _order([r for r in acc_rows if r["pair"] == pair and r["backend"] == "llamacpp"
                   and r["config_kind"] == "draft" and r["k"] == k and float(r["temperature"]) == temperature
                   and r.get("acceptance_mean") is not None])
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(rows))
    vals = [r["acceptance_mean"] * 100 for r in rows]
    ax.bar(xs, vals, color=[color(r["workload"]) for r in rows], yerr=_yerr(rows, "acceptance_mean", 100),
           capsize=4)
    ax.set_xticks(xs, [label(r["workload"]) for r in rows], rotation=15)
    ax.set_ylabel("Draft acceptance rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Draft acceptance by workload (pair {pair}, k={k}, greedy)")
    ax.grid(axis="y", alpha=0.3)
    return save(fig, out_dir, "fig1_acceptance_by_workload")


def plot_verdict(sp_rows: list[dict], config: str, out_dir: Path, pair: str = "A",
                 temperature: float = 0.0) -> list[Path]:
    rows = _order([r for r in sp_rows if r["pair"] == pair and r["config"] == config
                   and float(r["temperature"]) == temperature and r.get("speedup") is not None])
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(rows))
    ax.bar(xs, [r["speedup"] for r in rows], color=[color(r["workload"]) for r in rows],
           yerr=_yerr(rows, "speedup"), capsize=4)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="no speedup (BASE)")
    ax.set_xticks(xs, [label(r["workload"]) for r in rows], rotation=15)
    ax.set_ylabel("End-to-end speedup vs BASE (×)")
    ax.set_title(f"Does acceptance become speed? {config} vs BASE (pair {pair})")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.3)
    return save(fig, out_dir, "fig2_verdict")


def plot_break_even(points: list[dict], fit: dict | None, out_dir: Path, pair: str = "A",
                    temperature: float = 0.0) -> list[Path]:
    pts = [p for p in points if p["pair"] == pair and p["backend"] == "llamacpp"
           and p["temperature"] == temperature and p.get("acceptance") is not None
           and p["config_kind"] in ("draft", "ngram", "draft+ngram")]
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for w in WORKLOAD_ORDER:
        sub = [p for p in pts if p["workload"] == w]
        if sub:
            ax.scatter([p["acceptance"] * 100 for p in sub], [p["speedup"] for p in sub], s=10, alpha=0.45,
                       color=color(w), label=label(w))
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    if fit and fit.get("slope") is not None:
        xs = np.linspace(0, 1, 101)
        ys = fit["intercept"] + fit["slope"] * xs
        if fit["method"] == "loglinear":
            ys = np.exp(ys)
        ax.plot(xs * 100, ys, color="black", linewidth=1.5, label=f"{fit['method']} fit")
        if fit.get("in_range"):
            be = fit["break_even"] * 100
            ax.axvline(be, color="gray", linestyle=":", linewidth=1.2)
            if fit.get("ci_lo") is not None:
                ax.axvspan(max(0, fit["ci_lo"] * 100), min(100, fit["ci_hi"] * 100), color="gray", alpha=0.12)
            ax.annotate(f"break-even ≈ {be:.0f}%", xy=(be, 1.0), xytext=(6, 12), textcoords="offset points")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Draft acceptance rate per request (%)")
    ax.set_ylabel("Speedup vs BASE per request (×)")
    ax.set_title(f"Break-even acceptance (pair {pair})")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    return save(fig, out_dir, "fig3_break_even")


def plot_k_sweep(sp_rows: list[dict], out_dir: Path, pair: str = "A", temperature: float = 0.0) -> list[Path]:
    rows = [r for r in sp_rows if r["pair"] == pair and r["backend"] == "llamacpp" and r["config_kind"] == "draft"
            and float(r["temperature"]) == temperature and r.get("k")]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ks_all = sorted({int(r["k"]) for r in rows})
    for w in WORKLOAD_ORDER:
        sub = sorted([r for r in rows if r["workload"] == w], key=lambda r: r["k"])
        if not sub:
            continue
        ks = [r["k"] for r in sub]
        ax.plot(ks, [r["speedup"] for r in sub], marker="o", color=color(w), label=label(w))
        if all(r.get("ci_lo") is not None for r in sub):
            ax.fill_between(ks, [r["ci_lo"] for r in sub], [r["ci_hi"] for r in sub], color=color(w), alpha=0.12)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks_all, [str(k) for k in ks_all])
    ax.set_xlabel("Max draft tokens per step, k (tokens)")
    ax.set_ylabel("End-to-end speedup vs BASE (×)")
    ax.set_title(f"Draft length sweep (pair {pair})")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    return save(fig, out_dir, "fig4_k_sweep")


def plot_context_payoff(points: list[dict], out_dir: Path, pair: str = "A", temperature: float = 0.0,
                        n_bins: int = 6) -> list[Path]:
    pts = [p for p in points if p["pair"] == pair and p["workload"] == "W5" and p["temperature"] == temperature
           and p["config_kind"] in ("ngram", "draft+ngram") and p.get("context_tokens")]
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, cfg in enumerate(sorted({p["config"] for p in pts})):
        sub = sorted([p for p in pts if p["config"] == cfg], key=lambda p: p["context_tokens"])
        x = np.array([p["context_tokens"] for p in sub], dtype=float)
        y = np.array([p["speedup"] for p in sub], dtype=float)
        ax.scatter(x, y, s=10, alpha=0.35, color=color("W5"), marker=MARKERS[i % len(MARKERS)])
        if len(x) >= n_bins:
            edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
            centers, meds = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (x >= lo) & (x <= hi)
                if m.any():
                    centers.append(float(np.median(x[m])))
                    meds.append(float(np.median(y[m])))
            ax.plot(centers, meds, color=color("W5"), marker=MARKERS[i % len(MARKERS)],
                    linestyle=["-", "--", ":", "-."][i % 4], label=f"{cfg} (binned median)")
        else:
            ax.plot([], [], color=color("W5"), marker=MARKERS[i % len(MARKERS)], linestyle="", label=cfg)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Speedup vs BASE per request (×)")
    ax.set_title(f"W5: n-gram speculation vs context length (pair {pair})")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    return save(fig, out_dir, "fig5_context_payoff")


def plot_time_split(split_rows: list[dict], config: str, out_dir: Path, pair: str = "A",
                    temperature: float = 0.0) -> list[Path]:
    rows = _order([r for r in split_rows if r["pair"] == pair and r["backend"] == "llamacpp"
                   and r["config"] == config and float(r["temperature"]) == temperature])
    if not rows:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(rows))
    share = np.array([r["base_prefill_share"] or 0 for r in rows])
    a1.bar(x, share, color=[color(r["workload"]) for r in rows], alpha=0.9, label="prefill (reading the prompt)")
    a1.bar(x, 1 - share, bottom=share, color=[color(r["workload"]) for r in rows], alpha=0.35,
           label="decode (writing the answer)")
    a1.set_xticks(x, [label(r["workload"]) for r in rows], rotation=20, ha="right", fontsize=8)
    a1.set_ylabel("Share of BASE request time")
    a1.set_ylim(0, 1)
    a1.set_title("Where BASE spends its time")
    a1.legend(fontsize=8, frameon=False, loc="upper left")
    w = 0.38
    dec = [r["decode_speedup"] or 0 for r in rows]
    e2e = [r["e2e_speedup"] or 0 for r in rows]
    a2.bar(x - w / 2, dec, w, color=[color(r["workload"]) for r in rows], alpha=0.35, label="decode only")
    a2.bar(x + w / 2, e2e, w, color=[color(r["workload"]) for r in rows], alpha=0.95, label="end to end")
    pred = [r.get("amdahl_predicted_e2e") for r in rows]
    a2.scatter(x + w / 2, [p if p is not None else np.nan for p in pred], color="black", marker="_", s=200,
               zorder=3, label="Amdahl prediction")
    a2.axhline(1.0, color="black", linestyle="--", linewidth=1)
    a2.set_xticks(x, [label(r["workload"]) for r in rows], rotation=20, ha="right", fontsize=8)
    a2.set_ylabel(f"{config} speedup vs BASE (×)")
    a2.set_title("Decode speedup is diluted end to end")
    a2.legend(fontsize=8, frameon=False)
    a2.grid(axis="y", alpha=0.3)
    return save(fig, out_dir, "fig6_time_split")


def plot_episodes(ep_rows: list[dict], out_dir: Path, pair: str = "A", temperature: float = 0.0) -> list[Path]:
    rows = [r for r in ep_rows if r["pair"] == pair and float(r["temperature"]) == temperature]
    if not rows:
        return []
    rows.sort(key=lambda r: (r["backend"], r["config"]))
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(rows))
    sp = [r["episode_speedup"] for r in rows]
    ax.barh(y, sp, color=color("W5"), xerr=_yerr(rows, "episode_speedup"), capsize=3)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y, [f"{r['config']} ({r['backend']})" for r in rows], fontsize=8)
    ax.set_xlabel("Whole-episode speedup vs BASE (×), 95% CI over episodes")
    n = rows[0]["n_episodes"]
    ax.set_title(f"Total time for complete BFCL multi-turn tasks (pair {pair}, {n} episodes)")
    ax.grid(axis="x", alpha=0.3)
    return save(fig, out_dir, "fig7_episodes")


def plot_token_classes(tc_rows: list[dict], out_dir: Path, pair: str = "A", temperature: float = 0.0) -> list[Path]:
    rows = [r for r in tc_rows if r["pair"] == pair and float(r["temperature"]) == temperature
            and r["token_class"] != "outside" and r.get("draft_share_pooled") is not None]
    if not rows:
        return []
    configs = sorted({r["config"] for r in rows})
    cfg = configs[0]
    rows = [r for r in rows if r["config"] == cfg]
    rows = _order(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(rows))
    ax.bar(x, [r["draft_share_pooled"] for r in rows], color=[color(r["workload"]) for r in rows])
    for i, r in enumerate(rows):
        ax.text(i, r["draft_share_pooled"] + 0.01, f"{r['draft_share_pooled']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{r['workload']}\n{r['token_class']}" for r in rows], fontsize=8)
    ax.set_ylabel("Share of output tokens supplied by the draft")
    ax.set_ylim(0, 1)
    ax.set_title(f"What the draft gets right ({cfg}, pair {pair})")
    ax.grid(axis="y", alpha=0.3)
    return save(fig, out_dir, "fig8_token_classes")


def make_all(raw_dir: Path, out_dir: Path, k: int | None = None, pair: str = "A",
             fit_method: str = "linear", n_boot: int = 2000, machine: str | None = None) -> list[Path]:
    records = load_raw(raw_dir)
    if machine:
        records = [r for r in records if r.get("machine") == machine]
    sp = speedup_table(records, n_boot)
    acc = acceptance_table(records, n_boot)
    pts = request_points(records)
    if k is None:
        best = best_k_values(sp, pair=pair, n=1)
        k = best[0] if best else None
    fit = break_even_report(pts, fit_method, min(n_boot, 1000)).get(pair, {}).get("overall")
    paths: list[Path] = []
    paths += plot_acceptance_by_workload(acc, k, out_dir, pair)
    if k is not None:
        paths += plot_verdict(sp, f"DRAFT-{k}", out_dir, pair)
    paths += plot_break_even(pts, fit, out_dir, pair)
    paths += plot_k_sweep(sp, out_dir, pair)
    paths += plot_context_payoff(pts, out_dir, pair)
    from analysis.agent_metrics import episode_table, time_split_table, token_class_table

    if k is not None:
        paths += plot_time_split(time_split_table(records, min(n_boot, 500)), f"DRAFT-{k}", out_dir, pair)
    paths += plot_episodes(episode_table(records, min(n_boot, 500)), out_dir, pair)
    paths += plot_token_classes(token_class_table(records, min(n_boot, 200)), out_dir, pair)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "figures"))
    ap.add_argument("--k", type=int, help="k for figs 1-2 (default: best measured k)")
    ap.add_argument("--pair", default="A")
    ap.add_argument("--fit-method", choices=["linear", "loglinear"], default="linear")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--machine", help="only records from this machine label")
    args = ap.parse_args(argv)
    paths = make_all(Path(args.raw_dir), Path(args.out_dir), args.k, args.pair, args.fit_method, args.n_boot,
                     machine=args.machine)
    for p in paths:
        print("wrote", display_path(p))
    if not paths:
        print("no figures written (no matching data)")
    return 0 if paths else 1


if __name__ == "__main__":
    sys.exit(main())
