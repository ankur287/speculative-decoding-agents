"""Numbers the article uses that are not already in results/tables. Writes article/extra_numbers.json.

    python -m article.extra_numbers
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis.stats import load_raw, usable

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    recs = usable(load_raw(ROOT / "results" / "raw"))
    out: dict = {"n_records_usable": len(recs)}

    # W5 context sizes (pair A, BASE, T=0)
    w5 = {r["prompt_id"]: r["prompt_tokens"] for r in recs
          if r["pair"] == "A" and r["workload"] == "W5" and r["config"] == "BASE" and r["temperature"] == 0
          and r["backend"] == "llamacpp"}
    v = np.array(list(w5.values()))
    out["w5_prompt_tokens"] = {"n_steps": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
                               "min": int(v.min()), "max": int(v.max())}

    # Mean prompt / output tokens per workload (pair A BASE T=0)
    per_wl = defaultdict(lambda: {"prompt": [], "out": []})
    for r in recs:
        if r["pair"] == "A" and r["config"] == "BASE" and r["temperature"] == 0 and r["backend"] == "llamacpp":
            per_wl[r["workload"]]["prompt"].append(r["prompt_tokens"])
            per_wl[r["workload"]]["out"].append(r["n_output_tokens"])
    out["pair_A_base_tokens"] = {w: {"prompt_mean": float(np.mean(d["prompt"])), "output_mean": float(np.mean(d["out"]))}
                                 for w, d in sorted(per_wl.items())}

    # Sampling at T=0.7 vs greedy: how many prompts give the same output as greedy BASE (repeat 0)?
    greedy = {(r["workload"], r["prompt_id"]): r["output_sha256"] for r in recs
              if r["pair"] == "A" and r["config"] == "BASE" and r["temperature"] == 0 and r["repeat"] == 0
              and r["backend"] == "llamacpp"}
    same: dict = defaultdict(lambda: [0, 0])
    for r in recs:
        if r["pair"] == "A" and r["config"] == "BASE" and r["temperature"] == 0.7 and r["repeat"] == 0 \
                and r["backend"] == "llamacpp":
            g = greedy.get((r["workload"], r["prompt_id"]))
            if g is not None:
                same[r["workload"]][0] += int(g == r["output_sha256"])
                same[r["workload"]][1] += 1
    out["t07_base_r0_identical_to_greedy"] = {w: {"identical": a, "n": n} for w, (a, n) in sorted(same.items())}

    # Mismatch probe: distinct divergence points among the non-near-ties
    probe = [json.loads(x) for x in (ROOT / "results" / "tables" / "mismatch_probe.jsonl").read_text().splitlines()
             if x.strip()]
    nt = [p for p in probe if not p["near_tie"]]
    out["mismatch_probe"] = {
        "n_probed": len(probe), "n_near_tie": sum(p["near_tie"] for p in probe), "n_not_near_tie": len(nt),
        "workloads_probed": dict(Counter(p["workload"] for p in probe)),
        "not_near_tie_distinct": sorted({(p["prompt_id"], p["position"], round(p["logprob_gap"], 3),
                                          p["top3"][0]["token"]) for p in nt}),
        "near_tie_gap_median": float(np.median([p["logprob_gap"] for p in probe if p["near_tie"]])),
    }
    # Amdahl check: largest |measured - predicted| over speculative configs, per pair/backend at T=0
    import csv
    rows = list(csv.DictReader(open(ROOT / "results" / "tables" / "time_split.csv")))
    amd: dict = defaultdict(list)
    for r in rows:
        if r["config"] not in ("BASE", "MLX-BASE") and float(r["temperature"]) == 0 and r["amdahl_predicted_e2e"]:
            amd[f"{r['pair']}/{r['backend']}"].append(abs(float(r["e2e_speedup"]) - float(r["amdahl_predicted_e2e"])))
    out["amdahl_abs_error_t0"] = {k: {"n_configs": len(v), "max": max(v), "mean": float(np.mean(v))}
                                  for k, v in sorted(amd.items())}
    path = ROOT / "article" / "extra_numbers.json"
    path.write_text(json.dumps(out, indent=2, default=list), encoding="utf-8")
    print(json.dumps(out, indent=2, default=list))


if __name__ == "__main__":
    main()
