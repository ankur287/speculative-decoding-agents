"""Explain greedy mismatches vs BASE: is the divergence a near-tie in the target?

For each mismatching (prompt, config), re-runs the BASE target on prompt + the
common output prefix as ONE batch and asks for the top-3 log-probabilities at the
first differing position. If BASE's and the config's tokens are the top two with
a tiny gap, the divergence is floating-point batch-shape nondeterminism in the
target (single-token decode vs multi-token verify), not a speculation bug.

    python -m src.probe_mismatch [--pair A] [--limit 50]
Writes results/tables/mismatch_probe.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

from src.common import ROOT, read_jsonl, write_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="A")
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "results" / "tables" / "mismatch_probe.jsonl"))
    args = ap.parse_args(argv)

    from analysis.stats import load_raw
    from src.backends import LlamaCppBackend
    from src.configs import load_pairs_file, parse_config_name
    from src.verify_match import verify

    records = [r for r in load_raw(args.raw_dir) if r["pair"] == args.pair and r["backend"] == "llamacpp"
               and float(r["temperature"]) == 0.0]
    rows, _ = verify(records)
    bad = [r for r in rows if r["status"] == "mismatch"][: args.limit]
    if not bad:
        print("no mismatches")
        return 0
    idx = {(r["workload"], r["config"], r["prompt_id"], r.get("repeat")): r for r in records}
    base_idx = {(r["workload"], r["prompt_id"]): r for r in records if r["config"] == "BASE"}
    prompts = {}
    for wl in {b["workload"] for b in bad}:
        for p in read_jsonl(Path(args.data_dir) / f"{wl.lower()}.jsonl"):
            prompts[p["id"]] = p
    pairs, st = load_pairs_file(ROOT / "configs" / "pairs.yaml")
    be = LlamaCppBackend(pairs[args.pair], parse_config_name("BASE"), st, ROOT / "results" / "logs" / "probe.log")
    be.start()
    out = []
    try:
        for b in bad:
            rec = idx.get((b["workload"], b["config"], b["prompt_id"], b.get("repeat")))
            base = base_idx.get((b["workload"], b["prompt_id"]))
            if not rec or not base or not rec.get("output_tokens") or not base.get("output_tokens"):
                continue
            bt, ct = base["output_tokens"], rec["output_tokens"]
            i = next((i for i, (x, y) in enumerate(zip(bt, ct)) if x != y), None)
            if i is None:
                continue
            pp = be.prepare(prompts[b["prompt_id"]])
            r = requests.post(be.client.base_url + "/completion", json={
                "prompt": pp.prompt + bt[:i], "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": 3,
                "cache_prompt": False}, timeout=600).json()
            top = r["completion_probabilities"][0].get("top_logprobs") or []
            lp = {t["id"]: t["logprob"] for t in top}
            gap = abs(lp[bt[i]] - lp[ct[i]]) if bt[i] in lp and ct[i] in lp else None
            out.append({"workload": b["workload"], "config": b["config"], "prompt_id": b["prompt_id"],
                        "position": i, "base_token": bt[i], "config_token": ct[i], "logprob_gap": gap,
                        "near_tie": gap is not None and gap < 0.2, "top3": top})
            print(out[-1]["prompt_id"], b["config"], "pos", i, "gap", gap)
    finally:
        be.stop()
    write_jsonl(args.out, out)
    n_tie = sum(o["near_tie"] for o in out)
    print(f"{n_tie}/{len(out)} mismatches are near-ties (logprob gap < 0.2) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
