"""Compare every greedy (temperature 0) output against the BASE output for the same prompt.

Speculative decoding with greedy sampling must reproduce the target model's
output token for token. Any mismatch is a bug to investigate, not a data point.
The reference for each (pair, backend, workload, prompt) is the BASE record with
the lowest repeat index (MLX-BASE for MLX configs). BASE's own other repeats are
compared too, which checks run-to-run determinism.

    python -m src.verify_match [--strict]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from src.common import ROOT, read_jsonl, write_jsonl
from src.configs import baseline_name


def record_key(r: dict) -> tuple:
    return (r["pair"], r["backend"], r["workload"], float(r["temperature"]), r["prompt_id"])


def first_divergence(a: Sequence[Any], b: Sequence[Any]) -> int | None:
    """Index of the first differing element, or None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def compare_outputs(ref: dict, rec: dict) -> dict:
    a, b = ref.get("output_tokens"), rec.get("output_tokens")
    if isinstance(a, list) and isinstance(b, list):
        method = "tokens"
    else:
        a, b = ref.get("output_text") or "", rec.get("output_text") or ""
        method = "text"
    fd = first_divergence(a, b)
    pa, pb = ref.get("prompt_sha256"), rec.get("prompt_sha256")
    return {
        "match": fd is None,
        "method": method,
        "first_diff": fd,
        "ref_len": len(a),
        "out_len": len(b),
        "prompt_match": (pa == pb) if (pa is not None and pb is not None) else None,
    }


def verify(records: list[dict]) -> tuple[list[dict], dict]:
    greedy = [r for r in records if not r.get("error") and float(r.get("temperature", 0.0)) == 0.0]
    refs: dict[tuple, dict] = {}
    for r in sorted(greedy, key=lambda r: (int(r.get("repeat", 0)), str(r.get("batch_id", "")))):
        if r["config"] == baseline_name(r["backend"]):
            refs.setdefault(record_key(r), r)

    rows: list[dict] = []
    for r in greedy:
        ref = refs.get(record_key(r))
        row = {
            "pair": r["pair"], "backend": r["backend"], "workload": r["workload"],
            "config": r["config"], "repeat": r.get("repeat"), "prompt_id": r["prompt_id"],
            "batch_id": r.get("batch_id"),
        }
        if ref is None:
            row["status"] = "no_baseline"
        elif ref is r:
            row["status"] = "reference"
        else:
            cmp = compare_outputs(ref, r)
            row.update(cmp)
            if cmp["prompt_match"] is False:
                row["status"] = "prompt_mismatch"
            else:
                row["status"] = "match" if cmp["match"] else "mismatch"
        rows.append(row)

    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        g = groups[(row["pair"], row["backend"], row["workload"], row["config"])]
        g[row["status"]] += 1
    group_rows = []
    for (pair, backend, workload, config), counts in sorted(groups.items()):
        compared = counts["match"] + counts["mismatch"] + counts["prompt_mismatch"]
        group_rows.append({
            "pair": pair, "backend": backend, "workload": workload, "config": config,
            "n_compared": compared, "n_match": counts["match"], "n_mismatch": counts["mismatch"],
            "n_prompt_mismatch": counts["prompt_mismatch"], "n_no_baseline": counts["no_baseline"],
            "n_reference": counts["reference"],
            "all_match": compared > 0 and counts["match"] == compared,
        })
    totals = {
        s: sum(1 for row in rows if row["status"] == s)
        for s in ("match", "mismatch", "prompt_mismatch", "no_baseline", "reference")
    }
    return rows, {"groups": group_rows, "totals": totals}


def load_all(raw_dir: Path) -> list[dict]:
    recs: list[dict] = []
    for p in sorted(Path(raw_dir).glob("*.jsonl")):
        if not p.name.startswith("_"):
            recs.extend(read_jsonl(p))
    return recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "verify"))
    ap.add_argument("--strict", action="store_true", help="exit 1 on any mismatch")
    args = ap.parse_args(argv)

    records = load_all(Path(args.raw_dir))
    if not records:
        print(f"no records in {args.raw_dir}")
        return 1
    rows, summary = verify(records)
    out = Path(args.out_dir)
    write_jsonl(out / "matches.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{'pair':5} {'backend':9} {'wl':3} {'config':22} {'match':>7} {'mismatch':>9} {'prompt≠':>8}")
    for g in summary["groups"]:
        print(f"{g['pair']:5} {g['backend']:9} {g['workload']:3} {g['config']:22} "
              f"{g['n_match']:>3}/{g['n_compared']:<3} {g['n_mismatch']:>9} {g['n_prompt_mismatch']:>8}")
    t = summary["totals"]
    print(f"totals: {t}")
    bad = t["mismatch"] + t["prompt_mismatch"]
    if bad:
        print(f"{bad} greedy outputs differ from BASE: investigate (see {out / 'matches.jsonl'})")
    return 1 if (args.strict and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
