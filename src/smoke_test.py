"""Phase 0 smoke test: pair A on llama.cpp, 5 W1 + 5 W3 prompts, BASE and DRAFT-4.

Done when all three hold:
  1. draft_n and draft_n_accepted are captured for DRAFT-4 (and some drafting happened);
  2. greedy DRAFT-4 outputs match BASE exactly;
  3. latency is recorded for every request.

    python -m src.smoke_test --run            # run the phase0 sweep, then check
    python -m src.smoke_test                  # check existing phase0 results
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from src.common import ROOT, read_jsonl
from src.verify_match import verify


def check_phase0(records: list[dict], draft_config: str = "DRAFT-4") -> dict:
    ok = [r for r in records if not r.get("error")]
    errors = [r for r in records if r.get("error")]
    draft = [r for r in ok if r.get("config") == draft_config]
    draft_n_total = sum(r["draft_n"] for r in draft if r.get("draft_n") is not None)
    accepted_total = sum(r["draft_n_accepted"] for r in draft if r.get("draft_n_accepted") is not None)
    captured = (
        bool(draft)
        and all(r.get("draft_n") is not None and r.get("draft_n_accepted") is not None for r in draft)
        and draft_n_total > 0
    )

    rows, _ = verify(records)
    compared = [r for r in rows if r["status"] in ("match", "mismatch", "prompt_mismatch")]
    bad = [r for r in compared if r["status"] != "match"]
    matches = bool(compared) and not bad and any(r["config"] == draft_config for r in compared)

    latency_ok = bool(ok) and all(isinstance(r.get("latency_s"), (int, float)) and r["latency_s"] > 0 for r in ok)

    by_cfg = defaultdict(list)
    for r in ok:
        if r.get("latency_s") is not None:
            by_cfg[r["config"]].append(r["latency_s"])
    return {
        "draft_stats_captured": captured,
        "outputs_match": matches,
        "latency_recorded": latency_ok,
        "passed": captured and matches and latency_ok and not errors,
        "n_records": len(records),
        "n_errors": len(errors),
        "n_draft_records": len(draft),
        "draft_n_total": draft_n_total,
        "draft_n_accepted_total": accepted_total,
        "acceptance_pooled": accepted_total / draft_n_total if draft_n_total else None,
        "n_compared": len(compared),
        "n_not_matching": len(bad),
        "not_matching": [{k: r.get(k) for k in ("workload", "config", "prompt_id", "status", "first_diff")} for r in bad],
        "median_latency_s_by_config": {c: statistics.median(v) for c, v in sorted(by_cfg.items())},
    }


def load_phase0(raw_dir: Path) -> list[dict]:
    recs: list[dict] = []
    for p in sorted(Path(raw_dir).glob("*.jsonl")):
        if p.name.startswith("_"):
            continue
        meta = p.with_name(p.name[: -len(".jsonl")] + ".meta.json")
        if meta.exists() and json.loads(meta.read_text()).get("sweep") != "phase0":
            continue
        recs.extend(read_jsonl(p))
    return recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the phase0 sweep first")
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "phase0"),
                    help="kept apart from results/raw so 5-prompt batches never mix with full sweeps")
    ap.add_argument("--check-tokenizer", action="store_true",
                    help="also compare the pair A GGUF vocabularies (needs the gguf package)")
    args, rest = ap.parse_known_args(argv)

    if args.run:
        from src import run_sweep

        run_sweep.main(["--sweep", "phase0", "--out-dir", args.raw_dir, *rest])

    if args.check_tokenizer:
        from src.configs import load_pairs_file
        from src.models import resolve_model
        from src.tokenizer_check import check_pair

        pairs, _ = load_pairs_file(ROOT / "configs" / "pairs.yaml")
        t, _ = resolve_model(pairs["A"].target)
        d, _ = resolve_model(pairs["A"].draft)
        tok = check_pair(t, d)
        print("tokenizer check:", json.dumps(tok, indent=2))
        if not tok["compatible"]:
            print("FAIL: draft and target tokenizers differ")
            return 1

    res = check_phase0(load_phase0(Path(args.raw_dir)))
    print(json.dumps(res, indent=2))
    print("PHASE 0 PASSED" if res["passed"] else "PHASE 0 NOT PASSED")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
