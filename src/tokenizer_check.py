"""Check that a draft and a target GGUF share a tokenizer (Phase 0 pitfall).

llama.cpp itself compares vocabularies when loading a draft model; this script
does the same comparison up front so a mismatch is caught before any timing.
Usage: python -m src.tokenizer_check target.gguf draft.gguf
"""
from __future__ import annotations

import argparse
import json
import sys

# llama.cpp's own tolerance: sizes may differ by up to 128 (padding tokens), and
# the first few IDs (control tokens) are not compared.
MAX_SIZE_DIFF = 128
CHECK_START_ID = 5


def read_gguf_vocab(path: str) -> list[str]:
    from gguf import GGUFReader

    reader = GGUFReader(path)
    field = reader.fields.get("tokenizer.ggml.tokens")
    if field is None:
        raise ValueError(f"{path}: no tokenizer.ggml.tokens field")
    return [bytes(field.parts[i]).decode("utf-8", errors="replace") for i in field.data]


def compare_vocabs(target: list[str], draft: list[str], max_report: int = 5) -> dict:
    n = min(len(target), len(draft))
    mismatches = [
        {"id": i, "target": target[i], "draft": draft[i]}
        for i in range(CHECK_START_ID, n)
        if target[i] != draft[i]
    ]
    size_diff = abs(len(target) - len(draft))
    return {
        "target_size": len(target),
        "draft_size": len(draft),
        "size_diff": size_diff,
        "n_mismatched_ids": len(mismatches),
        "first_mismatches": mismatches[:max_report],
        "compatible": size_diff <= MAX_SIZE_DIFF and not mismatches,
    }


def check_pair(target_path: str, draft_path: str) -> dict:
    res = compare_vocabs(read_gguf_vocab(target_path), read_gguf_vocab(draft_path))
    res.update({"target_path": target_path, "draft_path": draft_path})
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target")
    ap.add_argument("draft")
    args = ap.parse_args(argv)
    res = check_pair(args.target, args.draft)
    print(json.dumps(res, indent=2))
    return 0 if res["compatible"] else 1


if __name__ == "__main__":
    sys.exit(main())
