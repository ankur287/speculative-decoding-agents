"""Agent-specific views of the measurements.

1. Time split (``time_split_table``): where a request's time goes. Server timings
   give prompt processing (prefill, ``prompt_ms``) and generation (decode,
   ``predicted_ms``). Speculation can only speed up decode, so the end-to-end
   speedup is diluted by the prefill share. We report the measured decode
   speedup, the measured end-to-end speedup, and the end-to-end speedup that
   Amdahl's law predicts from the decode speedup and BASE's time split:

       predicted = (P + D) / (P' + D / s_decode)

   where P, D are BASE's mean prefill and decode times and P' is the config's
   mean prefill time (a draft model adds its own prefill).

2. Episode time (``episode_table``): W5 keeps whole BFCL multi-turn episodes, so
   the time an agent spends on a task is the sum over its steps. Episode speedup
   = sum of BASE step latencies / sum of config step latencies, per episode,
   with a bootstrap CI over episodes.

3. Token classes (``token_class_table``): MLX marks every output token as coming
   from the draft or from the target. We label each output character as JSON
   structure (braces, quotes, keys, tags), function name, or argument value, and
   compute the share of each class's tokens that the draft supplied. Chat (W1)
   and code (W2) outputs are one class each, as contrast.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

from analysis.stats import _gkey, _wl_index, bootstrap_mean_ci, bootstrap_ratio_ci, per_prompt_median, usable
from src.configs import baseline_name

# ---------------------------------------------------------------- time split


def _prefill_decode_s(r: dict) -> tuple[float | None, float | None]:
    p, d = r.get("prompt_ms"), r.get("predicted_ms")
    return (p / 1000.0 if isinstance(p, (int, float)) else None,
            d / 1000.0 if isinstance(d, (int, float)) else None)


def time_split_table(records: Iterable[dict], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    recs = usable(records)
    pre: dict = defaultdict(lambda: defaultdict(list))
    dec: dict = defaultdict(lambda: defaultdict(list))
    for r in recs:
        p, d = _prefill_decode_s(r)
        if p is None or d is None:
            continue
        key = (_gkey(r), r["config"])
        pre[key][r["prompt_id"]].append(p)
        dec[key][r["prompt_id"]].append(d)
    med = lambda m: {k: {pid: float(np.median(v)) for pid, v in d.items()} for k, d in m.items()}  # noqa: E731
    pre_m, dec_m = med(pre), med(dec)
    lat = per_prompt_median(recs, "latency_s")
    rows = []
    for (g, cfg), cfg_dec in dec_m.items():
        base = baseline_name(g[1])
        bkey = (g, base)
        if bkey not in dec_m:
            continue
        common = sorted(set(cfg_dec) & set(dec_m[bkey]) & set(lat.get((g, cfg), {})) & set(lat.get(bkey, {})))
        if not common:
            continue
        P = np.array([pre_m[bkey][p] for p in common])
        D = np.array([dec_m[bkey][p] for p in common])
        P2 = np.array([pre_m[(g, cfg)][p] for p in common])
        D2 = np.array([cfg_dec[p] for p in common])
        L = np.array([lat[bkey][p] for p in common])
        L2 = np.array([lat[(g, cfg)][p] for p in common])
        s_dec, dlo, dhi = bootstrap_ratio_ci(D, D2, n_boot, seed) if cfg != base else (1.0, None, None)
        s_e2e, elo, ehi = bootstrap_ratio_ci(L, L2, n_boot, seed) if cfg != base else (1.0, None, None)
        predicted = None
        if s_dec:
            predicted = float((P.mean() + D.mean()) / (P2.mean() + D.mean() / s_dec))
        rows.append({
            "pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
            "n_prompts": len(common),
            "prefill_s_mean": float(P2.mean()), "decode_s_mean": float(D2.mean()),
            "latency_s_mean": float(L2.mean()),
            "other_s_mean": float((L2 - P2 - D2).mean()),
            "prefill_share": float(P2.mean() / (P2.mean() + D2.mean())) if (P2.mean() + D2.mean()) > 0 else None,
            "base_prefill_share": float(P.mean() / (P.mean() + D.mean())) if (P.mean() + D.mean()) > 0 else None,
            "prefill_ratio": float(P.mean() / P2.mean()) if P2.mean() > 0 else None,
            "decode_speedup": s_dec, "decode_ci_lo": dlo, "decode_ci_hi": dhi,
            "e2e_speedup": s_e2e, "e2e_ci_lo": elo, "e2e_ci_hi": ehi,
            "amdahl_predicted_e2e": predicted,
        })
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], _wl_index(r["workload"]), r["config"]))
    return rows


# ------------------------------------------------------------- episode time


def episode_table(records: Iterable[dict], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    recs = [r for r in usable(records) if r.get("episode_id") is not None]
    lat = per_prompt_median(recs, "latency_s")
    ep_of = {r["prompt_id"]: r["episode_id"] for r in recs}
    rows = []
    for (g, cfg), cfg_lat in lat.items():
        base = baseline_name(g[1])
        if cfg == base or (g, base) not in lat:
            continue
        base_lat = lat[(g, base)]
        b_ep: dict = defaultdict(float)
        c_ep: dict = defaultdict(float)
        n_steps: Counter = Counter()
        complete: dict = defaultdict(lambda: True)
        for pid in set(base_lat) | set(cfg_lat):
            ep = ep_of[pid]
            if pid in base_lat and pid in cfg_lat:
                b_ep[ep] += base_lat[pid]
                c_ep[ep] += cfg_lat[pid]
                n_steps[ep] += 1
            else:
                complete[ep] = False
        eps = sorted(e for e in b_ep if complete[e])
        if not eps:
            continue
        b = [b_ep[e] for e in eps]
        c = [c_ep[e] for e in eps]
        point, lo, hi = bootstrap_ratio_ci(b, c, n_boot, seed)
        per_ep = [bb / cc for bb, cc in zip(b, c)]
        rows.append({
            "pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
            "n_episodes": len(eps), "steps_per_episode_mean": float(np.mean([n_steps[e] for e in eps])),
            "base_episode_s_mean": float(np.mean(b)), "config_episode_s_mean": float(np.mean(c)),
            "episode_speedup": point, "ci_lo": lo, "ci_hi": hi,
            "share_episodes_faster": float(np.mean([x > 1 for x in per_ep])),
            "saved_s_per_episode_mean": float(np.mean(np.array(b) - np.array(c))),
        })
    rows.sort(key=lambda r: (r["pair"], r["backend"], r["temperature"], r["config"]))
    return rows


# ------------------------------------------------------------ token classes
STRUCTURE, NAME, VALUE, OUTSIDE = "structure", "name", "value", "outside"
NAME_KEYS = {"name", "function"}


def char_labels(text: str) -> list[str]:
    """Label every character of a (possibly malformed) JSON-bearing output.

    Inside a JSON object: punctuation, whitespace and keys are "structure"; the
    value of a "name"/"function" key is "name"; any other string, number,
    true/false/null is "value". Characters outside any object are "outside"
    (prose, or template tags such as <tool_call>)."""
    n = len(text)
    labels = [OUTSIDE] * n
    depth = 0
    i = 0
    last_key: str | None = None
    while i < n:
        ch = text[i]
        if ch == '"' and depth > 0:
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j = min(j, n - 1)
            k = j + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            is_key = k < n and text[k] == ":"
            content = text[i + 1:j]
            if is_key:
                lab = STRUCTURE
                last_key = content
            else:
                lab = NAME if last_key in NAME_KEYS else VALUE
                last_key = None
            labels[i] = labels[j] = STRUCTURE
            for t in range(i + 1, j):
                labels[t] = lab
            i = j + 1
            continue
        if ch in "{[":
            depth += 1
            labels[i] = STRUCTURE
        elif ch in "}]":
            labels[i] = STRUCTURE if depth > 0 else OUTSIDE
            depth = max(0, depth - 1)
        elif depth > 0:
            if ch in ",: \t\r\n":
                labels[i] = STRUCTURE
                if ch == ",":
                    last_key = None
            else:
                labels[i] = VALUE  # numbers, true/false/null
        i += 1
    return labels


def token_labels(token_texts: list[str]) -> list[str]:
    """Majority character label per token (whitespace-only tokens count as structure inside JSON)."""
    text = "".join(token_texts)
    labels = char_labels(text)
    out, pos = [], 0
    for t in token_texts:
        seg = labels[pos:pos + len(t)]
        pos += len(t)
        if not seg:
            out.append(OUTSIDE)
            continue
        c = Counter(x for x, ch in zip(seg, t) if not ch.isspace()) or Counter(seg)
        out.append(c.most_common(1)[0][0])
    return out


WORKLOAD_CLASS = {"W1": "chat text", "W2": "code"}


def token_class_table(records: Iterable[dict], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Share of output tokens supplied by the draft, per workload and token class (MLX records)."""
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in usable(records):
        fd, tt = r.get("from_draft"), r.get("token_texts")
        if not fd or not tt or len(fd) != len(tt):
            continue
        if r["workload"] in WORKLOAD_CLASS:
            labs = [WORKLOAD_CLASS[r["workload"]]] * len(tt)
        else:
            labs = token_labels(tt)
        cell = groups[(_gkey(r), r["config"])]
        for lab, d in zip(labs, fd):
            cell[lab][r["prompt_id"]][0] += int(d)
            cell[lab][r["prompt_id"]][1] += 1
    rows = []
    for (g, cfg), by_lab in groups.items():
        for lab, by_prompt in by_lab.items():
            vals = [a / n for a, n in by_prompt.values() if n > 0]
            mean, lo, hi = bootstrap_mean_ci(vals, n_boot, seed)
            drafted = sum(a for a, _ in by_prompt.values())
            total = sum(n for _, n in by_prompt.values())
            rows.append({"pair": g[0], "backend": g[1], "workload": g[2], "temperature": g[3], "config": cfg,
                         "token_class": lab, "n_prompts": len(vals), "n_tokens": total,
                         "draft_share_pooled": drafted / total if total else None,
                         "draft_share_mean": mean, "ci_lo": lo, "ci_hi": hi})
    order = [STRUCTURE, NAME, VALUE, OUTSIDE, "chat text", "code"]
    rows.sort(key=lambda r: (r["pair"], r["temperature"], _wl_index(r["workload"]), r["config"],
                             order.index(r["token_class"]) if r["token_class"] in order else 99))
    return rows
