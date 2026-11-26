"""Build W5 (long agent contexts) by replaying BFCL multi-turn base tasks.

1. Run pair A's target once, without speculation, through BFCL's multi-turn base
   tasks. Tool calls go through native tool calling (chat template + --jinja)
   and are executed in BFCL's simulated environments. Every trajectory is saved
   to data/w5_trajectories.jsonl (resumable: finished entries are skipped).
2. Sample steps with a fixed seed. Each sampled step's full context (tool
   schemas, earlier calls and tool results) becomes one W5 prompt, with its
   context length in tokens recorded as meta.context_tokens.

    python -m data.build_w5 --pair A
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

from data.bfcl_utils import (
    bfcl_function_to_tool,
    find_bfcl_data_dir,
    find_bfcl_file,
    id_sort_key,
    load_bfcl_jsonl,
    load_func_docs,
)
from data.utils import length_stats, update_manifest
from src.common import ROOT, append_jsonl, read_jsonl, write_jsonl

DEFAULT_SEED = 20261103
MAX_NEW_TOKENS = 256

EXECUTOR_MODULES = (
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
    "bfcl.eval_checker.multi_turn_eval.multi_turn_utils",
)

ChatFn = Callable[[list[dict], list[dict]], dict]
ExecFn = Callable[[list[str]], list[str]]


# ---------------------------------------------------------------- tool calls
def tools_for_entry(entry: dict, data_dir: Path) -> tuple[list[dict], dict[str, str]]:
    excluded = set(entry.get("excluded_function") or [])
    docs = [d for d in load_func_docs(data_dir, entry["involved_classes"]) if d["name"] not in excluded]
    tools = [bfcl_function_to_tool(d) for d in docs]
    name_map = {t["function"]["name"]: d["name"] for t, d in zip(tools, docs)}
    return tools, name_map


def parse_tool_arguments(raw: Any) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"arguments are not valid JSON: {e}") from e
        if not isinstance(val, dict):
            raise ValueError("arguments must be a JSON object")
        return val
    raise ValueError(f"unsupported arguments type {type(raw).__name__}")


def tool_call_to_bfcl(name: str, args: dict) -> str:
    """BFCL executes calls written as Python source, e.g. ``cd(folder='docs')``."""
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


class BfclExecutor:
    """Executes calls in BFCL's stateful simulated environments (one state per entry)."""

    def __init__(self, model_name: str = "spec_w5"):
        self.model_name = model_name
        self._fn = None
        errors = []
        for mod in EXECUTOR_MODULES:
            try:
                self._fn = getattr(importlib.import_module(mod), "execute_multi_turn_func_call")
                break
            except (ImportError, AttributeError) as e:
                errors.append(f"{mod}: {e}")
        if self._fn is None:
            raise ImportError("could not import BFCL's execute_multi_turn_func_call; tried:\n" + "\n".join(errors))

    def execute(self, entry: dict, calls: list[str]) -> list[str]:
        results, _ = self._fn(calls, entry["initial_config"], entry["involved_classes"], self.model_name, entry["id"])
        return [r if isinstance(r, str) else json.dumps(r, default=str) for r in results]


# ------------------------------------------------------------------- episode
def run_episode(entry: dict, tools: list[dict], name_map: dict[str, str], chat_fn: ChatFn,
                execute_fn: ExecFn, max_steps_per_turn: int = 8) -> dict:
    """Play one multi-turn task. Each model call is one *step*; its input context is saved.

    If the server rejects a model response (e.g. llama-server returns HTTP 500 because the
    model emitted tool-call arguments that are not valid JSON), the step is kept, since its
    context is still a real agent state, and the episode ends there with ``aborted`` set.
    A broken tool call ends a real agent run too."""
    from src.client import ClientError

    steps: list[dict] = []
    messages: list[dict] = []
    for t_idx, turn in enumerate(entry["question"]):
        messages.extend(copy.deepcopy(turn))
        for s in range(max_steps_per_turn):
            context = copy.deepcopy(messages)
            try:
                resp = chat_fn(context, tools)
            except ClientError as e:
                steps.append({
                    "turn_index": t_idx, "step_in_turn": s, "step_index": len(steps),
                    "context": context, "context_tokens": None,
                    "response": {"content": None, "tool_calls": [], "error": str(e)[:500]},
                    "tool_results": [],
                })
                return {"entry_id": entry["id"], "steps": steps, "final_messages": messages,
                        "aborted": str(e)[:500]}
            msg = resp["choices"][0]["message"]
            usage = resp.get("usage") or {}
            tool_calls = msg.get("tool_calls") or []
            step: dict[str, Any] = {
                "turn_index": t_idx, "step_in_turn": s, "step_index": len(steps),
                "context": context, "context_tokens": usage.get("prompt_tokens"),
                "response": {"content": msg.get("content"), "tool_calls": copy.deepcopy(tool_calls)},
                "tool_results": [],
            }
            steps.append(step)
            if not tool_calls:
                messages.append({"role": "assistant", "content": msg.get("content") or ""})
                break
            norm = []
            for j, tc in enumerate(tool_calls):
                fn = tc.get("function") or {}
                raw = fn.get("arguments", "{}")
                norm.append({
                    "id": tc.get("id") or f"call_{step['step_index']}_{j}",
                    "type": "function",
                    "function": {"name": fn.get("name"), "arguments": raw if isinstance(raw, str) else json.dumps(raw)},
                })
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": norm})
            calls: list[tuple[int, str]] = []
            results_by_idx: dict[int, str] = {}
            for j, tc in enumerate(norm):
                try:
                    args = parse_tool_arguments(tc["function"]["arguments"])
                    name = name_map.get(tc["function"]["name"], tc["function"]["name"])
                    calls.append((j, tool_call_to_bfcl(name, args)))
                except ValueError as e:
                    results_by_idx[j] = f"Error: could not parse arguments: {e}"
            if calls:
                results = execute_fn([c for _, c in calls])
                for (j, _), r in zip(calls, results):
                    results_by_idx[j] = r
            for j, tc in enumerate(norm):
                content = results_by_idx.get(j, "Error: no result")
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                                 "content": content})
                step["tool_results"].append(content)
    return {"entry_id": entry["id"], "steps": steps, "final_messages": messages}


# ------------------------------------------------------------------ sampling
def sample_steps(trajectories: list[dict], n: int, seed: int = DEFAULT_SEED) -> list[tuple[dict, dict]]:
    pool = [(t, s) for t in sorted(trajectories, key=lambda t: id_sort_key(t["entry_id"])) for s in t["steps"]]
    chosen = random.Random(seed).sample(pool, min(n, len(pool)))
    return sorted(chosen, key=lambda ts: (id_sort_key(ts[0]["entry_id"]), ts[1]["step_index"]))


def sample_episodes(trajectories: list[dict], n_steps: int, seed: int = DEFAULT_SEED) -> list[tuple[dict, dict]]:
    """Keep whole episodes (every step), chosen at random until about n_steps steps are kept.

    Whole episodes make the episode-level metric possible: total agent time for a
    task is the sum over all of its steps."""
    trajs = sorted([t for t in trajectories if t["steps"]], key=lambda t: id_sort_key(t["entry_id"]))
    random.Random(seed).shuffle(trajs)
    chosen: list[tuple[dict, dict]] = []
    for t in trajs:
        if len(chosen) >= n_steps:
            break
        chosen.extend((t, s) for s in t["steps"])
    return sorted(chosen, key=lambda ts: (id_sort_key(ts[0]["entry_id"]), ts[1]["step_index"]))


def step_to_prompt(traj: dict, step: dict, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    return {
        "id": f"w5-{traj['entry_id']}-s{step['step_index']:03d}",
        "workload": "W5",
        "messages": step["context"],
        "tools": traj.get("tools"),
        "max_new_tokens": max_new_tokens,
        "meta": {
            "source": "bfcl_multi_turn_base_replay",
            "entry_id": traj["entry_id"],
            "turn_index": step["turn_index"],
            "step_index": step["step_index"],
            "context_tokens": step.get("context_tokens"),
            "n_context_messages": len(step["context"]),
            "reference_output": step["response"],
        },
    }


# ---------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="A")
    ap.add_argument("--pairs-config", default=str(ROOT / "configs" / "pairs.yaml"))
    ap.add_argument("--bfcl-data-dir")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--limit-entries", type=int, help="only the first N multi-turn tasks")
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-steps-per-turn", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--port", type=int)
    ap.add_argument("--sample", choices=["steps", "episodes"], default="episodes",
                    help="'episodes' keeps whole episodes (needed for episode-level time); 'steps' samples steps")
    args = ap.parse_args(argv)

    from src.backends import LlamaCppBackend
    from src.configs import load_pairs_file, parse_config_name

    out_dir = Path(args.out_dir)
    data_dir = find_bfcl_data_dir(args.bfcl_data_dir)
    mt_path = find_bfcl_file(data_dir, "multi_turn_base")
    entries = sorted(load_bfcl_jsonl(mt_path), key=lambda e: id_sort_key(e["id"]))
    if args.limit_entries:
        entries = entries[: args.limit_entries]

    traj_path = out_dir / "w5_trajectories.jsonl"
    done = {t["entry_id"] for t in read_jsonl(traj_path)} if traj_path.exists() else set()
    todo = [e for e in entries if e["id"] not in done]
    print(f"{len(entries)} multi-turn tasks from {mt_path.name}; {len(done)} already replayed, {len(todo)} to run")

    pairs, settings = load_pairs_file(args.pairs_config)
    pair = pairs[args.pair]
    server_version = None
    if todo:
        executor = BfclExecutor(model_name=f"spec_w5_{pair.name}")
        backend = LlamaCppBackend(pair, parse_config_name("BASE"), settings,
                                  log_path=ROOT / "results" / "logs" / "build_w5.log", port=args.port)
        backend.start()
        server_version = backend.info.get("version")
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(traj_path, "a", encoding="utf-8") as fh:
                for i, entry in enumerate(todo, 1):
                    tools, name_map = tools_for_entry(entry, data_dir)

                    def chat_fn(msgs: list[dict], tl: list[dict]) -> dict:
                        return backend.client.chat(msgs, tl, max_tokens=args.max_new_tokens, temperature=0.0,
                                                   seed=args.seed, chat_template_kwargs=pair.chat_template_kwargs)

                    traj = run_episode(entry, tools, name_map, chat_fn,
                                       lambda calls, e=entry: executor.execute(e, calls), args.max_steps_per_turn)
                    traj.update({"tools": tools, "pair": pair.name, "server_version": server_version})
                    append_jsonl(fh, traj)
                    print(f"  [{i}/{len(todo)}] {entry['id']}: {len(traj['steps'])} steps")
        finally:
            backend.stop()

    trajectories = read_jsonl(traj_path)
    sampler = sample_episodes if args.sample == "episodes" else sample_steps
    chosen = sampler(trajectories, args.n_steps, args.seed)
    records = [step_to_prompt(t, s, args.max_new_tokens) for t, s in chosen]
    write_jsonl(out_dir / "w5.jsonl", records)

    ctx = [r["meta"]["context_tokens"] for r in records if r["meta"]["context_tokens"] is not None]
    stats = length_stats(ctx)
    n_steps_total = sum(len(t["steps"]) for t in trajectories)
    update_manifest(out_dir / "manifest.json", "W5", {
        "source": mt_path.name, "pair": pair.name, "seed": args.seed, "file": "w5.jsonl", "sample": args.sample,
        "n_episodes": len({t["entry_id"] for t, _ in chosen}),
        "count": len(records), "n_trajectories": len(trajectories), "n_steps_total": n_steps_total,
        "context_tokens": stats,
    })
    print(f"W5: {len(records)} prompts sampled from {n_steps_total} steps in {len(trajectories)} trajectories")
    if stats.get("count"):
        print(f"W5 context tokens: min={stats['min']} median={stats['median']} p90={stats['p90']} max={stats['max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
