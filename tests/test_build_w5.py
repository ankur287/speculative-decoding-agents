import json
from pathlib import Path

import pytest

from data.build_w5 import (
    parse_tool_arguments,
    run_episode,
    sample_episodes,
    sample_steps,
    step_to_prompt,
    tool_call_to_bfcl,
    tools_for_entry,
)


def test_tool_call_to_bfcl():
    assert tool_call_to_bfcl("ls", {}) == "ls()"
    assert tool_call_to_bfcl("cd", {"folder": "docs"}) == "cd(folder='docs')"
    s = tool_call_to_bfcl("f", {"n": 3, "flag": True, "xs": [1, "a"], "d": {"k": None}})
    assert s == "f(n=3, flag=True, xs=[1, 'a'], d={'k': None})"
    assert tool_call_to_bfcl("echo", {"s": "it's"}) == "echo(s=\"it's\")"


def test_parse_tool_arguments():
    assert parse_tool_arguments('{"a": 1}') == {"a": 1}
    assert parse_tool_arguments({"a": 1}) == {"a": 1}
    assert parse_tool_arguments("") == {} and parse_tool_arguments(None) == {}
    with pytest.raises(ValueError):
        parse_tool_arguments("{bad")
    with pytest.raises(ValueError):
        parse_tool_arguments("[1, 2]")


def _resp(content=None, tool_calls=None, prompt_tokens=0):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": prompt_tokens}}


def _tc(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


ENTRY = {
    "id": "multi_turn_base_0",
    "question": [[{"role": "user", "content": "go to docs"}], [{"role": "user", "content": "now list"}]],
    "initial_config": {}, "involved_classes": ["GorillaFileSystem"],
}


def test_run_episode_executes_calls_and_snapshots_context():
    responses = iter([
        _resp(tool_calls=[_tc("c1", "cd", '{"folder": "docs"}')], prompt_tokens=100),
        _resp(content="done", prompt_tokens=120),
        _resp(tool_calls=[_tc("c2", "ls", {})], prompt_tokens=140),
        _resp(content="listed", prompt_tokens=160),
    ])
    executed = []

    def exec_fn(calls):
        executed.append(list(calls))
        return [f"ok:{c}" for c in calls]

    traj = run_episode(ENTRY, [], {}, lambda msgs, tools: next(responses), exec_fn)
    assert executed == [["cd(folder='docs')"], ["ls()"]]
    steps = traj["steps"]
    assert len(steps) == 4
    assert steps[0]["context"] == [{"role": "user", "content": "go to docs"}]
    assert steps[0]["context_tokens"] == 100
    assert [m["role"] for m in steps[1]["context"]] == ["user", "assistant", "tool"]
    assert steps[1]["context"][2] == {"role": "tool", "tool_call_id": "c1", "name": "cd",
                                      "content": "ok:cd(folder='docs')"}
    assert [m["role"] for m in steps[2]["context"]] == ["user", "assistant", "tool", "assistant", "user"]
    assert steps[2]["turn_index"] == 1 and steps[2]["step_in_turn"] == 0
    # arguments given as a dict are stored as a JSON string, OpenAI-style
    assert steps[3]["context"][-2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert len(steps[0]["context"]) == 1  # snapshots are not mutated later
    assert traj["final_messages"][-1] == {"role": "assistant", "content": "listed"}


def test_run_episode_bad_arguments_and_name_map_and_step_cap():
    calls_seen = []

    def chat(msgs, tools):
        return _resp(tool_calls=[_tc(None, "my_fn", "{oops"), _tc("x", "my_fn", '{"a": 1}')])

    def exec_fn(calls):
        calls_seen.append(calls)
        return ["r"] * len(calls)

    entry = {**ENTRY, "question": [[{"role": "user", "content": "go"}]]}
    traj = run_episode(entry, [], {"my_fn": "my.fn"}, chat, exec_fn, max_steps_per_turn=2)
    assert len(traj["steps"]) == 2  # capped
    assert calls_seen[0] == ["my.fn(a=1)"]
    results = traj["steps"][0]["tool_results"]
    assert results[0].startswith("Error: could not parse arguments") and results[1] == "r"
    assert traj["final_messages"][1]["tool_calls"][0]["id"] == "call_0_0"  # generated id


def _traj(eid, n):
    return {"entry_id": eid, "tools": [{"type": "function"}],
            "steps": [{"step_index": i, "turn_index": 0, "context": [{"role": "user", "content": str(i)}],
                       "context_tokens": 100 + i, "response": {"content": "x", "tool_calls": []}}
                      for i in range(n)]}


def test_sample_steps_deterministic_and_bounded():
    trajs = [_traj("multi_turn_base_2", 5), _traj("multi_turn_base_10", 5), _traj("multi_turn_base_1", 5)]
    a = sample_steps(trajs, 7, seed=3)
    assert len(a) == 7
    assert [(t["entry_id"], s["step_index"]) for t, s in a] == \
           [(t["entry_id"], s["step_index"]) for t, s in sample_steps(list(reversed(trajs)), 7, seed=3)]
    ids = [t["entry_id"] for t, _ in a]
    order = ["multi_turn_base_1", "multi_turn_base_2", "multi_turn_base_10"]
    assert ids == sorted(ids, key=order.index)  # numeric id order
    assert len(sample_steps(trajs, 100, seed=3)) == 15


def test_step_to_prompt():
    t = _traj("multi_turn_base_3", 2)
    p = step_to_prompt(t, t["steps"][1])
    assert p["id"] == "w5-multi_turn_base_3-s001"
    assert p["workload"] == "W5" and p["max_new_tokens"] == 256
    assert p["tools"] == t["tools"] and p["messages"] == t["steps"][1]["context"]
    assert p["meta"]["context_tokens"] == 101 and p["meta"]["entry_id"] == "multi_turn_base_3"


def test_tools_for_entry_respects_excluded(tmp_path: Path):
    doc_dir = tmp_path / "multi_turn_func_doc"
    doc_dir.mkdir()
    fns = [{"name": "cd", "description": "", "parameters": {"type": "dict", "properties": {"folder": {"type": "string"}}}},
           {"name": "rm", "description": "", "parameters": {"type": "dict", "properties": {}}}]
    (doc_dir / "gorilla_file_system.json").write_text("\n".join(json.dumps(f) for f in fns))
    entry = {"involved_classes": ["GorillaFileSystem"], "excluded_function": ["rm"]}
    tools, name_map = tools_for_entry(entry, tmp_path)
    assert [t["function"]["name"] for t in tools] == ["cd"]
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert name_map == {"cd": "cd"}


def test_sample_episodes_keeps_whole_episodes():
    trajs = [_traj("multi_turn_base_2", 3), _traj("multi_turn_base_10", 4), _traj("multi_turn_base_1", 5)]
    a = sample_episodes(trajs, 6, seed=3)
    by_ep = {}
    for t, s in a:
        by_ep.setdefault(t["entry_id"], []).append(s["step_index"])
    sizes = {"multi_turn_base_2": 3, "multi_turn_base_10": 4, "multi_turn_base_1": 5}
    assert all(len(v) == sizes[k] for k, v in by_ep.items())
    assert len(a) >= 6
    assert a == sample_episodes(list(reversed(trajs)), 6, seed=3)


def test_run_episode_server_rejects_tool_call_ends_episode():
    from src.client import ClientError

    entry = {"id": "multi_turn_base_x",
             "question": [[{"role": "user", "content": "first"}], [{"role": "user", "content": "second"}]]}
    calls = {"n": 0}

    def chat_fn(msgs, tools):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ClientError("POST /v1/chat/completions -> HTTP 500: Failed to parse tool call arguments as JSON")
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {"prompt_tokens": 10}}

    traj = run_episode(entry, [], {}, chat_fn, lambda c: [])
    assert "HTTP 500" in traj["aborted"]
    assert len(traj["steps"]) == 2
    bad = traj["steps"][1]
    assert bad["turn_index"] == 1 and "error" in bad["response"]
    assert bad["context"][-1]["content"] == "second"
    assert calls["n"] == 2
