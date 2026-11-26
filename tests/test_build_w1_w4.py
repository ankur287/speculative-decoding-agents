import gzip
import json
from pathlib import Path

import pytest

from data import build_w1_w4 as b
from data.bfcl_utils import (
    bfcl_function_to_tool,
    convert_schema,
    find_bfcl_file,
    question_messages,
)
from data.utils import length_stats
from src.common import read_jsonl


# -------------------------------------------------------------- BFCL helpers
def test_convert_schema_maps_gorilla_types():
    src = {"type": "dict", "properties": {
        "x": {"type": "float", "description": "a float"},
        "items": {"type": "tuple", "items": {"type": "integer"}},
        "type": {"type": "string", "enum": ["dict", "list"]},  # property literally named "type"
        "nested": {"type": "dict", "properties": {"flag": {"type": "bool"}}},
        "opt": {"type": "any", "default": {"type": "dict"}},
    }, "required": ["x"]}
    out = convert_schema(src)
    assert out["type"] == "object"
    p = out["properties"]
    assert p["x"]["type"] == "number"
    assert p["items"] == {"type": "array", "items": {"type": "integer"}}
    assert p["type"] == {"type": "string", "enum": ["dict", "list"]}  # enum values untouched
    assert p["nested"]["properties"]["flag"]["type"] == "boolean"
    assert p["opt"]["default"] == {"type": "dict"}  # literal default untouched
    assert out["required"] == ["x"]


def test_bfcl_function_to_tool_sanitizes_name():
    t = bfcl_function_to_tool({"name": "math.factorial", "description": "d",
                               "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}}})
    assert t["type"] == "function"
    assert t["function"]["name"] == "math_factorial"
    assert t["function"]["parameters"]["type"] == "object"


@pytest.mark.parametrize("q,expected", [
    ("hi", [{"role": "user", "content": "hi"}]),
    ([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]], [{"role": "user", "content": "a"}]),
    ([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
     [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]),
])
def test_question_messages(q, expected):
    assert question_messages(q) == expected


def test_question_messages_rejects_unknown():
    with pytest.raises(ValueError):
        question_messages(42)


def test_find_bfcl_file_prefers_highest_version(tmp_path: Path):
    for name in ["BFCL_v3_simple.json", "BFCL_v4_simple_python.json", "BFCL_v3_multiple.json",
                 "BFCL_v4_multiple.json", "BFCL_v3_parallel_multiple.json"]:
        (tmp_path / name).write_text("")
    assert find_bfcl_file(tmp_path, "multiple").name == "BFCL_v4_multiple.json"
    assert find_bfcl_file(tmp_path, "simple").name == "BFCL_v3_simple.json"  # exact name wins over _python
    (tmp_path / "BFCL_v3_simple.json").unlink()
    assert find_bfcl_file(tmp_path, "simple").name == "BFCL_v4_simple_python.json"
    with pytest.raises(FileNotFoundError):
        find_bfcl_file(tmp_path, "multi_turn_base")


# ------------------------------------------------------------------- W1/W2
def test_load_mt_bench(tmp_path: Path):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps({"question_id": q, "category": "writing", "turns": [f"first {q}", "second"]})
                           for q in (82, 81)))
    recs = b.load_mt_bench(p)
    assert [r["id"] for r in recs] == ["w1-081", "w1-082"]
    assert recs[0]["messages"] == [{"role": "user", "content": "first 81"}]
    assert recs[0]["max_new_tokens"] == 512 and recs[0]["tools"] is None


def test_load_humaneval_gz(tmp_path: Path):
    p = tmp_path / "HumanEval.jsonl.gz"
    with gzip.open(p, "wt") as f:
        for i in (10, 2):
            f.write(json.dumps({"task_id": f"HumanEval/{i}", "prompt": f"def f{i}():\n", "entry_point": f"f{i}"}) + "\n")
    recs = b.load_humaneval(p)
    assert [r["id"] for r in recs] == ["w2-002", "w2-010"]
    assert "def f2():" in recs[0]["messages"][0]["content"]


# ---------------------------------------------------------------------- W3
def _bfcl_entries(prefix: str, n: int) -> list[dict]:
    return [{"id": f"{prefix}_{i}", "question": [[{"role": "user", "content": f"q{i}"}]],
             "function": [{"name": f"fn.{i}", "description": "", "parameters": {"type": "dict", "properties": {}}}]}
            for i in range(n)]


def test_build_w3_sizes_and_determinism():
    s, m = _bfcl_entries("simple", 30), _bfcl_entries("multiple", 30)
    a = b.build_w3(s, m, n=20, seed=1)
    assert len(a) == 20
    assert sum(r["meta"]["category"] == "simple" for r in a) == 10
    assert a == b.build_w3(list(reversed(s)), m, n=20, seed=1)  # input order does not matter
    assert [r["id"] for r in a] != [r["id"] for r in b.build_w3(s, m, n=20, seed=2)]
    assert all(r["tools"][0]["function"]["name"].startswith("fn_") for r in a)
    assert len({r["id"] for r in a}) == 20


def test_build_w3_tops_up_when_one_category_is_short():
    recs = b.build_w3(_bfcl_entries("simple", 30), _bfcl_entries("multiple", 4), n=20, seed=1)
    assert len(recs) == 20
    assert sum(r["meta"]["category"] == "multiple" for r in recs) == 4


# ---------------------------------------------------------------------- W4
def test_build_w4_deterministic_and_valid():
    a = b.build_w4(60, seed=5)
    assert a == b.build_w4(60, seed=5)
    assert a != b.build_w4(60, seed=6)
    assert len(a) == 60 and len({r["id"] for r in a}) == 60
    assert {r["meta"]["domain"] for r in a} == {d for d, _ in b.W4_DOMAINS}
    for r in a:
        schema, expected, text = r["meta"]["schema"], r["meta"]["expected"], r["meta"]["text"]
        assert set(schema["required"]) == set(expected) == set(schema["properties"])
        for v in expected.values():
            if isinstance(v, str):
                assert v in text  # values are copyable from the text
        assert json.dumps(schema, indent=2) in r["messages"][0]["content"]
        assert r["max_new_tokens"] == 256


def test_length_stats():
    s = length_stats([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert s["min"] == 1 and s["max"] == 10 and s["count"] == 10 and s["p90"] == 9
    assert length_stats([]) == {"count": 0}


# -------------------------------------------------------------------- main
def test_main_end_to_end_with_local_files(tmp_path: Path):
    mt = tmp_path / "q.jsonl"
    mt.write_text("\n".join(json.dumps({"question_id": i, "category": "c", "turns": [f"t{i}"]}) for i in range(81, 84)))
    he = tmp_path / "he.jsonl"
    he.write_text(json.dumps({"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f"}) + "\n")
    bfcl = tmp_path / "bfcl"
    bfcl.mkdir()
    (bfcl / "BFCL_v3_simple.json").write_text("\n".join(json.dumps(e) for e in _bfcl_entries("simple", 5)))
    (bfcl / "BFCL_v3_multiple.json").write_text("\n".join(json.dumps(e) for e in _bfcl_entries("multiple", 5)))
    out = tmp_path / "out"
    rc = b.main(["--out-dir", str(out), "--mt-bench-file", str(mt), "--humaneval-file", str(he),
                 "--bfcl-data-dir", str(bfcl), "--n-w3", "6", "--n-w4", "12"])
    assert rc == 0
    assert len(read_jsonl(out / "w1.jsonl")) == 3
    assert len(read_jsonl(out / "w2.jsonl")) == 1
    assert len(read_jsonl(out / "w3.jsonl")) == 6
    assert len(read_jsonl(out / "w4.jsonl")) == 12
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["W4"]["count"] == 12 and len(manifest["W1"]["sha256"]) == 64
