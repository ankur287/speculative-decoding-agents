import json

from src import verify_match as vm
from tests.helpers import draft_record, make_record, write_jsonl


def test_first_divergence():
    assert vm.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert vm.first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert vm.first_divergence([1, 2], [1, 2, 3]) == 2
    assert vm.first_divergence("abc", "abd") == 2
    assert vm.first_divergence([], []) is None


def _by(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def test_verify_statuses():
    records = [
        make_record(prompt_id="p0", repeat=0),
        make_record(prompt_id="p0", repeat=1),                                   # BASE determinism
        draft_record(4, 0.5, 3, 4, prompt_id="p0"),                              # match
        draft_record(8, 0.5, 3, 4, prompt_id="p0", output_tokens=[1, 2, 9]),     # mismatch at 2
        draft_record(2, 0.5, 3, 4, prompt_id="p0", prompt_sha256="other"),       # prompt mismatch
        draft_record(4, 0.5, 3, 4, prompt_id="p9"),                              # no BASE for p9
        draft_record(4, 0.5, 3, 4, prompt_id="p0", temperature=0.7),             # sampled: ignored
        draft_record(4, 0.5, 3, 4, prompt_id="p0", error="boom"),                # errored: ignored
    ]
    rows, summary = vm.verify(records)
    assert len(rows) == 6
    assert _by(rows, config="BASE", repeat=0)[0]["status"] == "reference"
    assert _by(rows, config="BASE", repeat=1)[0]["status"] == "match"
    assert _by(rows, config="DRAFT-4", prompt_id="p0")[0]["status"] == "match"
    mm = _by(rows, config="DRAFT-8")[0]
    assert mm["status"] == "mismatch" and mm["first_diff"] == 2 and mm["method"] == "tokens"
    assert _by(rows, config="DRAFT-2")[0]["status"] == "prompt_mismatch"
    assert _by(rows, prompt_id="p9")[0]["status"] == "no_baseline"
    t = summary["totals"]
    assert (t["match"], t["mismatch"], t["prompt_mismatch"], t["no_baseline"], t["reference"]) == (2, 1, 1, 1, 1)
    g = {x["config"]: x for x in summary["groups"]}
    assert g["DRAFT-4"]["all_match"] is True and g["DRAFT-8"]["all_match"] is False


def test_verify_text_fallback_and_mlx_baseline():
    records = [
        make_record(output_tokens=None, output_text="hello"),
        draft_record(4, 0.5, 1, 2, output_tokens=None, output_text="hellO"),
        make_record(backend="mlx", config="MLX-BASE", config_kind="mlx_base"),
        make_record(backend="mlx", config="MLX-DRAFT-4", config_kind="mlx_draft", k=4),
    ]
    rows, _ = vm.verify(records)
    txt = _by(rows, config="DRAFT-4")[0]
    assert txt["method"] == "text" and txt["status"] == "mismatch" and txt["first_diff"] == 4
    assert _by(rows, config="MLX-DRAFT-4")[0]["status"] == "match"


def test_verify_main_writes_outputs(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / "a.jsonl", [make_record(), draft_record(4, 0.5, 1, 2, output_tokens=[0])])
    write_jsonl(raw / "_skipped.jsonl", [{"batch_id": "x", "reason": "r"}])
    out = tmp_path / "verify"
    assert vm.main(["--raw-dir", str(raw), "--out-dir", str(out)]) == 0
    assert vm.main(["--raw-dir", str(raw), "--out-dir", str(out), "--strict"]) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["totals"]["mismatch"] == 1
    assert (out / "matches.jsonl").exists()
    assert vm.main(["--raw-dir", str(tmp_path / "empty"), "--out-dir", str(out)]) == 1
