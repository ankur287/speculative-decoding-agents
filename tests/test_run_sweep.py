import json
from pathlib import Path

import pytest

from src import run_sweep as rs
from src.backends import PreparedPrompt
from src.client import ClientError
from src.common import read_jsonl
from src.configs import SweepSpec, parse_config_name
from src.verify_match import verify
from tests.helpers import chat_prompt, draft_record, make_record, write_jsonl


# ------------------------------------------------------------------ planning
def _sweep(**kw) -> SweepSpec:
    base = dict(name="s", pairs=["A"], workloads={"W1": None, "W3": None}, configs=["BASE", "DRAFT-4"],
                repeats=3, temperatures=[0.0], seed=11)
    base.update(kw)
    return SweepSpec(**base)


def test_expand_plan_is_complete_shuffled_and_deterministic():
    plan = rs.expand_plan(_sweep())
    assert len(plan) == 2 * 2 * 3
    assert len({b.batch_id for b in plan}) == len(plan)
    assert plan == rs.expand_plan(_sweep())
    assert plan != rs.expand_plan(_sweep(seed=12))
    ordered = sorted(plan, key=lambda b: (b.workload, b.config, b.repeat))
    assert plan != ordered  # shuffled


def test_batch_id_format():
    b = rs.Batch("A", "W3", "DRAFT-4+NGRAM-mod", 0.7, 2)
    assert b.batch_id == "A__W3__DRAFT-4+NGRAM-mod__t0p70__r2"


def test_request_seed_is_stable_and_config_independent():
    assert rs.request_seed(1, "w1-001", 0) == rs.request_seed(1, "w1-001", 0)
    assert rs.request_seed(1, "w1-001", 0) != rs.request_seed(1, "w1-001", 1)
    assert rs.request_seed(1, "w1-001", 0) != rs.request_seed(1, "w1-002", 0)


def test_shuffled_prompts_depends_on_batch():
    prompts = [chat_prompt(f"p{i:02d}") for i in range(20)]
    b1, b2 = rs.Batch("A", "W1", "BASE", 0.0, 0), rs.Batch("A", "W1", "BASE", 0.0, 1)
    o1 = [p["id"] for p in rs.shuffled_prompts(prompts, 1, b1)]
    assert o1 == [p["id"] for p in rs.shuffled_prompts(list(reversed(prompts)), 1, b1)]
    assert o1 != [p["id"] for p in rs.shuffled_prompts(prompts, 1, b2)]
    assert sorted(o1) == sorted(p["id"] for p in prompts)


def test_load_workload_limit(tmp_path: Path):
    write_jsonl(tmp_path / "w1.jsonl", [chat_prompt(f"w1-{i}") for i in (3, 1, 2)])
    assert [r["id"] for r in rs.load_workload(tmp_path, "W1", 2)] == ["w1-1", "w1-2"]
    with pytest.raises(FileNotFoundError):
        rs.load_workload(tmp_path, "W5")


def test_resolve_dynamic_configs(tmp_path: Path):
    rows = []
    for pid in ("p0", "p1", "p2"):
        rows.append(make_record(prompt_id=pid, latency_s=2.0))
        rows.append(draft_record(2, 3.0, 1, 4, prompt_id=pid))
        rows.append(draft_record(4, 1.0, 3, 4, prompt_id=pid))
        rows.append(draft_record(8, 1.5, 5, 8, prompt_id=pid))
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert rs.resolve_dynamic_configs(["BASE", "@best_k:2"], tmp_path) == ["BASE", "DRAFT-4", "DRAFT-8"]
    assert rs.resolve_dynamic_configs(["MLX-BASE", "@best_k_mlx:1"], tmp_path) == ["MLX-BASE", "MLX-DRAFT-4"]
    with pytest.raises(SystemExit):
        rs.resolve_dynamic_configs(["@best_k:5"], tmp_path)
    with pytest.raises(ValueError):
        rs.resolve_dynamic_configs(["@nope:1"], tmp_path)


# --------------------------------------------------------- run_batch (fake)
class FakeBackend:
    name = "fake"

    def __init__(self, fail_ids=(), die_on=None):
        self.info = {"version": {"raw": "fake", "build": 1}}
        self.fail_ids, self.die_on = set(fail_ids), die_on
        self.started = self.stopped = 0
        self.generated: list[tuple[str, int]] = []
        self.alive = False

    def start(self):
        self.started += 1
        self.alive = True

    def stop(self):
        self.stopped += 1
        self.alive = False

    def is_alive(self):
        return self.alive

    def prepare(self, rec):
        return PreparedPrompt(rec["id"], [1, 2, 3], 3, "h-" + rec["id"], "rendered " + rec["id"])

    def generate(self, prepared, max_new_tokens, temperature, seed):
        self.generated.append((prepared.prompt_id, max_new_tokens))
        if prepared.prompt_id == self.die_on:
            self.alive = False
            raise ClientError("connection refused")
        if prepared.prompt_id in self.fail_ids:
            raise ClientError("boom")
        return {"output_tokens": [7, 8], "output_text": "ab", "n_output_tokens": 2, "latency_s": 0.1,
                "ttft_s": 0.01, "draft_n": 4, "draft_n_accepted": 2, "acceptance_rate": 0.5, "prompt_tps": 9.9}


def test_run_batch_writes_records_meta_and_discards_warmup(tmp_path: Path):
    prompts = [chat_prompt(f"w1-{i}", max_new=64) for i in range(4)]
    batch = rs.Batch("A", "W1", "DRAFT-4", 0.0, 1)
    be = FakeBackend(fail_ids={"w1-2"})
    summary = rs.run_batch(batch, prompts, be, parse_config_name("DRAFT-4"), tmp_path, seed=5,
                           thermal_note="plugged in", rendered_dir=tmp_path / "rendered")
    final, partial, meta_path = rs.batch_paths(tmp_path, batch)
    assert final.exists() and not partial.exists() and meta_path.exists()
    rows = read_jsonl(final)
    assert len(rows) == 4 and be.started == 1 and be.stopped == 1
    assert len(be.generated) == 5 and be.generated[0][1] == rs.WARMUP_MAX_TOKENS  # warm-up + 4
    assert sorted(r["prompt_id"] for r in rows) == [p["id"] for p in prompts]
    bad = [r for r in rows if r["error"]]
    assert len(bad) == 1 and bad[0]["prompt_id"] == "w1-2" and "boom" in bad[0]["error"]
    good = [r for r in rows if not r["error"]][0]
    assert good["config_kind"] == "draft" and good["k"] == 4 and good["repeat"] == 1
    assert good["prompt_tokens"] == 3 and good["prompt_sha256"].startswith("h-")
    assert good["acceptance_rate"] == 0.5 and good["prompt_tps"] == 9.9
    assert set(rs.RESULT_KEYS) <= set(good)
    assert good["seed"] == rs.request_seed(5, good["prompt_id"], 1)
    meta = json.loads(meta_path.read_text())
    assert meta["thermal_note"] == "plugged in" and meta["warmup"]["discarded"]
    assert meta["prompt_order"] == [r["prompt_id"] for r in rows]
    assert "thermal_start" in meta and "thermal_end" in meta and meta["finished_at"]
    assert summary["n_ok"] == 3 and summary["n_errors"] == 1 and summary["acceptance_pooled"] == 0.5
    rendered = (tmp_path / "rendered" / "A__llamacpp__W1.txt").read_text()
    assert rendered.count("=====") == 2 * rs.RENDERED_SAMPLES


def test_run_batch_aborts_when_backend_dies(tmp_path: Path):
    prompts = [chat_prompt(f"w1-{i}") for i in range(3)]
    batch = rs.Batch("A", "W1", "BASE", 0.0, 0)
    order = [p["id"] for p in rs.shuffled_prompts(prompts, 5, batch)]
    be = FakeBackend(die_on=order[1])
    with pytest.raises(RuntimeError, match="backend died"):
        rs.run_batch(batch, prompts, be, parse_config_name("BASE"), tmp_path, seed=5, warmup=False)
    final, partial, _ = rs.batch_paths(tmp_path, batch)
    assert not final.exists() and partial.exists() and be.stopped == 1


def test_main_with_fake_backend_resumes(project):
    created = []

    def factory(pair, spec, settings, log_path, port):
        be = FakeBackend()
        created.append((spec.name, be))
        return be

    assert rs.main(project.sweep_args(), backend_factory=factory) == 0
    finals = sorted(p.name for p in project.out_dir.glob("*.jsonl"))
    assert len(finals) == 2 * 2 * 2  # workloads x configs x repeats
    assert len(created) == 8
    # W1 limited to 3 prompts, W3 to 2
    assert len(read_jsonl(project.out_dir / "A__W1__BASE__t0p00__r0.jsonl")) == 3
    assert len(read_jsonl(project.out_dir / "A__W3__DRAFT-4__t0p00__r1.jsonl")) == 2
    created.clear()
    assert rs.main(project.sweep_args(), backend_factory=factory) == 0
    assert created == []  # everything already done


def test_main_dry_run_and_unknown_sweep(project, capsys):
    assert rs.main(project.sweep_args() + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "8 batches planned" in out and "todo" in out
    assert rs.main(project.sweep_args("nope")) == 2


# --------------------------------------------- end to end with fake binary
@pytest.mark.integration
def test_end_to_end_with_fake_llama_server(project):
    assert rs.main(project.sweep_args()) == 0
    records = [r for p in sorted(project.out_dir.glob("*.jsonl")) if not p.name.startswith("_")
               for r in read_jsonl(p)]
    assert len(records) == (3 + 2) * 2 * 2
    assert all(r["error"] is None for r in records)
    for r in records:
        assert r["latency_s"] > 0 and r["output_tokens"] and r["prompt_tokens"] > 0
        if r["config"] == "DRAFT-4":
            assert r["draft_n"] > 0 and r["acceptance_rate"] == 0.5
        else:
            assert r["draft_n"] is None and r["acceptance_rate"] is None
        assert r["backend_version"]["build"] == 4242
    meta = json.loads((project.out_dir / "A__W1__DRAFT-4__t0p00__r0.meta.json").read_text())
    cmd = meta["backend_info"]["command"]
    assert "--spec-draft-n-max" in cmd and cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert meta["backend_info"]["peak_rss_bytes_batch"] > 0
    _, summary = verify(records)
    assert summary["totals"]["mismatch"] == 0 and summary["totals"]["match"] > 0
    assert (project.rendered_dir / "A__llamacpp__W3.txt").read_text().count("<tools>") >= 1


@pytest.mark.integration
def test_end_to_end_detects_mismatch(project, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_MISMATCH", "1")
    assert rs.main(project.sweep_args() + ["--workloads", "W1", "--repeats", "1"]) == 0
    records = [r for p in project.out_dir.glob("*.jsonl") if not p.name.startswith("_") for r in read_jsonl(p)]
    _, summary = verify(records)
    assert summary["totals"]["mismatch"] == 3


@pytest.mark.integration
def test_unsupported_ngram_mode_is_skipped(project):
    assert rs.main(project.sweep_args("ngram")) == 1
    skipped = read_jsonl(project.out_dir / "_skipped.jsonl")
    assert len(skipped) == 1 and "unsupported" in skipped[0]["reason"]
    assert not list(project.out_dir.glob("A__*.jsonl"))


def test_is_done_requires_matching_prompt_count(tmp_path):
    import json as _json

    from src.run_sweep import Batch, batch_paths, is_done

    b = Batch("A", "W1", "BASE", 0.0, 0)
    final, _, meta = batch_paths(tmp_path, b)
    assert not is_done(tmp_path, b, 80)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text("{}\n")
    meta.write_text(_json.dumps({"sweep": "phase0", "n_prompts": 5}))
    assert is_done(tmp_path, b)            # no expectation: existence is enough
    assert not is_done(tmp_path, b, 80)    # a 5-prompt smoke batch is not a full batch
    assert is_done(tmp_path, b, 5)
    assert not is_done(tmp_path, b, -1)    # workload not built yet
