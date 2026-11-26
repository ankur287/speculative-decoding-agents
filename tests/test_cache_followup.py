"""phase6_cache follow-up: runner options (cache_prompt, ordered, tag, out_dir) and its analysis."""
import json
from pathlib import Path

import pytest

from analysis import cache_followup as cf
from analysis.stats import load_raw
from src import run_sweep as rs
from src.backends import LlamaCppBackend
from src.common import read_jsonl
from src.configs import load_sweeps_file, parse_config_name
from tests.helpers import chat_prompt, make_record, write_jsonl
from tests.test_run_sweep import FakeBackend


class CacheFakeBackend(FakeBackend):
    supports_cache_prompt = True

    def __init__(self):
        super().__init__()
        self.cache_prompt = False


def _episode_prompts() -> list[dict]:
    # ids deliberately not in episode order
    spec = [("z-1", "ep_b", 1), ("a-9", "ep_b", 0), ("m-0", "ep_a", 2), ("b-3", "ep_a", 0), ("c-2", "ep_a", 1)]
    return [chat_prompt(pid, "W5", meta={"entry_id": ep, "step_index": st}) for pid, ep, st in spec]


# ------------------------------------------------------------------ config + planning
def test_sweep_yaml_cache_options(tmp_path: Path):
    p = tmp_path / "s.yaml"
    p.write_text("sweeps:\n  c:\n    workloads: [W5]\n    configs: [BASE]\n    cache_prompt: true\n"
                 "    ordered: true\n    tag: cache\n    out_dir: results/raw_cache\n  plain:\n"
                 "    configs: [BASE]\n")
    sweeps, _, _ = load_sweeps_file(p)
    c, plain = sweeps["c"], sweeps["plain"]
    assert (c.cache_prompt, c.ordered, c.tag, c.out_dir) == (True, True, "cache", "results/raw_cache")
    assert (plain.cache_prompt, plain.ordered, plain.tag, plain.out_dir) == (False, False, "", None)
    plan = rs.expand_plan(c)
    assert plan and all(b.batch_id.endswith("__cache") for b in plan)


def test_cache_sweep_requires_tag(tmp_path: Path):
    p = tmp_path / "s.yaml"
    p.write_text("sweeps:\n  c:\n    configs: [BASE]\n    cache_prompt: true\n")
    with pytest.raises(ValueError, match="tag"):
        load_sweeps_file(p)


def test_repo_phase6_sweep_is_distinct_from_phase2():
    sweeps, _, _ = load_sweeps_file(Path(__file__).resolve().parents[1] / "configs" / "sweeps.yaml")
    s6, s2 = sweeps["phase6_cache"], sweeps["phase2"]
    assert s6.cache_prompt and s6.ordered and s6.out_dir
    assert not s2.cache_prompt and not s2.ordered
    assert not {b.batch_id for b in rs.expand_plan(s6)} & {b.batch_id for b in rs.expand_plan(s2)}


def test_batch_id_with_and_without_tag():
    assert rs.Batch("A", "W5", "BASE", 0.0, 1).batch_id == "A__W5__BASE__t0p00__r1"
    assert rs.Batch("A", "W5", "BASE", 0.0, 1, "cache").batch_id == "A__W5__BASE__t0p00__r1__cache"


def test_episode_ordered_prompts():
    order = [p["id"] for p in rs.episode_ordered_prompts(_episode_prompts())]
    assert order == ["b-3", "c-2", "m-0", "a-9", "z-1"]
    with pytest.raises(ValueError, match="episode order"):
        rs.episode_ordered_prompts([chat_prompt("x")])


# ------------------------------------------------------------------ run_batch
def test_run_batch_cache_prompt_and_order(tmp_path: Path):
    prompts = _episode_prompts()
    batch = rs.Batch("A", "W5", "BASE", 0.0, 0, "cache")
    be = CacheFakeBackend()
    rs.run_batch(batch, prompts, be, parse_config_name("BASE"), tmp_path, seed=3, cache_prompt=True, ordered=True)
    final, _, meta_path = rs.batch_paths(tmp_path, batch)
    rows = read_jsonl(final)
    assert be.cache_prompt is True
    assert [r["prompt_id"] for r in rows] == ["b-3", "c-2", "m-0", "a-9", "z-1"]
    assert all(r["cache_prompt"] and r["ordered"] for r in rows)
    assert be.generated[0][0] == "z-1"  # warm-up on the last prompt, not the first measured step
    meta = json.loads(meta_path.read_text())
    assert meta["cache_prompt"] and meta["ordered"] and meta["tag"] == "cache"


def test_run_batch_default_is_uncached_and_shuffled(tmp_path: Path):
    batch = rs.Batch("A", "W5", "BASE", 0.0, 0)
    be = CacheFakeBackend()
    rs.run_batch(batch, _episode_prompts(), be, parse_config_name("BASE"), tmp_path, seed=3)
    rows = read_jsonl(rs.batch_paths(tmp_path, batch)[0])
    assert be.cache_prompt is False and not any(r["cache_prompt"] for r in rows)
    assert [r["prompt_id"] for r in rows] == [p["id"] for p in rs.shuffled_prompts(_episode_prompts(), 3, batch)]


def test_run_batch_cache_prompt_needs_backend_support(tmp_path: Path):
    with pytest.raises(ValueError, match="cache_prompt"):
        rs.run_batch(rs.Batch("A", "W5", "BASE", 0.0, 0, "c"), _episode_prompts(), FakeBackend(),
                     parse_config_name("BASE"), tmp_path, seed=3, cache_prompt=True)


def test_make_row_records_cache_n():
    from src.backends import PreparedPrompt

    rec = chat_prompt("p", "W5", meta={"entry_id": "e", "step_index": 0})
    row = rs.make_row(rs.Batch("A", "W5", "BASE", 0.0, 0, "cache"), parse_config_name("BASE"), rec,
                      PreparedPrompt("p", [1], 1, "h", "t"), {"timings": {"cache_n": 40, "prompt_n": 5}},
                      None, 0, 1, "now", {}, cache_prompt=True, ordered=True)
    assert row["server_cache_n"] == 40 and row["cache_prompt"] and row["ordered"]


def test_llamacpp_backend_sends_cache_prompt():
    from src.backends import PreparedPrompt

    class Client:
        def __init__(self):
            self.extra = "unset"

        def complete(self, prompt, n, t, seed, extra=None):
            self.extra = extra
            raise StopIteration  # stop before summarizing

    class Sampler:
        def reset(self):
            return 0

    be = LlamaCppBackend.__new__(LlamaCppBackend)
    be.client, be.sampler, be.cache_prompt = Client(), Sampler(), False
    pp = PreparedPrompt("p", [1, 2], 2, "h", "t")
    for flag, expected in ((False, None), (True, {"cache_prompt": True})):
        be.cache_prompt = flag
        with pytest.raises(StopIteration):
            be.generate(pp, 4, 0.0, 1)
        assert be.client.extra == expected
    assert LlamaCppBackend.supports_cache_prompt


def test_load_raw_skips_cached_records(tmp_path: Path):
    write_jsonl(tmp_path / "a.jsonl", [make_record(), make_record(prompt_id="p1", cache_prompt=True)])
    assert len(load_raw(tmp_path)) == 1
    assert len(load_raw(tmp_path, include_cached=True)) == 2


# ------------------------------------------------------------------ analysis
def _w5(config: str, pid: str, ep: str, step: int, lat: float, pre_ms: float, dec_ms: float, prompt_tokens: int,
        processed: int, rep: int = 0, cached: bool = False) -> dict:
    kind = "base" if config == "BASE" else "draft"
    return make_record(workload="W5", config=config, config_kind=kind, prompt_id=pid, episode_id=ep, step_index=step,
                       latency_s=lat, prompt_ms=pre_ms, predicted_ms=dec_ms, prompt_tokens=prompt_tokens,
                       server_prompt_n=processed, server_cache_n=prompt_tokens - processed, repeat=rep,
                       cache_prompt=cached)


def _synthetic() -> tuple[list[dict], list[dict]]:
    unc, cac = [], []
    for e in range(4):
        for s in range(3):
            pid, ep = f"w5-{e}-{s}", f"ep{e}"
            # uncached: prefill 3 s, decode 1 s (BASE) / 0.5 s (DRAFT-4) + 0.4 s draft prefill
            unc += [_w5("BASE", pid, ep, s, 4.0, 3000, 1000, 3000, 3000),
                    _w5("DRAFT-4", pid, ep, s, 3.9, 3400, 500, 3000, 3000)]
            processed = 3000 if s == 0 else 100
            pre = 3.0 if s == 0 else 0.1
            cac += [_w5("BASE", pid, ep, s, pre + 1.0, pre * 1000, 1000, 3000, processed, cached=True),
                    _w5("DRAFT-4", pid, ep, s, pre * 1.1 + 0.5, pre * 1100, 500, 3000, processed, cached=True)]
    return unc, cac


def test_cache_hit_table():
    _, cac = _synthetic()
    rows = {(r["config"], r["steps"]): r for r in cf.cache_hit_table(cac)}
    assert rows[("BASE", "first step")]["hit_rate_pooled"] == 0
    assert rows[("BASE", "later steps")]["hit_rate_pooled"] == pytest.approx(1 - 100 / 3000)
    assert rows[("BASE", "all steps")]["hit_rate_pooled"] == pytest.approx(1 - (4 * 3000 + 8 * 100) / (12 * 3000))
    assert rows[("BASE", "all steps")]["n_requests"] == 12


def test_compare_cached_vs_uncached(tmp_path: Path):
    unc, cac = _synthetic()
    res = cf.compare(unc, cac, "DRAFT-4", n_boot=50)
    assert res["uncached"]["step"]["step_speedup"] == pytest.approx(4.0 / 3.9)
    exp_cached = (4 * 4.0 + 8 * 1.1) / (4 * 3.8 + 8 * 0.61)
    assert res["cached"]["step"]["step_speedup"] == pytest.approx(exp_cached)
    assert res["cached"]["episodes"]["episode_speedup"] == pytest.approx(exp_cached)
    assert res["cached"]["time_split"]["decode_speedup"] == pytest.approx(2.0)
    assert res["cached"]["time_split"]["base_prefill_share"] < res["uncached"]["time_split"]["base_prefill_share"]
    assert res["uncached"]["prefill_check"]["config_over_base_prefill"] == pytest.approx(3400 / 3000)
    eff = res["cache_effect"]["BASE cached vs BASE uncached"]
    assert eff["speedup"] == pytest.approx(48.0 / (4 * 4.0 + 8 * 1.1)) and eff["n_steps"] == 12
    assert len(res["per_episode"]) == 4 and res["per_episode"][0]["n_steps"] == 3
    assert res["per_episode"][0]["cached_speedup"] == pytest.approx((4.0 + 2 * 1.1) / (3.8 + 2 * 0.61))


def test_main_writes_tables_summary_and_figure(tmp_path: Path):
    unc, cac = _synthetic()
    write_jsonl(tmp_path / "raw" / "u.jsonl", unc)
    write_jsonl(tmp_path / "raw_cache" / "c.jsonl", cac)
    summary = tmp_path / "SUMMARY.md"
    summary.write_text("# Results summary\n\nbody\n")
    args = ["--raw-dir", str(tmp_path / "raw"), "--cache-dir", str(tmp_path / "raw_cache"),
            "--tables-dir", str(tmp_path / "tables"), "--fig-dir", str(tmp_path / "fig"),
            "--summary", str(summary), "--n-boot", "50"]
    assert cf.main(args) == 0
    assert cf.main(args) == 0  # idempotent: section replaced, not duplicated
    text = summary.read_text()
    assert text.startswith("# Results summary") and text.count(cf.SUMMARY_START) == 1
    assert "Follow-up: prompt cache" in text
    assert (tmp_path / "tables" / "cache_followup.json").exists()
    assert (tmp_path / "tables" / "cache_hits.csv").exists()
    assert (tmp_path / "fig" / "fig9_prompt_cache.png").exists()
    # the cached records must not leak into the main loader
    assert all(not r.get("cache_prompt") for r in load_raw(tmp_path / "raw_cache"))
