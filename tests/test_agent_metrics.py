import json
import sys

import pytest

from analysis import agent_metrics as am
from analysis import plots, stats
from src import common
from tests.helpers import draft_record, make_record, write_jsonl


# ------------------------------------------------------------- time split
def _split_records():
    recs = []
    for i in range(4):
        pid = f"p{i}"
        # BASE: 1 s prefill + 2 s decode; DRAFT-4: 1.2 s prefill + 1 s decode (decode 2x)
        recs.append(make_record(prompt_id=pid, prompt_ms=1000.0, predicted_ms=2000.0, latency_s=3.0))
        recs.append(draft_record(4, 2.2, 3, 4, prompt_id=pid, prompt_ms=1200.0, predicted_ms=1000.0))
    return recs


def test_time_split_dilution_and_amdahl():
    rows = am.time_split_table(_split_records(), n_boot=100)
    d = [r for r in rows if r["config"] == "DRAFT-4"][0]
    assert d["decode_speedup"] == pytest.approx(2.0)
    assert d["e2e_speedup"] == pytest.approx(3.0 / 2.2)
    assert d["base_prefill_share"] == pytest.approx(1 / 3)
    assert d["amdahl_predicted_e2e"] == pytest.approx(3.0 / (1.2 + 1.0))
    assert d["prefill_ratio"] == pytest.approx(1 / 1.2)
    assert d["other_s_mean"] == pytest.approx(0.0)
    base = [r for r in rows if r["config"] == "BASE"][0]
    assert base["e2e_speedup"] == 1.0


def test_time_split_skips_records_without_timings():
    assert am.time_split_table([make_record(), draft_record(4, 1.0, 1, 2)]) == []


# ---------------------------------------------------------------- episodes
def _episode_records():
    recs = []
    for ep, n_steps in (("e1", 3), ("e2", 2)):
        for s in range(n_steps):
            pid = f"{ep}-s{s}"
            recs.append(make_record(workload="W5", prompt_id=pid, episode_id=ep, latency_s=2.0))
            recs.append(draft_record(4, 1.0 if ep == "e1" else 4.0, 1, 2, workload="W5", prompt_id=pid,
                                     episode_id=ep))
    return recs


def test_episode_table():
    rows = am.episode_table(_episode_records(), n_boot=100)
    assert len(rows) == 1
    r = rows[0]
    assert r["n_episodes"] == 2
    # e1: 6 s -> 3 s, e2: 4 s -> 8 s; ratio of mean totals (5 / 5.5)
    assert r["episode_speedup"] == pytest.approx(5.0 / 5.5)
    assert r["share_episodes_faster"] == pytest.approx(0.5)
    assert r["steps_per_episode_mean"] == pytest.approx(2.5)


def test_episode_table_drops_incomplete_episodes():
    recs = [r for r in _episode_records() if not (r["config"] == "DRAFT-4" and r["prompt_id"] == "e2-s1")]
    r = am.episode_table(recs, n_boot=50)[0]
    assert r["n_episodes"] == 1 and r["episode_speedup"] == pytest.approx(2.0)


# ------------------------------------------------------------ token labels
def test_char_labels_tool_call():
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}\n</tool_call>'
    labs = am.char_labels(text)
    lab = lambda sub: set(labs[text.index(sub):text.index(sub) + len(sub)])  # noqa: E731
    assert lab("<tool_call>") == {am.OUTSIDE}
    assert lab("get_weather") == {am.NAME}
    assert lab("Paris") == {am.VALUE}
    assert lab("3") == {am.VALUE}
    assert lab('"city"') == {am.STRUCTURE}
    assert lab('"arguments"') == {am.STRUCTURE}
    assert labs[text.index("{")] == am.STRUCTURE


def test_char_labels_escapes_and_malformed():
    text = '{"a": "x\\"y", "b": [1, true]'  # unterminated
    labs = am.char_labels(text)
    i = text.index('x\\"y')
    assert set(labs[i:i + 4]) == {am.VALUE}
    assert labs[text.index("true")] == am.VALUE
    assert am.char_labels("") == []
    assert set(am.char_labels("plain prose")) == {am.OUTSIDE}


def test_token_labels_majority():
    toks = ['{"', 'name', '":', ' "', 'f', '",', ' "arguments', '":', ' {"x', '":', ' 42', '}}']
    labs = am.token_labels(toks)
    assert labs[1] == am.STRUCTURE  # key text
    assert labs[4] == am.NAME
    assert labs[10] == am.VALUE
    assert len(labs) == len(toks)


def test_token_class_table():
    toks = ['{"', 'name', '":', ' "', 'f', '",', ' "arguments', '":', ' {"x', '":', ' 42', '}}']
    fd = [True, True, True, True, False, True, True, True, True, True, False, True]
    recs = [make_record(workload="W3", backend="mlx", config="MLX-DRAFT-4", config_kind="mlx_draft",
                        from_draft=fd, token_texts=toks),
            make_record(workload="W1", backend="mlx", config="MLX-DRAFT-4", config_kind="mlx_draft",
                        from_draft=[True, False], token_texts=["a", "b"]),
            make_record(workload="W3", from_draft=[True], token_texts=["a", "b"])]  # length mismatch: ignored
    rows = am.token_class_table(recs, n_boot=50)
    by = {(r["workload"], r["token_class"]): r for r in rows}
    assert by[("W3", am.VALUE)]["draft_share_pooled"] == 0.0
    assert by[("W3", am.NAME)]["draft_share_pooled"] == 0.0
    assert by[("W3", am.STRUCTURE)]["draft_share_pooled"] == 1.0
    assert by[("W1", "chat text")]["n_tokens"] == 2


# ---------------------------------------------------- stats / plots wiring
def test_stats_main_writes_agent_tables(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / "a.jsonl", _split_records() + _episode_records())
    out = tmp_path / "results"
    assert stats.main(["--raw-dir", str(raw), "--results-dir", str(out), "--n-boot", "50"]) == 0
    for name in ("time_split.csv", "episodes.csv", "token_classes.csv"):
        assert (out / "tables" / name).exists()
    s = (out / "SUMMARY.md").read_text()
    assert "prefill share" in s and "episode speedup" in s


def test_stats_main_splits_by_machine(tmp_path):
    raw = tmp_path / "raw"
    a = [dict(r, machine="Box A") for r in _split_records()]
    b = [dict(r, machine="Box B", latency_s=r["latency_s"] * 2) for r in _split_records()]
    write_jsonl(raw / "a.jsonl", a + b)
    out = tmp_path / "results"
    assert stats.main(["--raw-dir", str(raw), "--results-dir", str(out), "--n-boot", "50"]) == 0
    assert (out / "by_machine" / "box-a" / "SUMMARY.md").exists()
    assert (out / "by_machine" / "box-b" / "SUMMARY.md").exists()
    assert "Box A" in (out / "by_machine" / "box-a" / "SUMMARY.md").read_text()
    assert (out / "tables" / "machines.csv").exists()


def test_plots_new_figures(tmp_path):
    recs = _split_records()
    split = am.time_split_table(recs, n_boot=50)
    assert plots.plot_time_split(split, "DRAFT-4", tmp_path)
    ep = am.episode_table(_episode_records(), n_boot=50)
    assert plots.plot_episodes(ep, tmp_path)
    assert plots.plot_time_split(split, "DRAFT-99", tmp_path) == []
    assert plots.plot_episodes([], tmp_path) == []
    assert plots.plot_token_classes([], tmp_path) == []


# ------------------------------------------------------ host / machine info
def test_machine_label_env_override(monkeypatch):
    monkeypatch.setenv("SPEC_MACHINE", "  my box ")
    assert common.machine_label() == "my box"


def test_machine_label_from_info(monkeypatch):
    monkeypatch.delenv("SPEC_MACHINE", raising=False)
    assert common.machine_label({"cpu_brand": "Apple M5 Pro", "mem_bytes": 48 * 2**30,
                                 "gpu": "integrated (unified memory)"}) == "Apple M5 Pro 48GB"
    assert common.machine_label({"cpu_brand": "AMD Ryzen", "mem_bytes": 64 * 2**30,
                                 "gpu": "NVIDIA GeForce RTX 4090, 24564 MiB, 550.1"}) == "NVIDIA GeForce RTX 4090 64GB"
    assert common.machine_label({}) == "unknown"


def test_host_info_and_thermal_never_raise(monkeypatch):
    info = common.host_info()
    assert "platform" in info and "python" in info
    snap = common.thermal_snapshot()
    assert "captured_at" in snap


def test_linux_host_info_and_thermal(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    files = {"/proc/cpuinfo": "model name\t: Test CPU 9000\n", "/proc/meminfo": "MemTotal:       16384 kB\n"}
    monkeypatch.setattr(common, "_read_text", lambda p: files.get(p))
    monkeypatch.setattr(common, "run_cmd", lambda cmd, timeout=30.0, cwd=None: None)
    info = common.host_info()
    assert info["cpu_brand"] == "Test CPU 9000" and info["mem_bytes"] == 16384 * 1024 and info["gpu"] is None
    zone = tmp_path / "thermal_zone0"
    zone.mkdir()
    (zone / "temp").write_text("45000\n")
    (zone / "type").write_text("x86_pkg_temp\n")
    real_path = common.Path
    monkeypatch.setattr(common, "Path", lambda p: tmp_path if p == "/sys/class/thermal" else real_path(p))
    monkeypatch.setattr(common, "_read_text", lambda p: real_path(p).read_text() if real_path(p).exists() else None)
    snap = common.thermal_snapshot()
    assert snap["zones_c"] == {"x86_pkg_temp": 45.0}


def test_keep_awake_unknown_platform(monkeypatch):
    from src import run_sweep

    monkeypatch.setattr(sys, "platform", "sunos5")
    assert run_sweep.start_keep_awake() is None


def test_make_row_carries_machine_and_episode():
    from src.configs import parse_config_name
    from src.run_sweep import Batch, make_row

    b = Batch("A", "W5", "BASE", 0.0, 0)
    rec = {"id": "w5-x-s001", "max_new_tokens": 8, "meta": {"entry_id": "multi_turn_base_3", "step_index": 1,
                                                             "context_tokens": 900}}
    row = make_row(b, parse_config_name("BASE"), rec, None, {}, None, 0, 1, "t", {}, machine="M")
    assert row["machine"] == "M" and row["episode_id"] == "multi_turn_base_3" and row["step_index"] == 1
    json.dumps(row)
