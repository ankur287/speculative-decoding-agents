import json
import math

import numpy as np
import pytest

from analysis import stats as st
from tests.helpers import draft_record, make_record, write_jsonl


def test_bootstrap_ratio_ci():
    point, lo, hi = st.bootstrap_ratio_ci([2.0, 2.2, 1.8, 2.0], [1.0, 1.1, 0.9, 1.0], n_boot=500, seed=1)
    assert point == pytest.approx(2.0)
    assert lo <= point <= hi
    assert st.bootstrap_ratio_ci([2.0, 2.2, 1.8, 2.0], [1.0, 1.1, 0.9, 1.0], n_boot=500, seed=1) == (point, lo, hi)
    assert st.bootstrap_ratio_ci([2.0], [1.0]) == (2.0, None, None)
    assert st.bootstrap_ratio_ci([], []) == (None, None, None)


def test_bootstrap_mean_ci():
    m, lo, hi = st.bootstrap_mean_ci([0.5, 0.6, 0.7], n_boot=300)
    assert m == pytest.approx(0.6) and lo <= m <= hi


def _dataset():
    """BASE 2.0s on 4 prompts; DRAFT-4 1.0s (2x) on W3, 2.5s (0.8x) on W1. Two repeats."""
    recs = []
    for rep in (0, 1):
        for wl, cfg_lat, acc in (("W1", 2.5, (1, 4)), ("W3", 1.0, (3, 4))):
            for i in range(4):
                pid = f"{wl}-{i}"
                recs.append(make_record(workload=wl, prompt_id=pid, repeat=rep, latency_s=2.0,
                                        n_output_tokens=20 if i < 2 else 200, gen_tokens_per_s=20.0 + rep))
                recs.append(draft_record(4, cfg_lat, acc[0], acc[1], workload=wl, prompt_id=pid, repeat=rep,
                                         n_output_tokens=20 if i < 2 else 200, gen_tokens_per_s=30.0))
    return recs


def test_speedup_table():
    rows = st.speedup_table(_dataset(), n_boot=200)
    by = {r["workload"]: r for r in rows}
    assert set(by) == {"W1", "W3"}
    assert by["W3"]["speedup"] == pytest.approx(2.0)
    assert by["W1"]["speedup"] == pytest.approx(0.8)
    assert by["W3"]["acceptance_pooled"] == pytest.approx(0.75)
    assert by["W3"]["n_prompts"] == 4 and by["W3"]["n_requests"] == 8
    assert by["W1"]["config"] == "DRAFT-4" and by["W1"]["k"] == 4
    assert "results/raw/x.jsonl" in by["W1"]["sources"]


def test_speedup_ignores_errors_and_missing_baseline():
    recs = [draft_record(4, 1.0, 1, 2, prompt_id="p"), make_record(prompt_id="p", error="x")]
    assert st.speedup_table(recs) == []


def test_acceptance_table():
    rows = st.acceptance_table(_dataset(), n_boot=200)
    by = {r["workload"]: r for r in rows}
    assert by["W1"]["acceptance_mean"] == pytest.approx(0.25)
    assert by["W3"]["acceptance_pooled"] == pytest.approx(0.75)
    assert by["W3"]["n_prompts"] == 4


def test_request_points():
    pts = st.request_points(_dataset())
    assert len(pts) == 16
    w3 = [p for p in pts if p["workload"] == "W3"]
    assert all(p["speedup"] == pytest.approx(2.0) and p["acceptance"] == 0.75 for p in w3)


def test_fit_break_even_linear_and_loglinear():
    x = np.linspace(0.1, 0.9, 50)
    y = 0.5 + 1.0 * x  # crosses 1.0 at 0.5
    f = st.fit_break_even(x, y, "linear", n_boot=200)
    assert f["break_even"] == pytest.approx(0.5)
    assert f["in_range"] and f["slope"] == pytest.approx(1.0) and f["r2"] == pytest.approx(1.0)
    assert f["ci_lo"] == pytest.approx(0.5) and f["ci_hi"] == pytest.approx(0.5)
    y2 = np.exp(-0.6 + 1.0 * x)  # log crosses 0 at 0.6
    g = st.fit_break_even(x, y2, "loglinear", n_boot=100)
    assert g["break_even"] == pytest.approx(0.6)


def test_fit_break_even_degenerate():
    assert st.fit_break_even([0.5, 0.5, 0.5], [1, 2, 3])["break_even"] is None
    assert st.fit_break_even([0.1, 0.2], [1, 2])["n"] == 2
    always_slow = st.fit_break_even([0.1, 0.5, 0.9], [0.5, 0.6, 0.7])
    assert always_slow["break_even"] is not None and not always_slow["in_range"]
    with pytest.raises(ValueError):
        st.fit_break_even([0.1, 0.2, 0.3], [1, 1, 1], method="cubic")


def test_break_even_report_noisy_data():
    rng = np.random.default_rng(0)
    pts = []
    for i in range(300):
        a = rng.uniform(0, 1)
        k = [2, 4, 8][i % 3]
        pts.append({"pair": "A", "backend": "llamacpp", "temperature": 0.0, "config_kind": "draft", "k": k,
                    "acceptance": a, "speedup": 0.6 + 0.8 * a + rng.normal(0, 0.05), "_source": "s"})
    rep = st.break_even_report(pts, n_boot=200)["A"]
    o = rep["overall"]
    assert o["break_even"] == pytest.approx(0.5, abs=0.05)
    assert o["ci_lo"] <= o["break_even"] <= o["ci_hi"] and o["ci_hi"] - o["ci_lo"] < 0.1
    assert o["in_range"]
    assert set(rep["by_k"]) == {"2", "4", "8"}


def test_best_k_values():
    rows = [{"pair": "A", "backend": "llamacpp", "config_kind": "draft", "temperature": 0.0, "k": k, "speedup": s}
            for k, s in [(2, 1.1), (4, 1.5), (8, 1.3), (16, 0.7)]]
    rows += [{"pair": "A", "backend": "llamacpp", "config_kind": "draft", "temperature": 0.0, "k": 4, "speedup": 0.9}]
    rows += [{"pair": "B", "backend": "llamacpp", "config_kind": "draft", "temperature": 0.0, "k": 16, "speedup": 9}]
    # k=4 geometric mean of 1.5 and 0.9 = 1.16 < 1.3 (k=8)
    assert st.best_k_values(rows, n=2) == [8, 4]
    assert st.best_k_values(rows, pair="B", n=2) == [16]


def test_bucket_table():
    rows = st.bucket_table(_dataset(), n_boot=100)
    w3 = {r["bucket"]: r for r in rows if r["workload"] == "W3"}
    assert set(w3) == {"<32", "128-255"}
    assert w3["<32"]["n_prompts"] == 2 and w3["<32"]["speedup"] == pytest.approx(2.0)
    assert st.bucket_of(0) == "<32" and st.bucket_of(32) == "32-127" and st.bucket_of(10_000) == "256+"


def test_drift_table():
    rows = st.drift_table(_dataset(), threshold=0.04)
    base_w1 = [r for r in rows if r["config"] == "BASE" and r["workload"] == "W1"][0]
    assert base_w1["rel_spread"] == pytest.approx(1 / 20.5)
    assert base_w1["flagged"]
    draft_w1 = [r for r in rows if r["config"] == "DRAFT-4" and r["workload"] == "W1"][0]
    assert draft_w1["rel_spread"] == 0 and not draft_w1["flagged"]


def test_main_writes_tables_and_summary(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / "A__W1.jsonl", _dataset())
    out = tmp_path / "results"
    assert st.main(["--raw-dir", str(raw), "--results-dir", str(out), "--n-boot", "100"]) == 0
    for name in ("speedup.csv", "acceptance.csv", "request_points.csv", "speedup_by_length.csv", "drift.csv",
                 "break_even.json", "verify_summary.json"):
        assert (out / "tables" / name).exists(), name
    summary = (out / "SUMMARY.md").read_text()
    assert "speedup.csv" in summary and "break_even.json" in summary
    assert "2.000x" in summary and "0.800x" in summary
    be = json.loads((out / "tables" / "break_even.json").read_text())
    assert "A" in be
    assert st.main(["--raw-dir", str(tmp_path / "none"), "--results-dir", str(out)]) == 1


def test_fmt():
    assert st.fmt(None) == "n/a" and st.fmt(math.nan) == "n/a" and st.fmt(1.23456, 2) == "1.23"
