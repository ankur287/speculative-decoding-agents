import numpy as np

from analysis import plots
from tests.helpers import draft_record, make_record, write_jsonl


def _raw(tmp_path):
    rng = np.random.default_rng(0)
    recs = []
    for wl in ("W1", "W3", "W5"):
        for i in range(8):
            pid = f"{wl}-{i}"
            ctx = 500 + 300 * i
            for rep in (0, 1):
                recs.append(make_record(workload=wl, prompt_id=pid, repeat=rep, latency_s=2.0, context_tokens=ctx))
                for k in (2, 4, 8):
                    drafted = 10 * k
                    accepted = int(drafted * rng.uniform(0.2, 0.9))
                    recs.append(draft_record(k, 2.0 / (0.6 + accepted / drafted), accepted, drafted, workload=wl,
                                             prompt_id=pid, repeat=rep, context_tokens=ctx))
                if wl == "W5":
                    for mode in ("simple", "mod"):
                        recs.append(make_record(workload=wl, prompt_id=pid, repeat=rep, config=f"NGRAM-{mode}",
                                                config_kind="ngram", spec_type=f"ngram-{mode}",
                                                latency_s=2.0 / (1 + i / 10), draft_n=50, draft_n_accepted=25,
                                                acceptance_rate=0.5, context_tokens=ctx))
    raw = tmp_path / "raw"
    write_jsonl(raw / "x.jsonl", recs)
    return raw


def test_make_all_writes_png_and_svg(tmp_path):
    out = tmp_path / "figs"
    paths = plots.make_all(_raw(tmp_path), out, n_boot=100)
    names = {p.name for p in paths}
    for fig in ("fig1_acceptance_by_workload", "fig2_verdict", "fig3_break_even", "fig4_k_sweep",
                "fig5_context_payoff"):
        assert f"{fig}.png" in names and f"{fig}.svg" in names, fig
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_plots_skip_when_no_data(tmp_path):
    assert plots.plot_acceptance_by_workload([], 4, tmp_path) == []
    assert plots.plot_verdict([], "DRAFT-4", tmp_path) == []
    assert plots.plot_break_even([], None, tmp_path) == []
    assert plots.plot_k_sweep([], tmp_path) == []
    assert plots.plot_context_payoff([], tmp_path) == []
    assert plots.main(["--raw-dir", str(tmp_path / "none"), "--out-dir", str(tmp_path / "f")]) == 1


def test_workload_colors_are_distinct():
    assert len(set(plots.WORKLOAD_COLORS.values())) == 5
