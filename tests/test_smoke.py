import json

import pytest

from src import smoke_test
from tests.helpers import draft_record, make_record, write_jsonl


def _records(**draft_kw):
    recs = []
    for wl in ("W1", "W3"):
        for i in range(5):
            pid = f"{wl}-{i}"
            recs.append(make_record(workload=wl, prompt_id=pid, latency_s=1.0))
            recs.append(draft_record(4, 0.8, 3, 4, workload=wl, prompt_id=pid, **draft_kw))
    return recs


def test_phase0_passes():
    res = smoke_test.check_phase0(_records())
    assert res["passed"] and res["draft_stats_captured"] and res["outputs_match"] and res["latency_recorded"]
    assert res["n_draft_records"] == 10 and res["draft_n_total"] == 40 and res["acceptance_pooled"] == 0.75
    assert res["median_latency_s_by_config"] == {"BASE": 1.0, "DRAFT-4": 0.8}


def test_phase0_fails_without_draft_stats():
    res = smoke_test.check_phase0(_records(draft_n=None, draft_n_accepted=None, acceptance_rate=None))
    assert not res["draft_stats_captured"] and not res["passed"]


def test_phase0_fails_when_nothing_was_drafted():
    res = smoke_test.check_phase0(_records(draft_n=0, draft_n_accepted=0, acceptance_rate=None))
    assert not res["draft_stats_captured"]


def test_phase0_fails_on_mismatch():
    recs = _records()
    recs[1]["output_tokens"] = [9, 9, 9]
    res = smoke_test.check_phase0(recs)
    assert not res["outputs_match"] and res["n_not_matching"] == 1
    assert res["not_matching"][0]["status"] == "mismatch"


def test_phase0_fails_on_missing_latency_or_errors():
    recs = _records()
    recs[0]["latency_s"] = None
    assert not smoke_test.check_phase0(recs)["latency_recorded"]
    recs = _records()
    recs.append(make_record(prompt_id="zz", error="ClientError: x"))
    res = smoke_test.check_phase0(recs)
    assert res["n_errors"] == 1 and not res["passed"]


def test_load_phase0_filters_by_sweep(tmp_path):
    write_jsonl(tmp_path / "A__W1__BASE__t0p00__r0.jsonl", [make_record()])
    (tmp_path / "A__W1__BASE__t0p00__r0.meta.json").write_text(json.dumps({"sweep": "phase0"}))
    write_jsonl(tmp_path / "A__W1__BASE__t0p00__r1.jsonl", [make_record(repeat=1)])
    (tmp_path / "A__W1__BASE__t0p00__r1.meta.json").write_text(json.dumps({"sweep": "phase2"}))
    assert len(smoke_test.load_phase0(tmp_path)) == 1


@pytest.mark.integration
def test_smoke_main_against_fake_server(project):
    import yaml

    sweeps = yaml.safe_load(project.sweeps_yaml.read_text())
    sweeps["sweeps"]["phase0"] = {"pairs": ["A"], "workloads": {"W1": 3, "W3": 2}, "configs": ["BASE", "DRAFT-4"],
                                  "repeats": 1}
    project.sweeps_yaml.write_text(yaml.safe_dump(sweeps))
    args = project.sweep_args()
    rest = args[args.index("--pairs-config"):]
    rest = [a for i, a in enumerate(rest) if not (a == "--out-dir" or (i > 0 and rest[i - 1] == "--out-dir"))]
    rc = smoke_test.main(["--run", "--raw-dir", str(project.out_dir), *rest])
    assert rc == 0
