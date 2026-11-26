from pathlib import Path

import pytest

from src.common import ROOT
from src.configs import (
    load_pairs_file,
    load_sweeps_file,
    parse_config_name,
)


@pytest.mark.parametrize("name,kind,k,spec_type,backend", [
    ("BASE", "base", None, None, "llamacpp"),
    ("DRAFT-4", "draft", 4, None, "llamacpp"),
    ("DRAFT-16", "draft", 16, None, "llamacpp"),
    ("NGRAM-simple", "ngram", None, "ngram-simple", "llamacpp"),
    ("NGRAM-ngram-mod", "ngram", None, "ngram-mod", "llamacpp"),
    ("DRAFT-8+NGRAM-mod", "draft+ngram", 8, "ngram-mod", "llamacpp"),
    ("MLX-BASE", "mlx_base", None, None, "mlx"),
    ("MLX-DRAFT-2", "mlx_draft", 2, None, "mlx"),
])
def test_parse_config_name(name, kind, k, spec_type, backend):
    s = parse_config_name(name)
    assert (s.kind, s.k, s.spec_type, s.backend) == (kind, k, spec_type, backend)


def test_baseline_names():
    assert parse_config_name("DRAFT-4").baseline_name == "BASE"
    assert parse_config_name("MLX-DRAFT-4").baseline_name == "MLX-BASE"
    assert parse_config_name("BASE").is_baseline and parse_config_name("MLX-BASE").is_baseline
    assert not parse_config_name("DRAFT-4").is_baseline


@pytest.mark.parametrize("bad", ["draft-4", "DRAFT-", "DRAFT-0", "FOO", "NGRAM-", "MLX-DRAFT-x"])
def test_parse_config_name_rejects(bad):
    with pytest.raises(ValueError):
        parse_config_name(bad)


def test_declared_config_overrides_parsing():
    declared = {"DRAFT-4-pmin0": {"kind": "draft", "k": 4, "extra_args": ["--draft-p-min", "0"]}}
    s = parse_config_name("DRAFT-4-pmin0", declared)
    assert s.kind == "draft" and s.k == 4 and s.extra_args == ("--draft-p-min", "0")
    with pytest.raises(ValueError):
        parse_config_name("X", {"X": {"kind": "nonsense"}})


def test_repo_configs_load_and_all_sweep_configs_parse():
    pairs, settings = load_pairs_file(ROOT / "configs" / "pairs.yaml")
    assert {"A", "B", "C"} <= set(pairs)
    assert pairs["A"].draft is not None and pairs["A"].mlx_target is not None
    assert settings.n_gpu_layers == 99
    sweeps, declared, defaults = load_sweeps_file(ROOT / "configs" / "sweeps.yaml")
    assert {"phase0", "phase2", "phase3", "phase4", "phase5"} <= set(sweeps)
    assert sweeps["phase0"].workloads == {"W1": 5, "W3": 5}
    assert sweeps["phase2"].configs == ["BASE", "DRAFT-2", "DRAFT-4", "DRAFT-8", "DRAFT-16"]
    assert sweeps["phase2"].repeats == 3
    assert sweeps["phase2_sampled"].temperatures == [0.7]
    for sw in sweeps.values():
        for c in sw.configs:
            if not c.startswith("@"):
                parse_config_name(c, declared)


def test_binary_string_is_split(tmp_path: Path):
    p = tmp_path / "pairs.yaml"
    p.write_text("llamacpp:\n  binary: /opt/llama/llama-server --foo\npairs:\n  A:\n    target: {path: x.gguf}\n")
    _, settings = load_pairs_file(p)
    assert settings.binary == ["/opt/llama/llama-server", "--foo"]


def test_unknown_workload_rejected(tmp_path: Path):
    p = tmp_path / "s.yaml"
    p.write_text("sweeps:\n  x:\n    workloads: [W9]\n    configs: [BASE]\n")
    with pytest.raises(ValueError):
        load_sweeps_file(p)
