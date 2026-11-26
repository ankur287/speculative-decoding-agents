from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from src.server import find_free_port
from tests.helpers import SAMPLE_TOOL, chat_prompt, write_jsonl

FAKE_SERVER = Path(__file__).parent / "fake_llama_server.py"


@pytest.fixture
def fake_binary() -> list[str]:
    return [sys.executable, str(FAKE_SERVER)]


@pytest.fixture
def free_port() -> int:
    return find_free_port()


@pytest.fixture(autouse=True)
def _clean_fake_env(monkeypatch):
    for k in ("FAKE_LLAMA_HELP", "FAKE_LLAMA_MISMATCH", "FAKE_LLAMA_FAIL_START", "FAKE_LLAMA_STARTUP_DELAY",
              "FAKE_LLAMA_TOKEN_DELAY", "FAKE_LLAMA_LOG_LINE"):
        monkeypatch.delenv(k, raising=False)


@dataclass
class Project:
    root: Path
    pairs_yaml: Path
    sweeps_yaml: Path
    data_dir: Path
    out_dir: Path
    log_dir: Path
    rendered_dir: Path

    def sweep_args(self, sweep: str = "t") -> list[str]:
        return ["--sweep", sweep, "--pairs-config", str(self.pairs_yaml), "--sweeps-config", str(self.sweeps_yaml),
                "--data-dir", str(self.data_dir), "--out-dir", str(self.out_dir), "--log-dir", str(self.log_dir),
                "--rendered-dir", str(self.rendered_dir), "--no-caffeinate"]


@pytest.fixture
def project(tmp_path: Path, fake_binary: list[str], free_port: int) -> Project:
    models = tmp_path / "models"
    models.mkdir()
    (models / "target.gguf").write_bytes(b"GGUF-target")
    (models / "draft.gguf").write_bytes(b"GGUF-draft")
    pairs = {
        "llamacpp": {"binary": fake_binary, "host": "127.0.0.1", "port": free_port, "ctx_size": 4096,
                     "n_gpu_layers": 99, "health_timeout_s": 30, "request_timeout_s": 30},
        "pairs": {"A": {"target": {"path": str(models / "target.gguf")},
                        "draft": {"path": str(models / "draft.gguf")}}},
    }
    sweeps = {
        "defaults": {"repeats": 1, "seed": 7, "temperatures": [0.0]},
        "sweeps": {
            "t": {"pairs": ["A"], "workloads": {"W1": 3, "W3": 2}, "configs": ["BASE", "DRAFT-4"], "repeats": 2},
            "ngram": {"pairs": ["A"], "workloads": {"W1": 2}, "configs": ["NGRAM-bogus"], "repeats": 1},
        },
    }
    pairs_yaml, sweeps_yaml = tmp_path / "pairs.yaml", tmp_path / "sweeps.yaml"
    pairs_yaml.write_text(yaml.safe_dump(pairs))
    sweeps_yaml.write_text(yaml.safe_dump(sweeps))
    data = tmp_path / "data"
    write_jsonl(data / "w1.jsonl", [chat_prompt(f"w1-{i:03d}", "W1", f"question number {i}") for i in range(4)])
    write_jsonl(data / "w3.jsonl", [chat_prompt(f"w3-{i:03d}", "W3", f"weather in city {i}?", tools=[SAMPLE_TOOL])
                                    for i in range(2)])
    return Project(tmp_path, pairs_yaml, sweeps_yaml, data, tmp_path / "raw", tmp_path / "logs",
                   tmp_path / "rendered")
