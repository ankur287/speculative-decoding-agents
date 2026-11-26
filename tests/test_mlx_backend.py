"""MLX backend tests with fake mlx / mlx_lm modules (no Apple GPU needed)."""
import sys
import types
from dataclasses import dataclass

import pytest

from src.configs import ModelRef, PairConfig, parse_config_name
from src.mlx_backend import MLXBackend, consume_mlx_stream
from src.server import UnsupportedConfig


@dataclass
class Resp:
    text: str
    token: int
    from_draft: bool = False
    finish_reason: str | None = None
    generation_tps: float = 50.0
    prompt_tps: float = 400.0
    prompt_tokens: int = 10
    peak_memory: float = 1.5


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.1
        return self.t


def test_consume_stream_eos_final_excluded():
    rs = [Resp("a", 1), Resp("b", 2, True), Resp("c", 3, True), Resp("d", 4), Resp("", 99, finish_reason="stop")]
    out = consume_mlx_stream(rs, 0.0, max_tokens=10, clock=Clock())
    assert out["output_tokens"] == [1, 2, 3, 4]
    assert out["output_text"] == "abcd"
    assert out["draft_n_accepted"] == 2 and out["draft_n"] is None and out["acceptance_rate"] is None
    assert out["mean_accepted_len"] == pytest.approx(1.0)  # 2 accepted / 2 target steps
    assert out["ttft_s"] == pytest.approx(0.1)
    assert out["stop_type"] == "stop" and out["peak_rss_bytes"] == int(1.5e9)


def test_consume_stream_length_final_token_counted_once():
    # newer mlx_lm: the max_tokens-th token arrives only in the final response
    new = [Resp("a", 1), Resp("b", 2), Resp("c", 3, finish_reason="length")]
    assert consume_mlx_stream(new, 0.0, max_tokens=3, clock=Clock())["output_tokens"] == [1, 2, 3]
    # older mlx_lm: all tokens yielded, final repeats the last one
    old = [Resp("a", 1), Resp("b", 2), Resp("c", 3), Resp("", 3, finish_reason="length")]
    assert consume_mlx_stream(old, 0.0, max_tokens=3, clock=Clock())["output_tokens"] == [1, 2, 3]


class FakeTokenizer:
    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kw):
        assert tokenize is False
        return "|".join(m["content"] for m in messages) + ("|tools" if tools else "") + \
            ("|nothink" if kw.get("enable_thinking") is False else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


@pytest.fixture
def fake_mlx(monkeypatch):
    calls = {}
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.__version__ = "0.0-fake"
    core.random = types.SimpleNamespace(seed=lambda s: calls.setdefault("seed", s))
    core.reset_peak_memory = lambda: calls.setdefault("reset", True)
    core.clear_cache = lambda: calls.setdefault("cleared", True)
    mlx.core = core
    lm = types.ModuleType("mlx_lm")
    lm.__version__ = "0.0-fake"
    lm.load = lambda path: (f"model:{path}", FakeTokenizer())

    def stream_generate(model, tokenizer, prompt, max_tokens, sampler=None, draft_model=None, num_draft_tokens=None):
        calls["gen"] = dict(model=model, prompt=prompt, max_tokens=max_tokens, draft=draft_model, k=num_draft_tokens)
        yield Resp("x", 5)
        yield Resp("y", 6, from_draft=draft_model is not None)
        yield Resp("", 0, finish_reason="stop")

    lm.stream_generate = stream_generate
    su = types.ModuleType("mlx_lm.sample_utils")
    su.make_sampler = lambda temp: ("sampler", temp)
    lm.sample_utils = su
    for name, mod in {"mlx": mlx, "mlx.core": core, "mlx_lm": lm, "mlx_lm.sample_utils": su}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


PAIR = PairConfig(name="A", target=ModelRef(path="t.gguf"), mlx_target=ModelRef(repo="org/target"),
                  mlx_draft=ModelRef(repo="org/draft"), chat_template_kwargs={"enable_thinking": False})


def _resolver(ref):
    return ref.repo, {"repo": ref.repo}


def test_mlx_backend_draft_run(fake_mlx):
    be = MLXBackend(PAIR, parse_config_name("MLX-DRAFT-4"), model_resolver=_resolver)
    be.start()
    assert be.is_alive() and be.info["version"]["mlx_lm"] == "0.0-fake"
    p = be.prepare({"id": "w1-1", "messages": [{"role": "user", "content": "hi"}], "tools": [{"x": 1}]})
    assert p.rendered_text == "hi|tools|nothink" and p.n_prompt_tokens == len(p.rendered_text)
    out = be.generate(p, 16, 0.0, 123)
    assert fake_mlx["gen"]["draft"] == "model:org/draft" and fake_mlx["gen"]["k"] == 4
    assert fake_mlx["seed"] == 123 and fake_mlx["reset"]
    assert out["output_tokens"] == [5, 6] and out["draft_n_accepted"] == 1
    be.stop()
    assert not be.is_alive() and fake_mlx["cleared"]


def test_mlx_backend_base_has_no_draft(fake_mlx):
    be = MLXBackend(PAIR, parse_config_name("MLX-BASE"), model_resolver=_resolver)
    be.start()
    out = be.generate(be.prepare({"id": "x", "messages": [{"role": "user", "content": "q"}]}), 8, 0.0, 1)
    assert fake_mlx["gen"]["draft"] is None and out["draft_n_accepted"] == 0


def test_mlx_backend_rejects_missing_models():
    bare = PairConfig(name="B", target=ModelRef(path="t.gguf"))
    with pytest.raises(UnsupportedConfig):
        MLXBackend(bare, parse_config_name("MLX-BASE"))
    with pytest.raises(ValueError):
        MLXBackend(PAIR, parse_config_name("DRAFT-4"))


def test_consume_stream_records_token_provenance():
    rs = [Resp("{", 1), Resp('"a"', 2, True), Resp(":", 3, True), Resp("", 99, finish_reason="stop")]
    out = consume_mlx_stream(rs, 0.0, max_tokens=10, clock=Clock())
    assert out["from_draft"] == [False, True, True]
    assert out["token_texts"] == ["{", '"a"', ":"]
    assert out["prompt_ms"] == pytest.approx(1000 * 10 / 400.0)
    assert out["predicted_ms"] == pytest.approx(1000 * 3 / 50.0)
