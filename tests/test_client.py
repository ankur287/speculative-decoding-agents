import json

import pytest

from src.client import (
    ClientError,
    LlamaClient,
    StreamResult,
    consume_stream,
    iter_sse_data,
    summarize_completion,
)
from src.server import LlamaServer


def sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}".encode()


class FakeClock:
    def __init__(self, times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


def test_iter_sse_skips_comments_and_blank_lines():
    lines = [b"", b": keep-alive", b"event: message", sse({"content": "a"}), b"data: [DONE]", sse({"content": "x"})]
    assert [o["content"] for o in iter_sse_data(lines)] == ["a"]


def test_iter_sse_raises_on_server_error_and_bad_json():
    with pytest.raises(ClientError, match="server error"):
        list(iter_sse_data([sse({"error": {"message": "boom"}})]))
    with pytest.raises(ClientError, match="bad stream line"):
        list(iter_sse_data([b"data: {not json"]))


def test_consume_stream_tokens_ttft_latency():
    lines = [
        sse({"content": "", "stop": False}),  # empty keep-alive chunk does not set TTFT
        sse({"content": "Hel", "tokens": [10], "stop": False}),
        sse({"content": "lo", "tokens": [11, 12], "stop": False}),
        sse({"content": "", "stop": True, "timings": {"predicted_n": 3}}),
    ]
    clock = FakeClock([100.1, 100.2, 100.5, 101.0])
    sr = consume_stream(lines, t0=100.0, clock=clock)
    assert sr.content == "Hello"
    assert sr.tokens == [10, 11, 12]
    assert sr.ttft_s == pytest.approx(0.2)
    assert sr.latency_s == pytest.approx(1.0)
    assert sr.n_chunks == 4


def test_consume_stream_final_with_full_content_and_tokens_is_not_duplicated():
    lines = [sse({"content": "ab", "tokens": [1], "stop": False}),
             sse({"content": "abcd", "tokens": [1, 2], "stop": True})]
    sr = consume_stream(lines, 0.0, FakeClock([1.0, 2.0]))
    assert sr.content == "abcd" and sr.tokens == [1, 2]


def test_consume_stream_without_tokens_returns_none():
    sr = consume_stream([sse({"content": "x"}), sse({"stop": True})], 0.0, FakeClock([1, 2]))
    assert sr.tokens is None and sr.content == "x"


def test_consume_stream_requires_final():
    with pytest.raises(ClientError, match="without a final"):
        consume_stream([sse({"content": "x"})], 0.0, FakeClock([1]))


def test_summarize_completion_with_draft_stats():
    sr = StreamResult("hi", [1, 2, 3, 4, 5], {"stop": True, "stop_type": "eos", "timings": {
        "prompt_n": 7, "prompt_ms": 20.0, "predicted_n": 5, "predicted_ms": 250.0,
        "draft_n": 8, "draft_n_accepted": 6}}, ttft_s=0.1, latency_s=0.5, n_chunks=6)
    s = summarize_completion(sr)
    assert s["acceptance_rate"] == pytest.approx(0.75)
    assert s["gen_tokens_per_s"] == pytest.approx(20.0)
    assert s["client_decode_tokens_per_s"] == pytest.approx(4 / 0.4)
    assert s["n_output_tokens"] == 5 and s["stop_type"] == "eos"
    assert s["server_prompt_n"] == 7 and s["mean_accepted_len"] is None


def test_summarize_completion_without_speculation():
    sr = StreamResult("x", None, {"stop": True, "stopped_limit": True, "timings": {"predicted_n": 4,
                                                                                   "predicted_ms": 100}},
                      ttft_s=None, latency_s=0.3, n_chunks=2)
    s = summarize_completion(sr)
    assert s["draft_n"] is None and s["acceptance_rate"] is None
    assert s["n_output_tokens"] == 4 and s["stop_type"] == "limit"
    zero = summarize_completion(StreamResult("", [], {"stop": True, "timings": {"draft_n": 0,
                                                                                 "draft_n_accepted": 0}},
                                             None, 0.1, 1))
    assert zero["acceptance_rate"] is None


@pytest.mark.integration
def test_client_against_fake_server(fake_binary, free_port, tmp_path):
    cmd = [*fake_binary, "-m", "t.gguf", "-md", "d.gguf", "--spec-draft-n-max", "4", "--port", str(free_port)]
    with LlamaServer(cmd, "127.0.0.1", free_port, tmp_path / "s.log", health_timeout_s=20) as srv:
        c = LlamaClient(srv.base_url, timeout_s=10)
        assert c.health()
        rendered = c.render([{"role": "user", "content": "hi"}],
                            tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
        assert rendered.startswith("<|user|>hi") and "<tools>" in rendered
        toks = c.tokenize(rendered)
        assert len(toks) == len(rendered)
        sr = c.complete(toks, max_new_tokens=4)
        assert sr.tokens is not None and len(sr.tokens) == 4
        assert sr.content == "".join(f"<{t}>" for t in sr.tokens)
        s = summarize_completion(sr)
        assert s["draft_n"] == 8 and s["draft_n_accepted"] == 4 and s["acceptance_rate"] == 0.5
        assert s["latency_s"] > 0 and s["ttft_s"] is not None and s["ttft_s"] <= s["latency_s"]
        again = c.complete(toks, max_new_tokens=4)
        assert again.tokens == sr.tokens  # deterministic
        chat = c.chat([{"role": "user", "content": "x"}], [{"type": "function", "function": {"name": "ls"}}], 16)
        assert chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"
