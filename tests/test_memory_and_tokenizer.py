import os

from src.memory import PeakRSSSampler
from src.tokenizer_check import compare_vocabs


def test_peak_rss_sampler_on_self():
    s = PeakRSSSampler(os.getpid(), interval_s=0.01).start()
    try:
        _blob = bytearray(20 * 1024 * 1024)  # noqa: F841  touch some memory
        peak = s.reset()
        assert peak > 0
        assert s.overall_peak() >= peak
    finally:
        s.stop()


def test_compare_vocabs_identical_and_padded():
    v = [f"t{i}" for i in range(1000)]
    assert compare_vocabs(v, list(v))["compatible"]
    padded = v + [f"<pad{i}>" for i in range(100)]
    r = compare_vocabs(v, padded)
    assert r["compatible"] and r["size_diff"] == 100


def test_compare_vocabs_detects_mismatch():
    v = [f"t{i}" for i in range(1000)]
    other = list(v)
    other[500] = "zzz"
    r = compare_vocabs(v, other)
    assert not r["compatible"] and r["first_mismatches"][0]["id"] == 500
    assert not compare_vocabs(v, v + ["x"] * 200)["compatible"]  # size difference too large


def test_compare_vocabs_ignores_first_control_ids():
    v = [f"t{i}" for i in range(100)]
    other = ["<bos>"] + v[1:]
    assert compare_vocabs(v, other)["compatible"]
