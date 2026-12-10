import numpy as np
import pytest

from sasr.asr import Word
from sasr.metrics import basic_normalize, edit_ops, latency_stats, word_errors, word_latencies


def _naive_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


def test_edit_ops_matches_naive_distance():
    rng = np.random.default_rng(0)
    vocab = list("abcde")
    for _ in range(200):
        a = list(rng.choice(vocab, rng.integers(0, 12)))
        b = list(rng.choice(vocab, rng.integers(0, 12)))
        ops = edit_ops(a, b)
        assert sum(op != "C" for op, _, _ in ops) == _naive_distance(a, b)
        assert [a[i] for op, i, _ in ops if i is not None] == a
        assert [b[j] for op, _, j in ops if j is not None] == b


def test_word_errors_counts():
    c = word_errors("the cat sat on the mat", "the cat sat on mat")
    assert (c.sub, c.dele, c.ins, c.ref) == (0, 1, 0, 6)
    c = word_errors("the cat sat", "the big cat sat down")
    assert (c.sub, c.dele, c.ins) == (0, 0, 2)
    c = word_errors("the cat sat", "a cat sat")
    assert (c.sub, c.dele, c.ins) == (1, 0, 0)
    assert c.wer == pytest.approx(1 / 3)


def test_normalize():
    assert basic_normalize("Hello, World! It's 'quoted' twenty-one.") == "hello world it's quoted twenty one"


def test_word_latencies_only_correct_words():
    ref = [Word("a", 0.0, 0.5), Word("b", 0.5, 1.0), Word("c", 1.0, 1.5)]
    emitted = [("A", 1.0), ("x", 2.0), ("c.", 2.5)]
    lat = word_latencies(ref, emitted)
    assert np.allclose(lat, [0.5, 1.0])


def test_latency_stats_empty():
    assert np.isnan(latency_stats(np.zeros(0))["lat_mean"])
