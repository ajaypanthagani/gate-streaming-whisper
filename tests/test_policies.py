"""End-to-end: policies + simulator + metrics on synthetic audio with the oracle."""

import numpy as np
import pytest

from sasr.asr import OracleRecognizer
from sasr.data import synthetic_stream
from sasr.metrics import word_errors, word_latencies
from sasr.policies import make_policy
from sasr.simulator import ComputeModel, simulate

ZERO = ComputeModel.parse("zero")


def run(policy, stream, compute=ZERO):
    res = simulate(stream.audio, policy, OracleRecognizer(stream.words), compute=compute)
    err = word_errors(stream.text, res.text)
    lat = word_latencies(stream.words, [(e.text, e.emit_time) for e in res.emitted])
    return res, err, lat


@pytest.fixture(scope="module")
def stream():
    return synthetic_stream(seed=7, n_words=100)


def test_fixed_chunk_errs_at_boundaries_and_overlap_fixes_it(stream):
    _, err_plain, _ = run(make_policy("fixed", chunk_s=1.0), stream)
    _, err_ctx, _ = run(make_policy("fixed", chunk_s=1.0, left_ctx_s=1.0), stream)
    assert err_plain.wer > 0.05
    assert err_ctx.wer < err_plain.wer


def test_fixed_chunk_latency_bounded_by_chunk(stream):
    _, _, lat = run(make_policy("fixed", chunk_s=1.0), stream)
    assert len(lat) > 0
    assert lat.min() >= -1e-6 and lat.max() <= 1.0 + 0.02 + 1e-6


def test_lookahead_adds_its_length_to_latency(stream):
    _, _, base = run(make_policy("fixed", chunk_s=2.0), stream)
    _, _, ahead = run(make_policy("fixed", chunk_s=2.0, right_ctx_s=0.5), stream)
    assert np.mean(ahead) == pytest.approx(np.mean(base) + 0.5, abs=0.15)


def test_vad_cuts_in_pauses_so_oracle_is_perfect(stream):
    _, err, lat = run(make_policy("vad", min_silence_s=0.3, max_segment_s=30.0), stream)
    assert err.wer == 0
    assert lat.min() > 0.3  # must wait for the pause to be long enough


def test_vad_min_energy_force_cut_beats_hard_cut(stream):
    kw = dict(min_silence_s=0.3, max_segment_s=1.5, search_s=1.0)
    _, hard, _ = run(make_policy("vad", force_cut="hard", **kw), stream)
    _, smart, _ = run(make_policy("vad", force_cut="min_energy", **kw), stream)
    assert smart.wer < hard.wer


def test_local_agreement_recovers_full_transcript(stream):
    _, err, lat = run(make_policy("local_agreement", min_chunk_s=1.0, n=2), stream)
    assert err.wer == 0
    assert np.mean(lat) > 0.5


class JitteryOracle(OracleRecognizer):
    """Oracle whose word timestamps move by up to ±jitter on every decode,
    like Whisper's. Words near a window end get their end time stretched."""

    def __init__(self, words, jitter=0.2, seed=0):
        super().__init__(words)
        self.jitter, self.rng = jitter, np.random.default_rng(seed)

    def transcribe(self, audio, *, start_time=0.0, prompt=None):
        dur = len(audio) / self.sr
        out = []
        for w in super().transcribe(audio, start_time=start_time, prompt=prompt):
            s, e = w.start + self.rng.uniform(-self.jitter, self.jitter), w.end + self.rng.uniform(0, self.jitter)
            if dur - w.end < 0.5:
                e = dur  # stretched to the window end
            out.append(type(w)(w.text, max(0.0, s), max(e, s + 0.01)))
        return out


def test_local_agreement_survives_timestamp_jitter(stream):
    res = simulate(stream.audio, make_policy("local_agreement", min_chunk_s=1.0, n=2),
                   JitteryOracle(stream.words), compute=ZERO)
    assert word_errors(stream.text, res.text).wer == 0


def test_prefix_match_len():
    from sasr.policies import _prefix_match_len
    assert _prefix_match_len(["the"], "the cat sat on the mat".split()) == 1
    assert _prefix_match_len(["a", "b", "c"], ["a", "b", "c", "d"]) == 3
    assert _prefix_match_len(["x", "a", "b"], ["a", "b", "new"]) == 2    # tail word before buffer
    assert _prefix_match_len(["a", "b", "c"], ["a", "b", "k", "new"]) == 2  # tie: keep "k"
    # same tie, but "k" lies in already-committed audio: it is a re-decoding of "c"
    assert _prefix_match_len(["a", "b", "c"], ["a", "b", "k", "new"], consumed=lambda j: j <= 2) == 3
    assert _prefix_match_len([], ["a"]) == 0


def test_slow_engine_builds_a_queue(stream):
    fast = ComputeModel.parse("linear:0.0,0.1")
    slow = ComputeModel.parse("linear:0.0,0.9")
    p = dict(chunk_s=1.0, left_ctx_s=1.0)
    _, _, lat_fast = run(make_policy("fixed", **p), stream, fast)
    res, _, lat_slow = run(make_policy("fixed", **p), stream, slow)
    assert np.mean(lat_slow) > np.mean(lat_fast) + 0.5
    assert res.compute_s / res.duration_s > 1.0  # 2 s decoded per 1 s chunk at RTF 0.9


def test_every_policy_commits_each_word_once(stream):
    for name, kw in [("fixed", dict(chunk_s=0.7, left_ctx_s=0.5)), ("vad", {}),
                     ("local_agreement", dict(min_chunk_s=0.5, n=3))]:
        res, _, _ = run(make_policy(name, **kw), stream)
        times = [e.emit_time for e in res.emitted]
        assert times == sorted(times)
        texts = [e.text for e in res.emitted if e.text != "<cut>"]
        assert len(texts) == len(set(texts)), name


# pause_agreement --------------------------------------------------------------

def test_pause_agreement_recovers_full_transcript(stream):
    _, err, _ = run(make_policy("pause_agreement", min_chunk_s=1.0, n=2, pause_s=0.3), stream)
    assert err.wer == 0


def test_pause_agreement_without_shortcuts_is_local_agreement(stream):
    la, _, lat_la = run(make_policy("local_agreement", min_chunk_s=1.0, n=2), stream)
    pa, _, lat_pa = run(make_policy("pause_agreement", min_chunk_s=1.0, n=2, pause_s=float("inf"),
                                    skip_silence=False, min_speech_s=0.0, conf=None, dedup="tail5"), stream)
    assert pa.text == la.text and pa.n_decodes == la.n_decodes
    assert np.allclose(lat_pa, lat_la)


def test_pause_commits_cut_compute_and_latency(stream):
    la, _, lat_la = run(make_policy("local_agreement", min_chunk_s=1.0, n=2), stream)
    pa, _, lat_pa = run(make_policy("pause_agreement", min_chunk_s=1.0, n=2, pause_s=0.3), stream)
    assert pa.decoded_audio_s < 0.6 * la.decoded_audio_s    # short buffers
    assert np.mean(lat_pa) < np.mean(lat_la)


def test_confidence_commit_lowers_latency_but_not_for_cut_words(stream):
    # Pauses off: the synthetic stream pauses so often that pause commits would win anyway.
    # The edge guard must be shorter than min_chunk_s, or a word is old enough for a
    # confidence commit only at the decode where agreement commits it too.
    kw = dict(min_chunk_s=1.0, n=2, pause_s=float("inf"))
    base, _, lat0 = run(make_policy("pause_agreement", **kw), stream)
    fast, err, lat1 = run(make_policy("pause_agreement", conf=0.9, conf_edge_s=0.3, **kw), stream)
    assert np.mean(lat1) < np.mean(lat0)
    assert err.wer == 0          # the oracle gives mangled edge words prob 0.3: never committed early
    # without the edge guard a cut word that looked confident would get through
    class Overconfident(OracleRecognizer):
        def transcribe(self, audio, **kw):
            return [type(w)(w.text, w.start, w.end, 1.0) for w in super().transcribe(audio, **kw)]
    res = simulate(stream.audio, make_policy("pause_agreement", conf=0.9, conf_edge_s=0.0, **kw),
                   Overconfident(stream.words), compute=ZERO)
    assert word_errors(stream.text, res.text).wer > 0


def test_pause_agreement_commits_each_word_once(stream):
    for kw in [dict(min_chunk_s=0.5, n=3), dict(min_chunk_s=0.5, conf=0.5), dict(pause_s=0.2, skip_silence=False)]:
        res, _, _ = run(make_policy("pause_agreement", **kw), stream)
        times = [e.emit_time for e in res.emitted]
        assert times == sorted(times)
        texts = [e.text for e in res.emitted if e.text != "<cut>"]
        assert len(texts) == len(set(texts)), kw


@pytest.fixture(scope="module")
def repetitive_stream(stream):
    """Same audio and timings, but words drawn from an 8-word vocabulary: new
    words often match recently committed ones, which is what broke
    de-duplication after pauses."""
    import dataclasses
    from sasr.asr import Word
    vocab = ["a", "the", "beauty", "rich", "and", "of", "to", "in"]
    rng = np.random.default_rng(0)
    words = [Word(vocab[rng.integers(len(vocab))], w.start, w.end) for w in stream.words]
    return dataclasses.replace(stream, words=words, text=" ".join(w.text for w in words))


@pytest.mark.parametrize("keep_s", [0.0, 2.0])
def test_pause_agreement_keeps_new_words_that_repeat_old_ones(repetitive_stream, keep_s):
    _, err, _ = run(make_policy("pause_agreement", min_chunk_s=1.0, pause_s=0.2, keep_s=keep_s),
                    repetitive_stream)
    assert err.dele == 0 and err.wer == 0


def test_new_part_ignores_words_before_a_fresh_buffer():
    from sasr.asr import Word
    p = make_policy("pause_agreement")
    p.reset(16000)
    p.committed = [Word("rich", 0.0, 0.3), Word("and", 0.3, 0.5), Word("luxuriant", 0.5, 1.0), Word("beauty", 1.0, 1.4)]
    hyp = [Word("a", 1.7, 1.8), Word("beauty", 1.8, 2.2), Word("that's", 2.2, 2.5)]
    p.buf_start = 1.5                       # restarted after the pause: nothing committed inside
    assert [w.text for w in p._new_part(hyp)] == ["a", "beauty", "that's"]
    p.buf_start = 0.25                      # audio context kept: the re-decoded words are dropped
    redecoded = [Word("and", 0.3, 0.5), Word("luxuriant", 0.5, 1.0), Word("beauty", 1.0, 1.4)] + hyp
    assert [w.text for w in p._new_part(redecoded)] == ["a", "beauty", "that's"]


class SilenceHallucinator(OracleRecognizer):
    """Oracle that, like Whisper, invents a phrase for a window with no words in it."""

    def transcribe(self, audio, *, start_time=0.0, prompt=None):
        words = super().transcribe(audio, start_time=start_time, prompt=prompt)
        real = [w for w in words if w.text != self.cut_token]
        return words if real else words + [type(words[0] if words else self.words[0])("thanks", 0.0, 0.2)]


def test_speech_guard_stops_decoding_near_silence(stream):
    def ins(min_speech_s):
        # silence skip off, so the guard alone decides whether near-silent buffers are decoded
        res = simulate(stream.audio, make_policy("pause_agreement", min_chunk_s=0.5, pause_s=0.2,
                                                 skip_silence=False, min_speech_s=min_speech_s),
                       SilenceHallucinator(stream.words), compute=ZERO)
        return res.text.split().count("thanks"), res.n_decodes
    (bad, n_bad), (good, n_good) = ins(0.0), ins(0.3)
    assert bad > 0 and good < bad and n_good <= n_bad


# ---------------------------------------------------------------- gap_agreement

GAP_KW = dict(gap_s=0.06, use_prompt=False)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gap_agreement_recovers_full_transcript(seed):
    st = synthetic_stream(seed=seed, n_words=100)
    for kw in [dict(conf=None), dict(conf=0.5), dict(conf=0.5, trim_keep_s=1.0)]:
        pol = make_policy("gap_agreement", **GAP_KW, **kw)
        res, err, lat = run(pol, st)
        assert err.wer == 0, kw
        assert len(res.emitted) == len(st.words)          # each word committed once
        assert pol.n_gap_decodes > 5 * pol.n_wait_decodes  # decodes come from gaps


def test_gap_decodes_make_single_decode_commits_safe():
    """Committing every word before the gap from one decode (conf=0) is exact
    when the decode really ends in a gap, and commits cut words when it does
    not: the timing, not the commit rule, carries the accuracy."""
    st = synthetic_stream(seed=5, n_words=100)
    _, good, _ = run(make_policy("gap_agreement", conf=0.0, **GAP_KW), st)
    assert good.wer == 0

    class Mistimed(make_policy("gap_agreement").__class__):
        def _feed(self, audio):          # report "gaps" in the middle of words
            super()._feed(audio)
            self.gap_start = None
            t = len(audio) / self.sr
            mids = [w.mid for w in st.words if t - 0.25 < w.mid + 0.06 <= t]
            if mids:
                self.gap_start = mids[-1]

    _, bad, _ = run(Mistimed(conf=0.0, **GAP_KW), st)
    assert bad.wer > 0.03


def test_gap_commits_cut_latency_and_trim_cuts_compute():
    st = synthetic_stream(seed=6, n_words=100)
    _, _, lat_agree = run(make_policy("gap_agreement", conf=None, **GAP_KW), st)
    res_conf, _, lat_conf = run(make_policy("gap_agreement", conf=0.5, **GAP_KW), st)
    res_trim, err_trim, _ = run(make_policy("gap_agreement", conf=0.5, trim_keep_s=1.0, **GAP_KW), st)
    _, _, lat_la = run(make_policy("local_agreement", min_chunk_s=1.0, use_prompt=False), st)
    assert np.mean(lat_conf) < 0.5 * np.mean(lat_agree)
    assert np.mean(lat_conf) < 0.5 * np.mean(lat_la)
    assert res_trim.decoded_audio_s < 0.5 * res_conf.decoded_audio_s and err_trim.wer == 0


def test_gap_agreement_falls_back_to_waiting_without_gaps():
    """Continuous speech with no gaps: decodes every max_wait_s, by agreement."""
    from sasr.asr import Word
    rng = np.random.default_rng(0)
    sr, dur = 16000, 12.0
    t = np.arange(int(dur * sr)) / sr
    env = 0.575 + 0.425 * np.sin(2 * np.pi * t / 0.25)     # syllable-like dips, none 150 ms long
    audio = (rng.standard_normal(len(t)) * 0.1 * env).astype(np.float32)
    words = [Word(f"w{i}", 0.5 + 0.4 * i, 0.5 + 0.4 * (i + 1)) for i in range(int((dur - 1) / 0.4))]
    pol = make_policy("gap_agreement", gap_s=0.15, max_wait_s=2.0, conf=0.5, use_prompt=False)
    res = simulate(audio, pol, OracleRecognizer(words), compute=ZERO)
    assert pol.n_gap_decodes == 0 and pol.n_wait_decodes >= 4
    assert word_errors(" ".join(w.text for w in words), res.text).wer == 0


@pytest.mark.parametrize("seed", [1, 2])
def test_gap_with_edge_commits_is_exact_and_faster_when_gaps_are_rare(seed):
    st = synthetic_stream(seed=seed, n_words=100)
    kw = dict(gap_s=0.3, max_wait_s=1.0, conf=0.5, use_prompt=False)   # 0.3 s: only sentence pauses count
    res_g, err_g, lat_g = run(make_policy("gap_agreement", **kw), st)
    res_e, err_e, lat_e = run(make_policy("gap_agreement", edge_s=0.3, **kw), st)
    assert err_g.wer == 0 and err_e.wer == 0
    assert len(res_e.emitted) == len(st.words)
    assert np.mean(lat_e) < np.mean(lat_g) - 0.2
    assert res_e.n_decodes == res_g.n_decodes          # same decodes, only commits differ


def test_edge_commits_skip_low_confidence_cut_words():
    st = synthetic_stream(seed=4, n_words=100)
    pol = make_policy("gap_agreement", gap_s=0.3, max_wait_s=1.0, conf=0.5, edge_s=0.0, use_prompt=False)
    _, err, _ = run(pol, st)
    assert err.wer == 0        # cut words come back with p=0.3 < conf even at the very edge


def test_gap_timing_can_be_switched_off_for_a_control():
    st = synthetic_stream(seed=3, n_words=100)
    pol = make_policy("gap_agreement", use_gaps=False, max_wait_s=2.0, conf=0.5, edge_s=0.5,
                      max_buffer_s=5.0, use_prompt=False)
    res, err, lat = run(pol, st)
    assert pol.n_gap_decodes == 0 and pol.n_wait_decodes >= 0.8 * st.duration_s / 2.0 - 2
    assert err.wer == 0 and len(res.emitted) == len(st.words)
    on = make_policy("gap_agreement", max_wait_s=2.0, conf=0.5, edge_s=0.5, gap_s=0.3, use_prompt=False)
    run(on, st)
    assert on.n_gap_decodes > 0


def test_gate_is_the_chosen_gap_agreement_setting():
    st = synthetic_stream(seed=8, n_words=100)
    chosen = dict(gap_s=0.15, max_wait_s=3.0, conf=0.5, edge_s=0.5, trim_keep_s=2.0, use_prompt=False)
    a, err, _ = run(make_policy("gate"), st)
    b, _, _ = run(make_policy("gap_agreement", **chosen), st)
    assert [(e.text, e.emit_time) for e in a.emitted] == [(e.text, e.emit_time) for e in b.emitted]
    assert err.wer == 0
