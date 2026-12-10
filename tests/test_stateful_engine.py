"""The simulator's path for stateful engines (SimulStreaming): word pieces
that continue the previous word are merged, and the merged word is emitted
when its last piece arrives."""
import numpy as np

from sasr.asr import Word
from sasr.policies import SimulStreaming
from sasr.simulator import CONTINUES, ComputeModel, simulate


class FakeEngine:
    chunk_s = 0.04

    def __init__(self):
        self.calls = 0

    def reset(self, seed=0):
        self.calls = 0

    def feed(self, chunk, final):
        self.calls += 1
        out = {10: [Word("Mr", 0.1, 0.3), Word(CONTINUES + ".", 0.3, 0.35), Word("Quil", 0.4, 0.6)],
               20: [Word(CONTINUES + "ter", 0.6, 0.8), Word("is", 0.9, 1.0)]}.get(self.calls, [])
        return out, 0.01 if out else 0.0, 1 if out else 0, 1.0 if out else 0.0


def test_pieces_merge_and_take_last_emit_time():
    audio = np.zeros(16000 * 2, dtype=np.float32)
    res = simulate(audio, SimulStreaming(), FakeEngine(), compute=ComputeModel("measured"))
    assert [e.text for e in res.emitted] == ["Mr.", "Quilter", "is"]
    quilter, is_ = res.emitted[1], res.emitted[2]
    assert quilter.emit_time == is_.emit_time          # completed by the second output
    assert res.emitted[0].emit_time < quilter.emit_time
    assert res.n_decodes == 2


class LatePunctEngine(FakeEngine):
    """'Mr' in one update, its '.' in the next: the word was already shown."""

    def feed(self, chunk, final):
        self.calls += 1
        out = {10: [Word("Mr", 0.1, 0.3)], 20: [Word(CONTINUES + ".", 0.3, 0.35), Word("Quil", 0.4, 0.6)],
               30: [Word(CONTINUES + "'s", 0.6, 0.7)]}.get(self.calls, [])
        return out, 0.01 if out else 0.0, 1 if out else 0, 1.0 if out else 0.0


def test_punctuation_piece_keeps_emit_time_but_text_piece_moves_it():
    audio = np.zeros(16000 * 2, dtype=np.float32)
    res = simulate(audio, SimulStreaming(), LatePunctEngine(), compute=ComputeModel("measured"))
    assert [e.text for e in res.emitted] == ["Mr.", "Quil's"]
    mr, quil = res.emitted
    assert mr.emit_time < quil.emit_time           # '.' did not delay 'Mr'
    first_quil = quil.start                        # sanity: pieces merged
    assert first_quil == 0.4 and quil.end == 0.7
