"""Does GATE's gap cue survive noise?  (robustness check of gap_cut_online.py)

Same window test as gap_cut_online.py: decode 4 s windows that end (a) at a
random time, (b) where GATE's online GapDetector would schedule a gap decode
(gap start + 150 ms), and count how often the last hypothesis word is one of the
last two reference words before the window end. Here the audio is corrupted
with synthetic noise before both the detector and Whisper see it.

Streams: the first 120 s stream of each of the 40 test-clean speakers, so the
bootstrap can resample speakers (the original test used 20 streams from only
4 speakers). Nothing is tuned here; this is a diagnostic.

Noise (no download; all made from data already on disk):
  white          Gaussian, flat spectrum, stationary
  speech-shaped  Gaussian shaped to the long-term spectrum of dev-clean speech
  babble         8 dev-clean talkers summed at equal level (speaker-disjoint
                 from test-clean); speech-like and non-stationary
SNR is set on the power of the whole stream (pauses included) at 20, 10, 5 dB.
One noise draw per (stream, type), scaled for each SNR, so SNRs are paired.
Random window ends are the same in every condition, so they are paired too.

Echo (room reverberation, also synthetic): the speech is convolved with an
impulse response made of a unit direct path plus Gaussian noise under an
exponential decay that falls 60 dB in RT60 = 0.3 s or 0.6 s (Polack's model),
with the tail scaled to a direct-to-reverberant ratio of 0 dB, a moderate
far-field value. The result is rescaled to the clean stream's power. Reference
word times are unchanged because the direct path has no delay. Echo is run
alone and with 8-talker babble at 10 dB SNR added afterwards (babble is not
itself reverberated). One impulse response per (stream, RT60), shared by the
echo-only and echo+babble conditions.

Detector stats compare each condition's gaps with the clean gaps of the same
stream (match within 100 ms): "kept" = share of clean gaps still found,
"new" = share of gaps with no clean counterpart (cuts the clean signal did not
suggest, e.g. inside a word).

    uv run --no-sync python scripts/explore/gap_cut_noise.py          # run + report
    uv run --no-sync python scripts/explore/gap_cut_noise.py --report # report only

Rows go to results/gap-cut-noise.jsonl, written per finished condition, so an
interrupted run resumes at the next condition.
"""
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from sasr.data import build_streams, list_utterances, load_alignments, load_audio
from sasr.metrics import get_normalizer
from sasr.vad import GapDetector

SR, WIN, G, PER_STREAM = 16000, 4.0, 0.15, 15
NOISES = ("white", "speech-shaped", "babble")
SNRS = (20, 10, 5)
RT60S = (0.3, 0.6)
DRR_DB = 0.0
N_TALKERS = 8
MATCH_S = 0.10
N_BOOT = 10_000
OUT = Path("results/gap-cut-noise.jsonl")
# (noise, snr, rt60); babble+echo sits next to babble so its noise cache is reused
CONDS = ([(None, None, None)] + [(nz, snr, None) for nz in NOISES for snr in SNRS]
         + [("babble", 10, rt) for rt in RT60S] + [(None, None, rt) for rt in RT60S])


def cond_name(noise, snr, rt60=None):
    parts = ([f"echo{rt60:.1f}s"] if rt60 else []) + ([f"{noise}@{snr}dB"] if noise else [])
    return "+".join(parts) or "clean"


# ----------------------------------------------------------------------------- data
def first_stream_per_speaker():
    utts = list_utterances(Path("data"), "test-clean")
    first_chap, keep = {}, []
    for u in utts:
        if u.chapter == first_chap.setdefault(u.speaker, u.chapter):
            keep.append(u)
    ali = load_alignments(Path("data/alignments/test-clean.json"))
    out = {}
    for st in build_streams(keep, ali, max_stream_s=120):
        out.setdefault(st.id.split("-")[0], st)
    return [out[k] for k in sorted(out)]


def dev_by_speaker():
    by = defaultdict(list)
    for u in list_utterances(Path("data"), "dev-clean"):
        by[u.speaker].append(u)
    return dict(by)


# ----------------------------------------------------------------------------- noise
def ltass(by_spk, nfft=512):
    """Long-term average power spectrum of dev-clean speech (rfft bins)."""
    win = np.hanning(nfft)
    acc, n = np.zeros(nfft // 2 + 1), 0
    for spk in sorted(by_spk):
        for u in by_spk[spk][:4]:
            a = load_audio(u.path).astype(np.float64)
            fr = np.lib.stride_tricks.sliding_window_view(a, nfft)[::nfft // 2] * win
            acc += (np.abs(np.fft.rfft(fr, axis=1)) ** 2).sum(0)
            n += len(fr)
    return acc / n


def white(n, rng):
    return rng.standard_normal(n)


def speech_shaped(n, rng, psd):
    X = np.fft.rfft(rng.standard_normal(n))
    gain = np.sqrt(np.interp(np.linspace(0, 1, len(X)), np.linspace(0, 1, len(psd)), psd))
    return np.fft.irfft(X * gain, n)


def babble(n, rng, by_spk):
    out = np.zeros(n)
    for spk in rng.choice(sorted(by_spk), N_TALKERS, replace=False):
        utts, parts, have = by_spk[spk], [], 0
        for j in rng.permutation(len(utts)).tolist() * 10:
            if have >= n:
                break
            a = load_audio(utts[j].path).astype(np.float64)
            parts.append(a)
            have += len(a)
        x = np.concatenate(parts)[:n]
        out += x / np.sqrt(np.mean(x ** 2))
    return out


def rir(rt60, rng):
    """Direct path + exponentially decaying Gaussian tail (60 dB down at rt60)."""
    t = np.arange(int(1.5 * rt60 * SR)) / SR
    tail = rng.standard_normal(len(t)) * np.exp(-3 * np.log(10) * t / rt60)
    tail[0] = 0.0
    tail *= np.sqrt(10 ** (-DRR_DB / 10) / np.sum(tail ** 2))   # direct energy is 1
    tail[0] = 1.0
    return tail


def reverberate(clean, h):
    x = clean.astype(np.float64)
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[:len(x)]
    return (y * np.sqrt(np.mean(x ** 2) / np.mean(y ** 2))).astype(np.float32)


def mix(clean, noise, snr):
    ps, pn = np.mean(clean.astype(np.float64) ** 2), np.mean(noise ** 2)
    y = clean + noise * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    got = 10 * np.log10(ps / np.mean((y - clean) ** 2))
    assert abs(got - snr) < 0.01, (got, snr)
    return y.astype(np.float32)


# ----------------------------------------------------------------------------- test
def online_gaps(audio):
    det = GapDetector(gap_s=G)
    gaps = []
    for i in range(0, len(audio), 320):              # 20 ms blocks, as in the simulator
        gaps += det.process(audio[i:i + 320])
    return gaps


def run():
    from sasr.asr import make_recognizer
    cfg = tomllib.load(open("configs/final_test.toml", "rb"))
    asr = make_recognizer(dict(cfg["asr"]))
    asr.warmup()
    asr.reset(0)
    norm = get_normalizer("whisper")

    def toks(s):
        return norm(s).split()

    def last_ok(audio, st, t):
        hyp = asr.transcribe(audio[int((t - WIN) * SR):int(t * SR)], start_time=t - WIN)
        ref = [w for w in st.words if w.start >= t - WIN + 0.15 and w.start < t - 0.03]
        rt, ht = toks(" ".join(w.text for w in ref)), toks(" ".join(w.text for w in hyp))
        return bool(ht) and ht[-1] in rt[-2:], (ht[-1] if ht else "")

    streams = first_stream_per_speaker()
    print(f"{len(streams)} streams, {sum(s.duration_s for s in streams) / 3600:.2f} h", flush=True)
    by_spk = dev_by_speaker()
    psd = ltass(by_spk)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["cond"] for line in open(OUT)}

    rand_t = {}
    for i, st in enumerate(streams):
        dur = st.duration_s
        rand_t[st.id] = (sorted(np.random.default_rng([1, i]).uniform(WIN + 0.5, dur - 0.5, PER_STREAM))
                         if dur > WIN + 1.5 else [])

    noise_cache, cache_type = {}, None
    for ci, (noise, snr, rt60) in enumerate(CONDS):
        name = cond_name(noise, snr, rt60)
        if name in done:
            continue
        if noise is not None and noise != cache_type:
            noise_cache, cache_type = {}, noise
        rows = []
        for i, st in enumerate(streams):
            audio = st.audio
            if rt60:
                audio = reverberate(audio, rir(rt60, np.random.default_rng([4, i, round(rt60 * 10)])))
            if noise is not None:
                if st.id not in noise_cache:
                    rng = np.random.default_rng([3, i, NOISES.index(noise)])
                    n = len(st.audio)
                    x = (white(n, rng) if noise == "white" else
                         speech_shaped(n, rng, psd) if noise == "speech-shaped" else babble(n, rng, by_spk))
                    noise_cache[st.id] = x.astype(np.float32)
                audio = mix(audio, noise_cache[st.id].astype(np.float64), snr)
            gaps = online_gaps(audio)
            base = {"cond": name, "noise": noise, "snr": snr, "rt60": rt60, "stream": st.id}
            rows.append({**base, "kind": "detector", "gaps": [round(g, 3) for g in gaps],
                         "dur": round(st.duration_s, 3)})
            ends = [g + G for g in gaps if WIN + 0.5 < g + G < st.duration_s]
            if len(ends) > PER_STREAM:
                ends = sorted(np.random.default_rng([2, i, ci]).choice(ends, PER_STREAM, replace=False))
            for kind, ts in (("random", rand_t[st.id]), ("gap", ends)):
                for t in ts:
                    ok, last = last_ok(audio, st, float(t))
                    rows.append({**base, "kind": kind, "t": round(float(t), 3), "ok": ok, "last": last})
        with open(OUT, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        r = [x for x in rows if x["kind"] == "random"]
        g = [x for x in rows if x["kind"] == "gap"]
        print(f"{name:20s} random {100 * np.mean([x['ok'] for x in r]):5.1f}% (n={len(r)})  "
              f"gap {100 * np.mean([x['ok'] for x in g]) if g else float('nan'):5.1f}% (n={len(g)})", flush=True)


# ----------------------------------------------------------------------------- report
def match_share(a, b):
    """Share of times in a with a time in b within MATCH_S."""
    if not a:
        return np.nan
    b = np.asarray(b)
    return float(np.mean([len(b) > 0 and np.min(np.abs(b - x)) <= MATCH_S for x in a]))


def report():
    rows = [json.loads(line) for line in open(OUT, encoding="utf-8")]
    conds = [c for c in (cond_name(*k) for k in CONDS) if any(r["cond"] == c for r in rows)]
    streams = sorted({r["stream"] for r in rows})
    sidx = {s: k for k, s in enumerate(streams)}
    clean_gaps = {r["stream"]: r["gaps"] for r in rows if r["cond"] == "clean" and r["kind"] == "detector"}
    boot = np.random.default_rng(0).integers(0, len(streams), (N_BOOT, len(streams)))

    def counts(c, kind):
        ok, n = np.zeros(len(streams)), np.zeros(len(streams))
        for r in rows:
            if r["cond"] == c and r["kind"] == kind:
                ok[sidx[r["stream"]]] += r["ok"]
                n[sidx[r["stream"]]] += 1
        return ok, n

    def ci(stat):
        lo, hi = np.percentile(stat, [2.5, 97.5])
        return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"

    cok_g, cn_g = counts("clean", "gap")
    print(f"{len(streams)} streams (one per speaker); 95% CIs from a {N_BOOT}-resample speaker bootstrap\n")
    print(f"{'condition':22s} {'gaps/min':>8s} {'kept':>5s} {'new':>5s} {'n_gap':>5s} "
          f"{'random':>6s} {'gap':>6s} {'gap-random [95% CI]':>22s} {'gap vs clean [95% CI]':>24s}")
    for c in conds:
        det = {r["stream"]: r for r in rows if r["cond"] == c and r["kind"] == "detector"}
        n_gaps = sum(len(d["gaps"]) for d in det.values())
        minutes = sum(d["dur"] for d in det.values()) / 60
        kept = np.mean([match_share(clean_gaps[s], d["gaps"]) for s, d in det.items() if clean_gaps.get(s)])
        new = (sum(len(d["gaps"]) * (1 - match_share(d["gaps"], clean_gaps.get(s, [])))
                   for s, d in det.items() if d["gaps"]) / n_gaps) if n_gaps else np.nan
        rok, rn = counts(c, "random")
        gok, gn = counts(c, "gap")
        rr = rok.sum() / rn.sum()
        gr = gok.sum() / gn.sum() if gn.sum() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            b_r = rok[boot].sum(1) / rn[boot].sum(1)
            b_g = gok[boot].sum(1) / gn[boot].sum(1)
            b_c = cok_g[boot].sum(1) / cn_g[boot].sum(1)
        diff = ci((b_g - b_r)[np.isfinite(b_g)]) if gn.sum() else "-"
        vs_clean = ci((b_g - b_c)[np.isfinite(b_g)]) if (gn.sum() and c != "clean") else "-"
        d_pt = f"{100 * (gr - rr):+5.1f} {diff}" if gn.sum() else "-"
        v_pt = f"{100 * (gr - cok_g.sum() / cn_g.sum()):+5.1f} {vs_clean}" if (gn.sum() and c != "clean") else "-"
        print(f"{c:22s} {n_gaps / minutes:8.1f} {100 * kept:4.0f}% {100 * new:4.0f}% {int(gn.sum()):5d} "
              f"{100 * rr:5.1f}% {100 * gr:5.1f}% {d_pt:>22s} {v_pt:>24s}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    report()
