"""Are a policy's extra errors next to pauses (where pause commits fire) or elsewhere?"""
import json, difflib, collections, numpy as np
from pathlib import Path
from sasr.data import list_utterances, load_alignments, build_streams
from sasr.metrics import get_normalizer
from sasr.vad import GapDetector
norm = get_normalizer("whisper")
ali = load_alignments(Path("data/alignments/test-clean.json"))
streams = list(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120, max_streams=20))
REF, NEAR = {}, {}
for st in streams:
    d = GapDetector(gap_s=0.4); pauses = []
    for i in range(0, len(st.audio), 320): pauses += d.process(st.audio[i:i + 320])
    toks, near = [], []
    for w in st.words:
        for t in norm(w.text).split():
            toks.append(t)
            # within 0.6 s before a pause start or right after it
            near.append(any(p - 0.6 <= w.end <= p + 0.2 or p <= w.start <= p + 0.6 for p in pauses))
    REF[st.id], NEAR[st.id] = toks, np.array(near)
P = {"LA 2s": ("results/pilot-small-edge/runs.jsonl", "local_agreement(dedup=overlap,min_chunk_s=2.0,n=2,use_prompt=False)"),
     "edge 2s c0.5 (pause commits)": ("results/pilot-small-edge/runs.jsonl", "pause_agreement(conf=0.5,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=2.0,pause_s=0.4,use_prompt=False)"),
     "pause commits only": ("results/pilot-small-pause2/runs.jsonl", "pause_agreement(keep_s=2.0,min_chunk_s=1.0,pause_s=0.4,use_prompt=False)"),
     "LA 1s": ("results/pilot-small-pause2/runs.jsonl", "local_agreement(dedup=overlap,min_chunk_s=1.0,n=2)"),
     "gap c0.5 trim (no pause commits)": ("results/pilot-small-gap/runs.jsonl", "gap_agreement(conf=0.5,gap_s=0.15,max_wait_s=2.0,trim_keep_s=2.0,use_prompt=False)"),
     "gap timing only": ("results/pilot-small-gap/runs.jsonl", "gap_agreement(conf=False,gap_s=0.15,max_wait_s=2.0,use_prompt=False)")}
frac = np.mean(np.concatenate(list(NEAR.values())))
N = sum(len(v) for v in REF.values())
print(f"{N} words; {100*frac:.0f}% of them are within 0.6 s of a pause >= 0.4 s")
print(f"{'policy':34s} {'sub':>5s} {'del':>5s} {'ins':>5s} | errors near pauses: sub  del  ins (% of all words)")
for name, (f, p) in P.items():
    H = {r["stream"]: norm(r["hyp"]).split() for l in open(f) for r in [json.loads(l)] if r["policy"] == p}
    c = collections.Counter()
    for sid, ref in REF.items():
        near = NEAR[sid]
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, H[sid], autojunk=False).get_opcodes():
            if op == "equal": continue
            k = min(i1, len(ref) - 1); nz = bool(near[max(k - 1, 0):k + 2].any()) if len(ref) else False
            s = min(i2 - i1, j2 - j1); dl = max(0, (i2 - i1) - (j2 - j1)); ins = max(0, (j2 - j1) - (i2 - i1))
            for kind, n in (("sub", s), ("del", dl), ("ins", ins)):
                c[kind] += n; c[kind + "_near"] += n * nz
    print(f"{name:34s} {100*c['sub']/N:5.2f} {100*c['del']/N:5.2f} {100*c['ins']/N:5.2f} | {100*c['sub_near']/N:5.2f} {100*c['del_near']/N:5.2f} {100*c['ins_near']/N:5.2f}")
