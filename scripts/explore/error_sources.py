"""Which reference words does each policy get wrong, and do policies share errors?"""
import json, difflib, collections, numpy as np
from pathlib import Path
from sasr.data import list_utterances, load_alignments, build_streams
from sasr.metrics import get_normalizer
norm = get_normalizer("whisper")
ali = load_alignments(Path("data/alignments/test-clean.json"))
ref = {s.id: norm(s.text).split() for s in build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120, max_streams=20)}
P = {"offline": ("results/pilot-small/runs.jsonl", "fixed(chunk_s=10000.0)"),
     "LA2": ("results/pilot-small-edge/runs.jsonl", "local_agreement(dedup=overlap,min_chunk_s=2.0,n=2,use_prompt=False)"),
     "LA2p": ("results/pilot-small-edge/runs.jsonl", "local_agreement(dedup=overlap,min_chunk_s=2.0,n=2,use_prompt=True)"),
     "LA1": ("results/pilot-small-pause2/runs.jsonl", "local_agreement(dedup=overlap,min_chunk_s=1.0,n=2)"),
     "LA0.5": ("results/pilot-small/runs.jsonl", "local_agreement(min_chunk_s=0.5,n=2)"),
     "edge2": ("results/pilot-small-edge/runs.jsonl", "pause_agreement(conf=0.5,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=2.0,pause_s=0.4,use_prompt=False)"),
     "edge1": ("results/pilot-small-edge/runs.jsonl", "pause_agreement(conf=0.95,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=1.0,pause_s=0.4,use_prompt=False)")}
hyp = {k: {r["stream"]: norm(r["hyp"]).split() for l in open(f) for r in [json.loads(l)] if r["policy"] == p} for k, (f, p) in P.items()}
S = sorted(set.intersection(*(set(v) for v in hyp.values())))
def marks(r, h):
    """per ref word: correct?; per ref gap (0..n): number of inserted words"""
    ok = np.zeros(len(r), bool); ins = np.zeros(len(r) + 1, int)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
        if op == "equal": ok[i1:i2] = True
        elif op == "insert": ins[i1] += j2 - j1
        elif op == "replace" and (j2 - j1) > (i2 - i1): ins[i2] += (j2 - j1) - (i2 - i1)
    return ok, ins
M = {k: {s: marks(ref[s], hyp[k][s]) for s in S} for k in P}
N = sum(len(ref[s]) for s in S)
print(f"{len(S)} streams, {N} words")
for k in P:
    bad = sum((~M[k][s][0]).sum() for s in S); ins = sum(M[k][s][1].sum() for s in S)
    print(f"  {k:7s} wrong/missing {100*bad/N:4.2f}%  inserted {100*ins/N:4.2f}%  (approx WER {100*(bad+ins)/N:4.2f}%)")
def wrong(k): return np.concatenate([~M[k][s][0] for s in S])
W = {k: wrong(k) for k in P}
streaming = ["LA2", "LA1", "LA0.5", "edge2", "edge1"]
allbad = np.all([W[k] for k in streaming], 0)
print(f"ref words wrong in ALL 5 streaming policies: {100*allbad.sum()/N:.2f}%  (of which also wrong offline: {100*(allbad & W['offline']).sum()/max(allbad.sum(),1):.0f}%)")
for k in ["LA2", "edge2", "edge1"]:
    own = W[k] & ~W["offline"]
    print(f"{k}: wrong words also wrong offline {100*(W[k]&W['offline']).sum()/W[k].sum():.0f}%; wrong only here (vs offline) {100*own.sum()/N:.2f}% of words")
o = W["offline"]
print(f"offline errors that LA2 fixed: {100*(o & ~W['LA2']).sum()/N:.2f}% of words; that edge2 fixed: {100*(o & ~W['edge2']).sum()/N:.2f}%")
print(f"edge2 errors not in LA2: {100*(W['edge2']&~W['LA2']).sum()/N:.2f}%;  LA2 errors not in edge2: {100*(W['LA2']&~W['edge2']).sum()/N:.2f}%")
# majority vote across hypotheses (rough ROVER): word wrong if wrong in majority; insertion if majority inserted at that gap
for group in [["LA2", "LA1", "LA0.5"], ["LA2", "edge2", "edge1"], ["LA2", "LA1", "LA0.5", "edge2", "edge1"], ["offline", "LA2", "edge2"]]:
    k = len(group)
    bad = sum((np.sum([~M[g][s][0] for g in group], 0) > k / 2).sum() for s in S)
    ins = sum(np.minimum.reduce([M[g][s][1] for g in group]).sum() if k <= 2 else np.sort(np.stack([M[g][s][1] for g in group]), 0)[k // 2].sum() for s in S)
    print(f"majority of {group}: approx WER {100*(bad+ins)/N:4.2f}%")
