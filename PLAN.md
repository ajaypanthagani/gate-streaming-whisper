# Research plan: latency vs accuracy in streaming speech recognition

## Question

In streaming speech-to-text with Whisper, how do chunk size, overlap and
voice-activity detection trade word error rate (WER) against end-to-end
latency, and is there a chunking policy that does better than the standard ones?

The contribution is twofold. The first part is a **measurement**: one simulator
and one latency definition, which includes queueing and compute, applied to
every common policy, model size and the same data. The second part is a
**policy** that sits on the Pareto front.

## Hypotheses

| # | hypothesis | how it is tested |
|---|---|---|
| H1 | For fixed chunks, WER falls steeply up to 2–3 s chunks and then flattens. Latency grows by about chunk/2 plus compute. Below ~1 s, most errors are at chunk boundaries. | `fixed` sweep over `chunk_s`; count errors within ±0.3 s of a cut vs elsewhere |
| H2 | Left-context overlap with a midpoint merge removes only half of the boundary errors. A word cut at a window's *right* edge is still mangled, and the next window drops it. Lookahead (`right_ctx_s`) or an "edge-aware" merge is needed for the rest. | `left_ctx_s` vs `right_ctx_s` sweeps at equal latency. The oracle demo already shows the effect (1 s chunks: 36.7% → 19.0% WER with left context). Check whether Whisper behaves the same way. |
| H3 | VAD segmentation gives the best WER per decoded second, but its latency is heavy-tailed: no pause means no commit. A max-segment cap is required, and *where* the forced cut falls matters. | `vad` with `force_cut=hard` vs `min_energy`; report p90/p99, not only the mean |
| H4 | LocalAgreement gets close to offline WER but costs several times the compute (`decode_ratio` ≫ 1). On a 4 GB GPU with larger models the queue grows and latency explodes. | `local_agreement` across model sizes with `compute=measured` vs `zero` |
| H5 | A pause-aware adaptive policy matches LocalAgreement's WER at lower latency and a fraction of its compute. It cuts at VAD pauses, forces cuts at energy minima with a short cap, and conditions on the previous text. | Pareto plots per model; tune on dev-clean, report on test-clean and test-other |

## Candidate "better policies" (H5 and beyond)

Start with the cheapest and keep what moves the Pareto front.

1. **VAD + min-energy forced cut** (implemented as `vad(force_cut=min_energy, max_segment_s≈2–3)`).
2. **Edge-aware merge for overlap.** Decode overlapping windows, and keep each
   word from the window in which it lies farthest from an edge. This fixes H2's
   right-edge failure without lookahead latency.
3. **LocalAgreement with pause commits.** When the VAD sees a pause, commit
   the whole current hypothesis and reset the buffer instead of waiting for a
   second agreeing hypothesis. That cuts latency at sentence ends.
4. **Confidence commit.** Commit words whose Whisper word probability exceeds a
   threshold without waiting for agreement. faster-whisper returns
   `word.probability`.
5. **Load-adaptive chunking.** When the engine queue grows, enlarge chunks so
   the system degrades gracefully instead of falling behind.

## Experimental design

- **Data:** LibriSpeech test-clean and test-other (~5.4 h each) for the
  reported results; dev-clean for tuning policy hyper-parameters. Tune on dev
  and report on test, otherwise the "better policy" claim does not hold.
  Utterances are concatenated by chapter into 120 s streams, because chunking
  barely matters for 12 s clips.
- **Models:** tiny.en, base.en, small.en (float16); medium.en and
  large-v3-turbo (int8_float16) on the GTX 1650 Ti (4 GB). Use Colab for
  anything that does not fit.
- **Reference word timings:** Montreal Forced Aligner alignments if you can
  get them for LibriSpeech; otherwise `sasr-data pseudo-align`. Run both on a
  subset and report how much the latency numbers move.
- **Baselines:** offline (`fixed(chunk_s=10000)`: whole stream decoded at the
  end), fixed chunks, Whisper-Streaming-style LocalAgreement-2.
- **Compute:** report `measured` on your GPU, and `zero` to separate
  algorithmic latency from hardware. Say exactly which GPU and settings you used.
- **Statistics:** bootstrap 95% confidence intervals over streams for WER and
  mean latency. This is not implemented yet; see next steps.
- **First sanity check:** the offline row's WER should be close to the
  published Whisper number for that model on test-clean. If it is far off,
  suspect text normalisation before anything else.

## Metrics (defined in [src/sasr/metrics.py](src/sasr/metrics.py) and [src/sasr/simulator.py](src/sasr/simulator.py))

- WER after Whisper's English normaliser.
- Word latency = commit time − reference word end. Report mean, p50, p90 and p99.
- RTF (compute / audio) and decode ratio (audio decoded / audio).
- Worth adding for VoiceDraw-style UX: time to first *partial* and the
  "flicker" rate of revised partials. The simulator currently records only
  final commits.

## Timeline (about 10 weeks, part time)

| week | work |
|---|---|
| 1 | Read the core papers (below). Run `uv run pytest` and the demo. Work through the signal-processing exercises. |
| 2 | Download test-clean, make the alignments, and run the pilot with small.en. Check the offline WER against the paper. |
| 3–4 | Full sweeps: fixed / overlap / VAD / LocalAgreement × 3 model sizes. First Pareto plots. |
| 5–6 | Build and tune candidate policies 2–5 on dev-clean. |
| 7 | test-other, the larger models, compute ablations, bootstrap CIs, alignment-sensitivity check. |
| 8–9 | Write the 4-page paper. Clean up the repo, pin versions, add a `make reproduce`-style script, and release results and figures. |
| 10 | arXiv preprint, then submit to a workshop or conference. |

**Venues.** Interspeech's 4-page format fits this exactly; its paper deadline
is usually in early March. ICASSP is usually in the autumn. Speech workshops
(for example SLT, which runs every other year) are also an option, and arXiv
is open any time. Check this year's dates before you plan around them.

## Paper outline (4 pages + references)

1. **Introduction.** Streaming Whisper is everywhere, but policies are compared
   with different latency definitions. State the contributions.
2. **Related work.** Streaming ASR, Whisper-Streaming / LocalAgreement,
   simultaneous translation policies and latency metrics, and VAD.
3. **Benchmark.** The simulator clock, the latency definition, long-form
   LibriSpeech streams and the reference timings.
4. **Policies.** fixed / overlap / VAD / LocalAgreement, plus the proposed policy.
5. **Results.** A Pareto figure per model, a table at matched latency
   budgets (1 s, 2 s, 3 s), and an error-location analysis (H1/H2).
6. **Limitations.** Read speech only, GPU-specific compute, alignment error,
   English only.

## Reading list

Check every citation yourself before using it. These are the right
starting points, but get the details (venue, year, title) from the papers.

- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), ICML 2023.
- Panayotov et al., *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015.
- Macháček, Dabre, Bojar, *Turning Whisper into Real-Time Transcription System* (Whisper-Streaming), 2023. This is the main baseline to beat.
- Liu, Spanakis, Niehues, *Low-Latency Sequence-to-Sequence Speech Recognition and Translation by Partial Hypothesis Selection*, Interspeech 2020. This is where LocalAgreement comes from.
- Papi, Negri, Turchi, *AlignAtt*, Interspeech 2023. An attention-guided emission policy, which is a stretch goal for Whisper.
- Ma et al., *STACL* (average lagging), ACL 2019, and Papi et al., *length-adaptive average lagging*, 2022. Latency metrics from simultaneous translation, for related work and for justifying the metric used here.
- McAuliffe et al., *Montreal Forced Aligner*, Interspeech 2017.
- The faster-whisper / CTranslate2, WebRTC VAD and Silero VAD repositories.

## Signal-processing learning path

[src/sasr/dsp.py](src/sasr/dsp.py) and [src/sasr/vad.py](src/sasr/vad.py) are
small on purpose. Suggested exercises:

1. **Windowing.** Plot the spectrum of a 1 kHz sine with `rect`, `hann` and
   `hamming` windows on a log scale. Explain the leakage and sidelobes, and why
   the periodic Hann window overlap-adds to a constant (`test_dsp.py` checks it).
2. **STFT.** Change `n_fft` and `hop` and look at the time-frequency trade-off on
   a LibriSpeech utterance. Why does Whisper use 25 ms / 10 ms?
3. **Mel.** Re-derive `mel_filterbank` on paper. Plot the 80 triangles. Turn
   off Slaney normalisation and see what happens to high bands.
4. **Log-mel.** Compare `log_mel_spectrogram` against Whisper's own
   `log_mel_spectrogram` (from `openai-whisper`) on the same audio. They
   should agree to float precision.
5. **VAD.** Plot frame energy, the adaptive noise floor and the decisions for
   a test-other utterance. Tune `threshold_db` and `hangover_frames`, and watch
   WER and latency move in the `vad` policy. Then swap in WebRTC VAD.

## Findings so far (pilot, small.en, GTX 1650 Ti)

These are pitfalls that silently wreck streaming WER. Each is a candidate
paragraph for the paper, because implementations differ on exactly these points.

1. **Prompting with text whose audio is still in the window makes Whisper skip
   that audio.** It treats the prompt as already transcribed. LocalAgreement went
   from ~22% to ~1% WER on two streams once the prompt held only committed
   text from *before* the window. Whisper-Streaming does this correctly; a naive
   "prompt = everything so far" does not.
2. **De-duplicating re-decoded words by timestamp loses words.** Whisper
   stretches the end time of a word near a window edge, so the next word
   appears to start "before" it and a time filter drops it. Matching by text,
   with time only as a tie-breaker, fixes it.
3. **Turning off temperature fallback lets short windows loop.** One 3 s chunk
   produced 188 words ("and for ever he was impaled to cast sin from him, …").
   Keep stock Whisper decoding. The price is variable compute: 1 s chunks with
   a prompt reach RTF ≈ 2.3 because of repeated fallbacks.
4. **Fixed cost per call.** Whisper pads every input to 30 s, so a 1 s chunk
   costs about 0.3 s on this GPU in int8 (1.25 s in float16, which has no
   tensor-core speed-up on GTX 16xx).
5. **The previous-text prompt hurts fixed chunks at every size up to 10 s**
   (20 streams: 2 s 12.9% → 25.7%, 3 s 10.8% → 14.0%, 5 s 7.7% → 10.8%,
   10 s no change; 1 s loops: 138% WER). The pilot's overlap and VAD configs all
   used the prompt, so they are handicapped; rerun them without it.
6. **Pseudo-alignment hides pauses.** 97% of adjacent reference words have
   exactly zero gap: Whisper's word timings stretch each word to the next one,
   so a word before a pause "ends" when the pause ends. Latency is then
   underestimated for words before pauses, which flatters pause-based
   policies. Fix: trim word ends to the last speech frame (energy VAD), or use
   MFA. Measured from the audio instead, the 20 pilot streams (30.9 min) have a
   silence >= 0.2 s every 3.7 s and >= 0.4 s every 6.1 s (median silence 0.34 s).

## Pilot result (20 streams, 30.9 min, small.en int8, GTX 1650 Ti)

Full table: `results/pilot-small/summary.csv`; figures `pareto_lat_*.png`.

- Offline 2.75% WER [95% CI 1.8, 3.9]: in line with published small.en numbers,
  so normalisation is sane.
- LocalAgreement ties offline (2.27–2.52%; per stream it wins 8–10 of 20) at
  2.3–4.4 s mean latency, but costs 0.39–0.96 GPU-seconds per audio second.
- Best VAD: min_energy, 15 s cap, 0.5 s silence: 2.99% at 5.9 s, load 0.08.
  min_energy beats hard cuts in 7 of 9 settings (6 s cap: 7.2–8.1% → 4.9–6.3%).
- Fixed chunks are dominated except at < 2 s latency, where nothing is accurate.
- Pareto front (mean latency): fixed 2 s, fixed 3 s, LA 0.5 s, LA 1 s.

## Cost of one Whisper call (small.en, int8_float32, GTX 1650 Ti; `scripts/profile_cost.py`)

| window | words | encoder | beam 5 total | greedy total |
|---|---|---|---|---|
| 1 s | 2 | 0.16 s | 0.29 s | 0.23 s |
| 8 s | 15 | 0.16 s | 0.42 s | 0.36 s |
| 15 s | 40 | 0.16 s | 1.19 s | 0.90 s |
| 28 s | 73 | 0.16 s | 1.40 s | 1.09 s |

The encoder is a fixed 0.16 s (input padded to 30 s); the decoder dominates
for long buffers. LocalAgreement's buffer runs up to 15 s, so most of its cost
is re-writing committed words. Levers: short buffers, forcing committed text as
a decoder prefix instead of regenerating it (as SimulStreaming does), greedy.

## pause_agreement, first GPU run (results/pilot-small-pause): invalid, two bugs

WER 5.4–9.5% vs LocalAgreement 2.3%, driven by deletions (3.3% vs 0.3%) and
insertions (2.8% vs 0.4%), not substitutions:
1. De-duplication matched new words against the last 5 committed words even
   when the buffer had restarted after a pause, deleting new words that repeated
   old ones. Fixed with `dedup="overlap"` (only committed words overlapping the
   buffer); the original mode also loses words on repetitive text in oracle
   tests, so `local_agreement(dedup="overlap")` is run as a stronger baseline.
2. Short, near-silent windows + text prompt made Whisper invent phrases
   ("Thank you.", "We'll be right back."). Added `min_speech_s` and `keep_s`
   (keep audio context after a pause instead of relying on the prompt).
Edge commits did cut latency at equal calls (min_chunk 2 s: 1.8 s vs 4.4 s for
LocalAgreement at 2 s) — to be re-checked once accuracy is fixed.

## pause_agreement, second run (results/pilot-small-pause2, 20 streams)

Paired bootstrap over streams (2000 resamples) against
`local_agreement(min_chunk_s=1, dedup=overlap)`: WER 2.40% [1.51, 3.53],
mean latency 2.77 s, p90 4.62 s, GPU load 0.67. Pilot LA rows for reference.

| policy | WER | ΔWER vs LA1 [95% CI] | streams worse/better | mean lat | p90 | load |
|---|---|---|---|---|---|---|
| LA 0.5 s (pilot) | 2.52 | +0.13 [−0.18, +0.45] | 7/4 | 2.32 | 4.32 | 0.96 |
| LA 2 s (pilot) | 2.48 | +0.08 [−0.31, +0.59] | 4/7 | 4.38 | 6.38 | 0.39 |
| pause, keep 2 s, no prompt | 2.63 | +0.23 [−0.08, +0.59] | 10/6 | 2.57 | 4.38 | 0.56 |
| pause, keep 0, no prompt | 2.80 | +0.40 [+0.05, +0.79] | 10/4 | 2.16 | 2.97 | 0.47 |
| edge 1 s, no prompt | 3.07 | +0.67 [+0.37, +1.01] | 16/2 | 1.85 | 2.66 | 0.54 |
| edge 2 s, no prompt | 3.05 | +0.65 [+0.33, +1.01] | 15/1 | 2.18 | 3.07 | 0.33 |
| any config with the prompt | 3.5–4.8 | +1.1 to +2.4 (all CIs > 0) | | | | |
| pause 0.2 s | 6.41 | +4.02 | 16/0 | | | |

* Both bugs are fixed: deletions 0.3% (LA 0.4%).
* The text prompt adds 1–2.4% insertions in every pause config: drop it.
* No pause/edge config ties LA on WER *and* wins on load and latency with a
  CI that excludes zero. Best tie: keep 2 s, no prompt (−17% load, −0.2 s
  latency, ΔWER CI includes 0). The 10-stream interim (+0.16) was optimistic.
* Edge commits: about half LA's latency at LA-2 s's budget (2.18 s vs 4.38 s,
  load 0.33 vs 0.39) for +0.6 WER, significant. Errors are look-alike words
  committed from one decode, some repeats, a few hallucinated phrases.
  Next: confidence gate (configs/edge.toml), trace in results/edge-trace/.

## Related work found (Dec 2026 check)

- **SimulStreaming** (ufal, successor of Whisper-Streaming): AlignAtt policy
  with Whisper, Silero VAD, committed text forced as decoder prefix, last word
  trimmed unless a CIF model says it is complete. README claims ~5x faster than
  Whisper-Streaming. Its English ASR numbers (CUNI IWSLT 2025, arXiv 2506.17077)
  are computation-unaware, large-v3, ACL6060, with no LocalAgreement comparison
  at matched latency. Needs PyTorch Whisper (cross-attention weights);
  CTranslate2 does not expose them. **Reviewers will expect it as a baseline.**
- Whisper-Streaming already has a VAD-controller mode that finalises at end of
  voice, so pause commits alone are not novel; `pause_agreement` with only
  pause commits is effectively that baseline.
- Simul-Whisper (Interspeech 2024): AlignAtt-style decoding + CIF truncation
  detection; reports 1.46% absolute WER degradation at 1 s chunks.
- Gap this project can fill for sure: a computation-aware, matched-latency
  comparison of LocalAgreement, LocalAgreement+VAD, AlignAtt and VAD on
  LibriSpeech with small models on modest GPUs.
- Policy idea with the strongest case so far: **edge commits** (commit a word
  from a single decode once it ends `conf_edge_s` before the buffer end).
  faster-whisper's word times come from cross-attention, so this is AlignAtt's
  criterion applied after decoding, and it runs on CTranslate2.

## Confidence-gated edge commits (results/pilot-small-edge, 20 streams)

Paired bootstrap vs LA every 2 s, no prompt (WER 2.23%, mean lat 4.28 s, load
0.38; the prompt makes no significant difference for LA: 2.31%).

| policy (no prompt, keep 2 s) | WER | ΔWER vs LA2 [95% CI] | mean lat | p90 | load |
|---|---|---|---|---|---|
| edge 2 s, ungated (pause2) | 3.05 | +0.82 [+0.44, +1.28] | 2.18 | 3.07 | 0.33 |
| edge 2 s, conf 0.5 | 2.69 | +0.46 [+0.10, +0.86] | 2.27 | 3.28 | 0.34 |
| edge 2 s, conf 0.8 | 3.45 | +1.22 (ins 1.2%: loops) | 2.62 | 4.30 | 0.35 |
| edge 2 s, conf 0.95 | 2.90 | +0.67 [+0.20, +1.23] | 2.97 | 4.89 | 0.36 |
| edge 2 s, conf 0.8, margin 1 s | 2.73 | +0.50 [+0.17, +0.85] | 2.76 | 4.11 | 0.34 |
| edge 1 s, conf 0.8 | 2.65 | +0.42 [+0.11, +0.77] | 2.07 | 3.37 | 0.57 |
| edge 1 s, conf 0.95 | 2.56 | +0.34 [+0.02, +0.71] | 2.24 | 3.97 | 0.58 |
| LA 1 s | 2.40 | +0.17 [−0.07, +0.42] | 2.77 | 4.62 | 0.67 |
| LA 0.5 s (pilot) | 2.52 | +0.29 [−0.10, +0.67] | 2.32 | 4.32 | 0.96 |

* The gate roughly halves the WER cost at 2 s (+0.82 → +0.46) but does not
  close it, and stricter thresholds do not help monotonically.
* Substitutions are back near LA (1.8% vs 1.6%); the remaining gap is mostly
  insertions (0.5–1.2% vs 0.3%): loops and invented phrases committed from one
  decode, including pause commits, which the gate does not cover.
* Best point: edge 1 s, conf 0.95 vs LA 0.5 s: ΔWER +0.04 [−0.29, +0.38],
  latency 2.24 vs 2.32 s, load 0.58 vs 0.96 (−40%). AlignAtt-style, so a
  measured data point, not a new policy.
* Next: stop single-decode insertions (agreement or a no-speech / log-prob
  filter on pause commits), then idea F below.

## Novelty re-check (7 Dec 2026)

Corrects the section above: computation-aware latency is **not** new.
- Whisper-Streaming (arXiv 2307.14743) already reports computation-aware
  latency (3.3 s, A40) and has a computation-unaware mode.
- Simul-Whisper (arXiv 2406.10052) reports WER vs DAL, both computation-aware and
  unaware, on one RTX 3090, against its own LocalAgreement reproduction. Matched
  latency, not matched compute; no RTF / GPU time; AlignAtt not run as a baseline.
  Its LA numbers are weak: small, 1 s chunks, test-clean 9.29% vs 4.18% offline
  (ours: small.en LA 1 s 2.3% vs 2.75% offline on long-form streams; setups differ).
- github.com/Hasan-Mehdi/streaming-asr (Sep 2026, one commit, no paper): our
  setup in miniature. faster-whisper large-v3-turbo, stitched LibriSpeech
  test-clean, virtual clock charged with measured compute, LA-2 only, one chunk
  size: WER 2.00% vs 1.82% offline, mean latency 2.24 s, RTF 0.59.
- nicnok67/whisper-streaming-indonesian (Wijaya & Zahra, under submission):
  Hold-n vs LA-2 vs AlignAtt (SimulStreaming), large-v3, FLEURS Indonesian,
  computation-UNAWARE LAAL on T4s. LA more accurate from 1 s on; AlignAtt lower
  latency and fewer revisions.
- Whisper-T (arXiv 2412.11272): LA-based streaming made cheaper on Apple/ARM
  (hush word, beam pruning, pipelining). No AlignAtt/VAD comparison.
- WhisperPipe (arXiv 2604.25611): system paper, VAD + bounded overlapping
  buffer vs a naive overlap baseline; LA only in related work.
- Failure taxonomy of streaming dictation (arXiv 2611.16919): 11 systems, VAD
  gating and hallucination on silence; no chunking policies, no compute.
- Not found anywhere: matched-*GPU-budget* comparison across policy families;
  the effect of the previous-text prompt in streaming; dedup word loss; bias of
  Whisper-derived reference timings on latency.
- Edge commits = AlignAtt applied after decoding: not a contribution.

## Policy brainstorm + prior-art check (7 Dec 2026)

Measured bottlenecks the ideas target: decoder re-writes committed words (cost);
LA waits ~1.5 decode intervals for agreement (latency); single-decode commits
lock in look-alike words cut at the buffer end, plus loops/hallucinations (WER).

| idea | what it attacks | prior art | verdict |
|---|---|---|---|
| A. LA with committed text forced as decoder prefix | decoder cost | CUNI-KIT IWSLT 2022 (Polák et al., forced decoding + LA), SimulStreaming, Qwen3-ASR streaming; DEVL says a forced fixed prefix costs accuracy | not new; add as a stronger baseline |
| B. learned "will this word change" classifier | latency at equal WER | McGraw & Gruenstein 2012, Selfridge et al. 2011; Selective Lookahead (arXiv 2609.37611, Conformer, compute-unaware): learned ≈ confidence threshold | not new; small expected gain over our confidence gate |
| C. agreement between decodes of buffer and buffer minus δ, batched in one call (agreement horizon δ decoupled from decode interval) | LA latency/compute | Wait-if-diff (Cho & Esipova 2016); DEVL (arXiv 2611.20064) verifies an early draft against the full audio at turn end | exact form not found; gain on our numbers looks marginal (batch-2 cost) |
| D. commit when a tiny model and the main model agree | single-decode errors, hallucinations | speculative decoding (exact, for speed); two-model partial merging (Bruguier et al. 2023) | as a commit rule not found; edge errors likely correlated across models |
| E. beam-consensus commits | single-decode errors | Polák et al. 2022 (SP-n), Rabatin et al. 2024 | not new |
| F. decode-timing at word gaps: run decodes when the buffer end sits in a low-energy gap, so the last word is never cut | edge errors → safe early commits | Simul-Whisper detects cut words after decoding with a trained CIF model; endpointing at long pauses is standard; scheduling decodes at short gaps not found | most promising; training-free DSP |
| G. load-adaptive decode interval | queueing | Whisper-Streaming already sizes chunks by compute time | not new |

DEVL (Kim, Nari Labs, Nov 2026): training-free streaming for offline models
(Qwen3-ASR, Whisper large-v3/turbo): drafts during speech, verified against the
full audio at end of turn, final = offline greedy output. Short voice-agent
turns, turn-end latency, real A100s; no word-level commits, no LibriSpeech, no
simulated clock. Must cite. Its Whisper-Streaming baseline: 10.72% vs 3.45%
offline ("most of its gap comes from decoding settings"). With Simul-Whisper's
9.29% vs 4.18%, two papers report LA far behind offline; ours ties offline.
That supports the "LA is a stronger baseline than reported" finding.

Plan: measure how often short gaps occur (F feasibility), prototype F on the
oracle, then F + A + confidence-gated edge on GPU against LA, SimulStreaming.

## Next steps in the code

- [ ] Bootstrap CIs in `sasr-analyze`.
- [ ] Silero VAD backend (faster-whisper ships the ONNX model).
- [ ] Record partial hypotheses: time-to-first-partial and flicker metrics.
- [ ] Edge-aware overlap merge (candidate 2) and pause commits for LocalAgreement (candidate 3).
- [ ] Error-location analysis: errors near chunk cuts vs elsewhere (H1/H2).
- [ ] Commit `uv.lock` with the repo, and record the GPU, driver and package versions in each run's output folder.

## Idea F feasibility: decode at word gaps (7 Dec 2026)

Scripts: `scripts/explore/gap_frequency.py`, `scripts/explore/gap_cut_test.py`.
- Frequency (energy, 10 ms frames, threshold floor + 0.3 × (p95 − floor)):
  a low-energy run ≥ 80 ms every 1.8 s of audio, ≥ 150 ms every 2.7 s,
  ≥ 50 ms every 1.1 s. Pseudo-alignment word starts are too imprecise to
  say which gaps are between words.
- Direct test with small.en (beam 5, no prompt): decode 4 s windows ending
  mid-gap vs at a random time (15 per stream, 20 streams). Last hypothesis
  word is one of the last two reference words:

  | window ends | n | last word correct | window WER |
  |---|---|---|---|
  | random time | 285 | 67.4% | 24.9% |
  | in a gap ≥ 80 ms (≤ 400 ms) | 268 | 81.3% | 22.2% |
  | in a gap ≥ 150 ms (≤ 400 ms) | 235 | 91.9% | 21.5% |

  (Window WER is inflated by reference timing at both window edges; it is
  the same for all three rows.) Cutting at a gap removes most of the
  mangled last words: the input-side alternative to Simul-Whisper's trained
  truncation detector. Viable: prototype gap-triggered decoding next.
- Repeated with the online `GapDetector` at the policy's own decode points
  (gap start + gap_s): last word correct 85.5% (gap 80 ms, n=283) and 89.4%
  (gap 150 ms, n=273) vs 65.3% at random times (n=285). The live detector
  keeps most of the benefit. Policy: `gap_agreement`; run: configs/gap.toml.

## Where the errors come from (scripts/explore/error_sources.py, 20 streams, 4757 words)

| policy | wrong/missing | inserted | WER |
|---|---|---|---|
| offline | 2.10 | 0.65 | 2.75 |
| LA 2 s | 1.89 | 0.34 | 2.23 |
| LA 1 s | 2.06 | 0.34 | 2.40 |
| LA 0.5 s | 2.06 | 0.46 | 2.52 |
| edge 2 s, conf 0.5 | 2.12 | 0.57 | 2.69 |
| edge 1 s, conf 0.95 | 2.06 | 0.50 | 2.56 |

* 1.26% of words are wrong in all five streaming policies, and 97% of those
  are also wrong offline: the model's floor (small.en). LA 2 s sits ~1 point
  above it: 0.38% words wrong only in LA (not offline) + 0.34% insertions.
* LA 2 s fixes 0.59% of words that offline gets wrong (shorter windows,
  agreement filters loops/hallucinations), so it beats offline.
* Edge commits add 0.3 points of word errors and 0.2 of insertions over LA:
  single-decode commits, anywhere in the committed span, not at the cut.
* Majority vote of LA 2/1/0.5 s: ~2.10%: voting across differently cut
  windows is worth ~0.1 point at most.
* So WER headroom below LA 2 s is small (~0.5 point); a policy can tie LA's
  WER and win on latency/GPU, but a significant WER win is unlikely on 20
  streams.

## Candidate to dominate LA-2 @ 2 s: LA-n with short chunks + forced prefix

LocalAgreement's chunk size sets two things at once: how often it checks
(latency ≈ e + 1.5c + compute) and how much new audio separates the agreeing
hypotheses (evidence). LA-n at chunk c checks every c with horizon (n−1)c, so
LA-3 @ 1 s has LA-2 @ 2 s's horizon but commits ~0.5 s sooner and has three
votes instead of two. Pay for the extra calls with the committed in-buffer text
forced as decoder prefix (faster-whisper `prefix`; CTranslate2 returns prefix
tokens in the result, so word times stay aligned): per call the decoder only
generates the uncommitted tail. Prediction: WER ≈ LA 2 s, latency ~3.2–3.5 s
(vs 4.28), load ~0.25–0.3 (vs 0.38). Not new as a method (LA-n: Liu et al.
2020, Polák et al. 2022; forced prefix: Polák et al. 2022); the result would be
that the standard LA-2 setting is off the Pareto front once compute is counted.
Test: LA-2 @ 2 s, LA-3 @ 1 s, LA-4 @ 0.67 s, each with and without prefix.

### Prior-art check of that candidate (7 Dec 2026)
- LA-n: Polák et al. 2022 (CUNI-KIT, IWSLT 2022, SimulST) tested n = 2, 3, 4
  at 250 ms–2 s chunks: "LA-n for all n follows the same quality-latency
  trade-off line" (Fig. 3, computation-unaware), so they kept LA-2 for its lower
  cost. LA-3 @ 1 s is then expected on LA-2's curve, not below it: drop it.
- Forced decoding of committed tokens with LA: same paper ("decoding starts with
  forced decoding of the already committed tokens"); cost never measured;
  computation-unaware latency only. SimulStreaming forces the committed prefix
  with AlignAtt. Community Whisper/Qwen streaming code does it too (no evaluation).
- Whisper-Streaming and WhisperLiveKit's LocalAgreement backend do NOT: committed
  text goes in as `initial_prompt` and the whole buffer is re-decoded each call
  (WhisperLiveKit online_asr.py: `self.asr.transcribe(self.audio_buffer,
  init_prompt=prompt_text)`), n fixed at 2.
- WhisperLiveKit `--confidence-validation`: commits any word with probability
  > 0.95 from a single decode without agreement: our confidence commit already
  ships there (no published evaluation).
- So: forced prefix is known but unmeasured for Whisper LA; the open result is
  its effect on WER / GPU / computation-aware latency, and whether the GPU it
  saves buys a shorter chunk that dominates the standard LA-2 @ 2 s.
- Revised candidate: LA-2 + forced prefix at 1 s (same GPU as LA-2 @ 2 s
  expected). Predicted vs LA-2 @ 2 s: WER ≈ (LA @ 1 s 2.40 vs 2.23, n.s.),
  latency ~2.4 s vs 4.28, load ~0.35 vs 0.38. Vs edge 2 s conf 0.5: better WER
  (2.4 vs 2.69), similar latency and load.

## gap_agreement results (results/pilot-small-gap, 20 streams, final)

| policy (no prompt) | WER | mean lat | p90 | load |
|---|---|---|---|---|
| LA 2 s | 2.23 | 4.28 | 6.28 | 0.38 |
| LA 1 s | 2.40 | 2.77 | 4.62 | 0.67 |
| edge 2 s, conf 0.5 | 2.69 | 2.27 | 3.28 | 0.34 |
| gap timing only (agreement commits) | 2.56 | 3.46 | 5.13 | 0.43 |
| gap, conf 0.5 | 2.88 | 2.85 | 4.48 | 0.42 |
| gap, conf 0.8 | 2.67 | 3.02 | 4.78 | 0.44 |
| gap 80 ms, conf 0.5 | 3.03 | 2.33 | 3.94 | 0.46 |
| **gap, conf 0.5, max wait 3 s** | 2.44 | 3.13 | 5.62 | **0.32** |
| **gap, conf 0.5, trim keep 2 s** | 2.44 | 2.84 | 4.49 | 0.35 |

Paired bootstrap (95% CI):
- gap+trim vs LA 2 s: ΔWER +0.21 [−0.08, +0.50], Δlat −1.43 s [−1.83, −1.03], Δload −0.03 [−0.07, +0.01]
- gap+trim vs LA 1 s: ΔWER +0.04 [−0.30, +0.38], Δlat +0.07 [−0.20, +0.36], Δload −0.33 [−0.36, −0.29] → LA-1 s accuracy and latency at half the GPU
- gap wait 3 s vs LA 2 s: ΔWER +0.21 [−0.04, +0.48], Δlat −1.15 [−1.41, −0.88], Δload −0.05 [−0.08, −0.03]
- gap+trim vs edge 2 s: ΔWER −0.25 [−0.61, +0.07], Δlat +0.57 [+0.31, +0.87], Δload +0.01
Deletions run slightly higher in gap policies (0.4–0.6% vs 0.3%): check for a bookkeeping loss.
Gap timing is not found in prior work; forced prefix could be stacked on it.

## What drives each metric (scripts/explore/drivers.py, error_location.py)

- **GPU load = decodes per minute × cost per decode.** Cost per decode ≈
  0.3 s + ~0.045 s per second of buffer (fixed 1–3 s chunks 0.33–0.39 s;
  edge/gap+trim, 6–7 s buffers, ~0.6 s; LA, 9–10 s buffers, 0.75–0.8 s).
  Levers: fewer decodes, shorter buffers (trim/reset), forced prefix.
- **Latency = decode interval + how long the commit rule waits + compute.**
  At the same decode rate (~30/min): fixed 2 s 1.26 s, edge 2.27 s, gap 2.85 s,
  LA 4.28 s. The rule dominates: agreement adds a full interval; edge adds the
  margin; gap commits wait for the next gap (~3.4 s apart).
- **WER above the model floor (1.26% shared by all policies):**
  substitutions from single-decode commits (+0.15–0.2 vs LA 2 s, not reduced
  by a stricter confidence threshold); insertions from **pause commits**
  (edge with pause commits 0.57%, pause commits alone 0.57%, gap policy
  without them 0.32%, LA 0.34%); prompts (fixed chunks); deletions similar.
  Edge 2 s conf 0.5 vs LA 2 s: +0.46 = ~0.23 insertions + ~0.21 substitutions.
- Design that follows: keep edge commits (latency), drop pause commits for
  confidence-gated gap commits (insertions), trim at committed gaps (GPU).
  `gap_agreement(edge_s=...)`, run configs/gapedge.toml. Predicted WER ~2.45,
  latency ~2.2–2.4 s, load ~0.35.

## Hybrid: gap timing + edge commits, no pause commits (results/pilot-small-gapedge, 20 streams)

| policy (no prompt, conf, trim keep 2 s) | WER | sub | del | ins | mean lat | p90 | load |
|---|---|---|---|---|---|---|---|
| LA 2 s | 2.23 | 1.62 | 0.27 | 0.34 | 4.28 | 6.28 | 0.38 |
| edge 2 s, conf 0.5 (pause commits) | 2.69 | 1.83 | 0.29 | 0.57 | 2.27 | 3.28 | 0.34 |
| hybrid, conf 0.5, edge 0.5, wait 2 s | 2.54 | 1.89 | 0.32 | 0.34 | 2.12 | 3.29 | 0.34 |
| hybrid, conf 0.5, edge 1.0, wait 2 s | 2.38 | 1.77 | 0.29 | 0.32 | 2.31 | 3.55 | 0.34 |
| **hybrid, conf 0.5, edge 0.5, wait 3 s** | **2.27** | 1.66 | 0.32 | 0.29 | 2.35 | 3.97 | **0.27** |
| hybrid, conf 0.8, edge 0.5, wait 2 s | 2.21 | 1.64 | 0.32 | 0.25 | 2.41 | 4.04 | 0.36 |

Paired bootstrap, hybrid wait 3 s:
- vs edge: ΔWER −0.42 [−0.80, −0.04], Δins −0.27 [−0.53, −0.02], Δlat +0.08 [−0.13, +0.29], Δload −0.07 [−0.10, −0.04]
- vs LA 2 s: ΔWER +0.04 [−0.30, +0.36], Δlat −1.93 s [−2.23, −1.62], Δload −0.11 [−0.14, −0.07]
Hybrid conf 0.8 vs edge: ΔWER −0.48 [−0.87, −0.13], Δlat +0.14 (n.s.), Δload +0.03.

Caveats before claiming: best of 4 settings chosen on the test streams (tune on
dev-clean, confirm on full test-clean/test-other); latency flattered for
gap/pause commits by pseudo-alignment (MFA); run-to-run variance from measured
compute; control (edge without pause commits, no gap timing) still needed to
credit gap timing; SimulStreaming baseline.

## Control: hybrid without gap timing (results/pilot-small-control, 20 streams)

`gap_agreement(use_gaps=false)`: fixed-interval decodes, agreement + edge
commits (conf 0.5, 0.5 s), no pause or gap commits.

| policy | WER | sub | del | ins | mean lat | p90 | load | dec/min |
|---|---|---|---|---|---|---|---|---|
| control, every 3 s, buffer ≤ 15 s | 2.40 | 1.68 | 0.36 | 0.36 | 3.27 | 5.03 | 0.28 | 19.8 |
| control, every 3 s, buffer ≤ 5 s | 2.54 | 1.70 | 0.46 | 0.38 | 2.97 | 4.37 | 0.22 | 20.0 |
| control, every 2 s, buffer ≤ 5 s | 2.56 | 1.74 | 0.46 | 0.36 | 2.35 | 3.23 | 0.28 | 29.6 |
| hybrid, wait 3 s, trim at gaps | 2.27 | 1.66 | 0.32 | 0.29 | 2.35 | 3.97 | 0.27 | 27.3 |
| edge 2 s (pause commits) | 2.69 | 1.83 | 0.29 | 0.57 | 2.27 | 3.28 | 0.34 | 33.5 |

- Insertions: every policy without pause commits sits at LA's level (0.29–0.38
  vs 0.34); hybrid − control: −0.06/−0.08 (n.s.). The insertion gain over edge
  comes from dropping pause commits, not from gap timing.
- Hybrid vs control every 2 s / buffer 5 s (same latency 2.35 s, same load
  0.27–0.28): ΔWER −0.29 [−0.70, +0.11] (n.s.), Δdel −0.15 [−0.28, −0.04].
  Trimming only at committed gaps avoids the deletions that a fixed buffer cap
  causes (0.46%).
- Hybrid vs control at the same 3 s fallback: latency −0.92 s [−1.12, −0.69]
  (buffer 15) / −0.62 s [−0.89, −0.30] (buffer 5): gap decodes + gap commits
  buy latency at about the same GPU (0.27 vs 0.28) or +0.05 (vs buffer 5).
- So the hybrid = (drop pause commits → insertions) + (gap timing → latency per
  decode budget, safe trimming → deletions). Its total WER edge over the
  controls is not significant on 20 streams.

## Policy definition: GATE

**GATE: Gap-Aligned decoding with confidence-gated Edge commits.** Policy `gate` (defaults below); same as
`gap_agreement(use_gaps=true, edge_s=0.5, trim_keep_s=2.0, max_wait_s=3.0)`.

State: audio buffer [b, now), committed words C, previous hypothesis H_prev.

1. **Gap detector** (10 ms frames, online): frame is quiet if energy <
   floor + 0.3·(level − floor) (floor/level: slow-moving min/max trackers). A
   *gap* fires when a quiet run reaches g = 150 ms after ≥ 100 ms of speech.
2. **When to decode** (at most every 0.5 s, only if new speech arrived):
   - *gap decode*: a gap started at time t_g → decode [b, t_g + g);
   - *fallback decode*: no decode for W = 3 s → decode [b, now).
   Skip if the buffer holds < 0.3 s of speech and nothing is pending.
3. **What to commit** from hypothesis H (after removing words already in C),
   left to right, stopping at the first word that passes none of:
   - *agreement*: word equals H_prev at the same position (LocalAgreement-2);
   - *edge rule*: p(word) ≥ 0.5 and word ends ≤ decode end − 0.5 s;
   - *gap rule* (gap decodes only): p(word) ≥ 0.5 and word starts before t_g.
4. **Buffer**: after a gap decode that leaves nothing uncommitted, set
   b = t_g − 2 s; otherwise trim as LocalAgreement (15 s cap).
5. **No pause commits** (never commit a whole decode at a pause) and no text
   prompt.

Defaults above are the best of 4 settings on the 20 pilot streams:
WER 2.27%, mean latency 2.35 s, GPU load 0.27 (small.en, GTX 1650 Ti).
To be re-tuned on dev-clean.

## Dev-clean tuning of GATE (configs/dev_tune.toml, started 7 Dec 2026)

dev-clean downloaded; reference timings by `sasr-data pseudo-align` (large-v3-turbo,
first 300 utterances, enough for 20 × 120 s streams). Grid: max_wait {2,3,4} ×
conf {0.5,0.8}, plus edge 1.0 s and gap 80→100 ms variants; baselines LA 1 s,
LA 2 s, edge 2 s conf 0.5 on the same streams.
**Selection rule (fixed before running):** among GATE settings whose dev mean
latency and GPU load are ≤ edge commits' on dev, take the lowest dev WER; ties
within 0.05 go to the lower load. That setting is then the one run on the full
test-clean.

### Dev-clean tuning result (results/dev-small-tune, 20 streams, 4759 words)

| policy | WER | sub | del | ins | mean lat | p90 | load |
|---|---|---|---|---|---|---|---|
| LA 1 s | 3.03 | 2.40 | 0.34 | 0.29 | 2.58 | 3.94 | 0.63 |
| LA 2 s | 2.90 | 2.10 | 0.48 | 0.32 | 4.32 | 6.47 | 0.37 |
| edge 2 s, conf 0.5 | 3.19 | 2.54 | 0.36 | 0.29 | 2.16 | 3.11 | 0.32 |
| GATE wait 2, conf 0.5 | 3.32 | 2.67 | 0.38 | 0.27 | 1.85 | 2.85 | 0.32 |
| **GATE wait 3, conf 0.5** | 3.00 | 2.44 | 0.32 | 0.25 | 2.08 | 3.45 | 0.25 |
| GATE wait 4, conf 0.5 | 3.11 | 2.42 | 0.42 | 0.27 | 2.26 | 3.95 | 0.21 |
| GATE wait 2, conf 0.8 | 2.88 | 2.29 | 0.38 | 0.21 | 2.31 | 4.05 | 0.34 |
| GATE wait 3, conf 0.8 | 2.82 | 2.16 | 0.36 | 0.29 | 2.84 | 5.22 | 0.29 |
| GATE wait 4, conf 0.8 | 2.86 | 2.19 | 0.40 | 0.27 | 3.35 | 6.06 | 0.23 |
| GATE edge 1.0 s | 3.17 | 2.54 | 0.36 | 0.27 | 2.12 | 3.53 | 0.24 |
| GATE gap 100 ms | 3.26 | 2.44 | 0.46 | 0.36 | 1.86 | 3.12 | 0.24 |

Selection rule → **GATE wait 3 s, conf 0.5** (= `gate` defaults, same as the
pilot's pick). Paired bootstrap on dev:
- vs edge: ΔWER −0.19 [−0.61, +0.22], Δlat −0.08 [−0.25, +0.07], Δload −0.07 [−0.09, −0.05]
- vs LA 2 s: ΔWER +0.11 [−0.25, +0.45], Δlat −2.23 s [−2.55, −1.94], Δload −0.12 [−0.15, −0.10]
- vs LA 1 s: ΔWER −0.02 [−0.27, +0.22], Δlat −0.49 s [−0.77, −0.22], Δload −0.38 [−0.40, −0.35]
On dev, edge commits insert few words (0.29%, vs 0.57% on the pilot), so
GATE's insertion advantage does not show here; its GPU saving does.
Next: this setting on the full test-clean (and test-other) with LA 1 s / 2 s
and edge; device-speed sweep (simulated) + one real CPU check.

## Final test: all of test-clean (configs/final_test.toml, 7–8 Dec 2026)

213 streams × ~92 s (5.4 h, 52,829 words). small.en int8, GTX 1650 Ti, measured compute.
Reference timings re-made for all 2,620 utterances (pseudo-align, int8_float16).
GATE uses the defaults chosen on dev; nothing was tuned on test.
Analysis: scripts/explore/final_test.py.

| policy | WER | sub | del | ins | mean lat | p50 | p90 | load |
|---|---|---|---|---|---|---|---|---|
| offline (whole stream) | 2.95 | 2.00 | 0.38 | 0.58 | 57.7 | 54.9 | 106 | 0.05 |
| LA 1 s | 2.88 | 2.15 | 0.35 | 0.37 | 2.71 | 2.21 | 4.45 | 0.64 |
| LA 2 s | 2.81 | 2.09 | 0.41 | 0.31 | 4.30 | 3.84 | 6.40 | 0.38 |
| edge 2 s, conf 0.5 | 3.19 | 2.28 | 0.33 | 0.57 | 2.25 | 2.03 | 3.27 | 0.33 |
| **GATE** | 2.98 | 2.26 | 0.36 | 0.37 | 2.28 | 1.98 | 3.82 | 0.25 |

Paired bootstrap, GATE minus baseline, 95% CI:
- vs edge: ΔWER −0.20 [−0.36, −0.04], Δlat +0.02 [−0.03, +0.09], Δload −0.08 [−0.09, −0.08]
- vs LA 1 s: ΔWER +0.11 [−0.02, +0.24], Δlat −0.44 [−0.52, −0.36], Δload −0.40 [−0.40, −0.39]
- vs LA 2 s: ΔWER +0.17 [+0.03, +0.32], Δlat −2.03 [−2.12, −1.93], Δload −0.13 [−0.14, −0.12]

Reading:
- GATE beats edge commits on WER (fewer insertions: 0.37 vs 0.57) and GPU load
  (−25%), at the same latency.
- Against LA 1 s it is within noise on WER at −0.44 s latency and −62% load.
- Against LA 2 s it costs 0.17 points of WER (significant) for −2 s latency and
  −34% load.
- The extra errors are substitutions (2.26 vs 2.09–2.15): single-decode commits
  (gap and edge rules) that a second decode would have corrected. Insertions
  match LA.
- The claim is a better trade-off, not a free win over LA 2 s. The interim
  checks swung between +0.02 and +0.20 vs LA, so 213 streams were needed.
- One outlier (5683-32866-s0, +17 errors vs LA) includes a 16-word drop after
  "Don't insult me,". A re-trace did not reproduce it because measured compute
  changes decode times.
  - Suspected cause: a decode that skipped audio, followed by the trim after a
    gap decode with nothing pending.
  - Counting drop bursts of ≥5 words vs offline: GATE 4 bursts (45 words),
    LA 1 s 3 (30), LA 2 s 7 (62), edge 3 (29). So this is not a systematic
    GATE failure; it accounts for ~0.03 points.
  - Possible fix: never trim past the last committed word's end minus keep_s.
    It would need a dev check and is not applied.

## Paper draft (8 Dec 2026)

`paper/main.tex` (+ refs.bib, figs, numbers.json from `scripts/paper_numbers.py`).
Held-out check (193 streams, excluding the 20 design streams): vs edge ΔWER
−0.18 [−0.35, −0.01]; vs LA 1 s +0.12 [−0.01, +0.26]; vs LA 2 s +0.19
[+0.04, +0.34]; latency and load unchanged. Not compiled yet (no TeX on this
machine). Open: verify citations, author block, repo URL.

## Paper review round (8 Dec 2026)

Five reviewer agents (citations, cited claims, statistics, paper-vs-code, Interspeech-style
review); every finding re-checked before changing the paper.
- Citations: all real; DEVL title fixed ("Decode Early, Verify Late: ..."), pages/DOIs
  added; added Xing et al. IWSLT 2026 (pause-aligned chunking for SimulST), RealtimeSTT,
  Selfridge et al. 2011.
- Online gap test re-run with a script now in the repo (scripts/explore/gap_cut_online.py,
  results/gap-cut-online.log): last word correct 67.0% random (n=285) vs 89.7% at
  GATE's decode points (n=273). The online detector fires every 3.48 s on test-clean (not 2.7).
- Speaker-cluster bootstrap (10k, scripts/paper_numbers.py): vs Edge+pause ΔWER −0.20
  [−0.38, −0.02] p=.03 (all) but −0.18 [−0.39, +0.02] p=.08 held-out; design streams −0.40.
  vs LA1 +0.11 [−0.02, +0.25] p=.09, Sub +0.11 significant; vs LA2 +0.17 p=.01.
  Holm over 4 WER tests: none significant family-wise. Latency/load robust (p<.001).
- Paper reframed: efficiency result; "Edge 2 s" renamed Edge+pause (our baseline);
  insertion gain = not committing at pauses; no gap-timing-specific benefit shown.
- Disclosed: LA decodes during silence; trim-after-empty-gap-decode word loss; 28 s
  forced commit; run nondeterminism (~0.1 WER per policy on 20 streams).
- Reviewer's top requested experiments: full-test ablations (edge without pause
  commits; GATE without gap timing), MFA timings, SimulStreaming, VAD baselines,
  test-other + spontaneous set, 3 repeated runs.

## Ablations on all of test-clean (started 8 Dec 2026, 12:17)

Run `results/ablation-small-testclean` (configs/ablation_test.toml, log
results/ablation-small-testclean.log), same 213 streams and settings as the
final run, settings fixed before running (the 20-stream pilot control's):

1. Edge without pause commits: `pause_agreement(pause_s=inf, ...)`, otherwise
   Edge+pause. Question: are Edge+pause's extra insertions (0.57 vs 0.37) from
   pause commits?
2. GATE without gap timing: `gap_agreement(use_gaps=false, conf 0.5, edge 0.5)`
   a) every 2 s, buffer <= 5 s (matched decode rate); b) every 3 s, buffer <= 15 s
   (GATE's fallback). Question: does gap timing add anything beyond the commit
   rules and trimming?

Smoke test on 1089-134686-s0 passed (all three run; ~100 s per stream for the
three) -> about 6 h for 213 streams. Analysis: paired speaker bootstrap against
GATE and Edge+pause from results/final-small-testclean, Holm over the new tests;
note that run-to-run variation is ~0.1 WER points per policy.

### Ablation results (all 213 streams, finished 8 Dec 2026 ~18:00)

21 runs (8 streams) overlapped a CPU-heavy analysis script (16:38-16:49), which
inflated their measured compute by 13%; they were deleted and re-run on an idle
machine (original kept in runs.contended.jsonl). Numbers: scripts/ablation_numbers.py
-> results/ablation-numbers.txt, paper/ablation_numbers.json.

| Policy | WER | Sub | Del | Ins | Lat | p90 | Load |
|---|---|---|---|---|---|---|---|
| LA 1 s | 2.88 | 2.15 | 0.35 | 0.37 | 2.71 | 4.45 | 0.64 |
| Edge+pause | 3.19 | 2.28 | 0.33 | 0.57 | 2.25 | 3.27 | 0.33 |
| Edge (no pause commits) | 2.90 | 2.19 | 0.36 | 0.35 | 2.87 | 4.43 | 0.41 |
| NoGap 2 s / buf 5 s | 3.23 | 2.35 | 0.50 | 0.38 | 2.39 | 3.50 | 0.28 |
| NoGap 3 s / buf 15 s | 2.86 | 2.14 | 0.39 | 0.34 | 3.51 | 5.65 | 0.30 |
| GATE | 2.98 | 2.26 | 0.36 | 0.37 | 2.28 | 3.81 | 0.25 |

Paired speaker bootstrap (all streams; Holm over these 6 WER tests):
- Edge - Edge+pause: WER -0.29 [-0.46,-0.12] (Holm .004), ins -0.22, lat +0.62 s, load +0.08.
  Pause commits cause the extra insertions (confirmed; also held-out).
- GATE - Edge: WER +0.09 [-0.05,+0.22] (n.s.), lat -0.60 s, load -0.16 (-39%).
- GATE - NoGap 2 s: WER -0.25 [-0.41,-0.09] (Holm .005; held-out .017), del -0.14,
  lat -0.11 (n.s.), load -0.03 (n.s.). At matched latency gap-aware decoding +
  trimming beats fixed-interval decoding with a 5 s buffer cap; cannot separate
  decode timing from gap-aware trimming.
- GATE - NoGap 3 s: WER +0.12 [-0.01,+0.27] (p .08, Holm .34), lat -1.23 s, load -0.06.
- Edge - LA 1 s: WER +0.02 (n.s.), lat +0.16 (n.s.), load -0.23 (-36%).
- Holm over all 10 WER tests (these 6 + the paper's 4): only GATE-NoGap 2 s and
  Edge-Edge+pause survive (adjusted p ~ .01).

### Paper updated with the ablations (8 Dec 2026)

- Table 1: ablation rows (Edge, no gaps 2 s / 3 s). Table 2: GATE vs each
  ablation; held-out lines moved to the caption (all within 0.03 of the
  full-set deltas except Offline, +0.07).
- Fig. 1 shows the ablations as hollow markers; latency CDF figure dropped for
  space (p90s are in Table 1).
- Results: "Pause commits cause the insertions" and "Gaps help at matched
  latency" replace the 20-stream diagnostic; Holm over all ten WER tests.
- Abstract, contributions and conclusion updated; still 4 pages + references.
- The gap-vs-fixed comparison changes decode timing and trimming together;
  the paper says so and does not split the gain.

## SimulStreaming comparison: pre-registration (8 Dec 2026, before any run)

Target venue: Interspeech. Written before downloading or running anything.

Objectives
1. (Primary, system vs system) GATE on faster-whisper (the final run, unchanged)
   vs SimulStreaming on PyTorch Whisper, same GPU, streams and measured-compute
   clock: WER, mean latency, load.
2. (Policy vs policy) GATE, LA 1 s and SimulStreaming all on PyTorch Whisper
   small.en: is GATE's advantage the policy or the engine?
3. (Generalisation) GATE with its dev-clean settings unchanged on PyTorch
   Whisper: does it keep its standing against LA 1 s?
4. (Cost of attention access) what switching engines costs in compute/latency.

Not trying to establish: GATE better than SimulStreaming in general (one
model, read English, no translation); SimulStreaming's best possible
performance (we do not tune it); which SimulStreaming component matters.

Fixed rules
- SimulStreaming: its own CLI defaults (frame_threshold 25, audio_max_len 30,
  its default min chunk, no prompts), with its VAD controller on
  (--vac, "Recommended" in its README); two variants: greedy (its default,
  beams 1) and beam 5 (matches our runs). CIF last-word model only if an
  official checkpoint exists for small.en; otherwise its code's default
  behaviour. No other tuning.
- GATE and LA 1 s on PyTorch: same settings as the final run (beam 5,
  temperature fallback, no prompt, small.en); GATE's dev-clean settings
  unchanged.
- Compute charged: recogniser (Whisper) time only, as for every other policy;
  VAD time (Silero for SimulStreaming) is not charged but is measured and
  reported.
- Protocol: smoke test on one stream, pilot on the 20 dev-clean streams (to
  catch bugs; no setting changes allowed except bug fixes, which are logged),
  then all 213 test-clean streams in one session with nothing else running.
- Primary test: GATE (faster-whisper) vs SimulStreaming (PyTorch, beam 5), all
  streams, speaker bootstrap 10k; WER, latency, load. Secondary comparisons
  with Holm over all WER tests added.

Setup notes (before any run):
- SimulStreaming cloned at commit 077ea37 (19 Jun 2026) into third_party/.
- CIF last-word checkpoints exist only for multilingual base/small/medium/large-v2
  (backspacetg/simul_whisper), none for small.en -> run without CIF. Its code
  then never trims the last word (always_fire), although its help text says
  the opposite; we run the code as it is.
- SimulStreaming loads Whisper in fp32; GATE and LA on PyTorch also use fp32
  (openai-whisper, fp16=false) so the engine is the same.
- Its defaults: --min-chunk-size 1.2, --vac-chunk-size 0.04, frame_threshold 25,
  audio_max_len 30. With --vac, Whisper runs when >1.2 s of new voiced audio
  has arrived, and the segment is finalised at the end of voice (Silero,
  500 ms silence).
- Separate env .venv-torch (PyTorch cu124); faster-whisper env untouched.

Smoke tests (1 dev-clean stream, 1272-128104-s0) and deviations:
- Bug fixed in our wrapper before the pilot: SimulStreaming emits word pieces
  (" Quil" then "ter" in the next iteration; "." and "'s" as separate pieces).
  The wrapper first scored each piece as a word (WER 8.6%). Pieces without a
  leading space are now merged into the previous word, which is emitted when
  its last piece arrives (simulator.CONTINUES; tests/test_stateful_engine.py).
  After the fix: WER 4.8% (11 sub, 2 del, 0 ins), load 0.35.
- DEVIATION: SimulStreaming beam 5 does not fit on the 4 GB GPU on Windows.
  Without Triton (Linux only) its attention median filter falls back to
  unfold+sort and runs out of memory; with expandable CUDA segments it runs at
  load 2.45 (slower than real time): WER 40.5% (98 deletions), mean latency
  48 s. Beam 5 is therefore dropped; SimulStreaming greedy (its default) is
  the SimulStreaming condition. The paper must say so.
- PyTorch engine is slow on this GPU in fp32: GATE load 0.73 (0.25 on
  faster-whisper), LA 1 s load 1.11 (cannot keep up). Both openai-whisper
  (word-timestamp DTW) and SimulStreaming (median filter) also warn that
  Triton is missing and use slower fallbacks.

Pilot (20 dev-clean streams, finished 8 Dec ~21:45; no errors):

| Engine / policy | WER | Sub | Del | Ins | Lat | Median | p90 | Load |
|---|---|---|---|---|---|---|---|---|
| faster-whisper GATE (dev run) | 3.00 | 2.44 | 0.32 | 0.25 | 2.08 | 1.77 | 3.45 | 0.25 |
| faster-whisper LA 1 s (dev run) | 3.03 | 2.40 | 0.34 | 0.29 | 2.58 | 2.19 | 3.94 | 0.63 |
| PyTorch GATE | 2.94 | 2.33 | 0.38 | 0.23 | 4.18 | 2.88 | 5.88 | 0.66 |
| PyTorch LA 1 s | 2.96 | 2.12 | 0.61 | 0.23 | 9.28 | 6.49 | 20.4 | 1.03 |
| PyTorch SimulStreaming (greedy) | 3.66 | 2.88 | 0.40 | 0.38 | 2.52 | 1.50 | 2.21 | 0.42 |

- SimulStreaming outlier, 1673-143396-s0: mean latency 17.4 s (others
  1.4-1.6 s). Traced: its Silero VAD never sees 500 ms of silence, so the
  segment is never finalised; the buffer reaches audio_max_len (30 s) and
  each infer on a full buffer takes 1.7-31 s, so the engine falls behind and
  latency cascades (max 56 s). Same behaviour as its own simulation loop; not
  a wrapper bug. Kept as is (pre-registered: no tuning).
- Not a bug, so the full run uses the pilot settings unchanged.

POST-HOC addition (decided after the pilot, user approved 8 Dec): GATE with
greedy decoding on PyTorch (configs/torch_final_gate_greedy.toml; beam_size 1
-> openai-whisper GreedyDecoder; temperature fallback unchanged), to separate
the decoding mode from the policy in the PyTorch comparison, since
SimulStreaming runs greedy. Runs after the pre-registered runs; reported as
post-hoc.

### SimulStreaming comparison: final results (9 Dec 2026)
All runs finished cleanly (Simul 213, GATE+LA1 pt beam 5 426, GATE pt greedy 213). Bootstrap run on an idle
machine: `scripts/simul_numbers.py` -> `results/simul-numbers.txt`, `paper/simul_numbers.json`.
Holm over the four WER tests.
- Primary, GATE fw vs Simul pt greedy: WER -0.31 [-0.52,-0.10], Holm p=.007; median latency +0.44 s,
  p90 +1.64 s (both p<.001); mean latency +0.40 n.s. (Simul has 2 collapsed streams); load -0.17 (p<.001).
- GATE pt beam 5 vs Simul: WER -0.31, Holm p<.001; median +1.80 s, load +0.27.
- GATE pt vs LA1 pt: WER +0.09 n.s.; median -2.90 s, p90 -9.5 s, load -0.35 (LA1 pt load 1.03, 57 streams with mean > 10 s).
- Post-hoc GATE pt greedy vs Simul: WER -0.16 [-0.34,+0.01], p=.065, Holm .13 (n.s.); median +1.11 s,
  p90 +4.65 s, load +0.09. Greedy costs GATE 0.16 WER (2.98 -> 3.14).

### PyTorch cost profile (9 Dec 2026): scripts/profile_torch.py -> results/profile-torch.log
Greedy GATE, fp32, first 4 test-clean streams (391 s, 152 calls, mean window 7.0 s). Profile load 0.63
(full run on the same streams 0.54; shares, not absolutes, are what matter). Decode passes 79% of time
(1.27 per call: fallbacks), word-timestamp alignment 20% (of which 17% points is a second encoder pass).
Replay of identical windows: no word timestamps -15%, no temperature fallback -29%, fp16 2.4x SLOWER on this GPU.
SimulStreaming infer(): one encoder pass, KV-cached decoding, no fallback (checked in simul_whisper.py).
Paper rewritten around the narrower claim (title, abstract, contribution 4, Sec. "Second engine and
SimulStreaming", Table 3, limitations, conclusion).

### Expert review round 3 (9 Dec 2026): Interspeech reviewer, statistician, systems engineer
Verdict: borderline as it stood; all table cells verified against sources. Applied:
- Pre-registration described correctly (written before any run, not after the pilot); deviations listed
  (beam-5 primary dropped after a SMOKE TEST, greedy GATE post hoc, medians added to planned means).
- "Greedy" GATE relabelled "greedy+fb": it keeps temperature fallback (best_of 5), SimulStreaming has none.
- Table 3: Mean column and dMean added; primary dMean +0.40 [-0.12,+0.72] p=.14 n.s. stated.
- CIF consequence stated (last word never trimmed); GATE's edge is mostly substitutions, may shrink with CIF.
- Table 2 rebuilt: one line per test with WER CI, p and Holm-10 p_H (scripts/holm_family.py -> paper/holm10.json,
  computed from stored p-values; matches .009/.006). Uncorrected-only results now say so.
- Non-significance no longer worded as equivalence ("matches", "same WER" removed); sign fix in NoGap 2 s CI;
  coverage 95.9-96.6%; call cost 0.23 s + 0.045 s/s; profile caveats; "suspect" 16 lost words; contributions
  (2),(4) and abstract reworded; related work fixed (SimulStreaming additions; Whisper-Streaming VAD mode).
- Still 4 pages + references, no overfull boxes.
BUG FOUND (engineer): simulator moved a SimulStreaming word's emit time when a later piece was punctuation only
("Mr" then "."), overstating its latency. Fixed in src/sasr/simulator.py (emit time moves only if the
normalised word changes) + regression test. run.py now logs uncharged_engine_s (Silero/wrapper time) and,
with run.save_emitted, every emitted word with its time. Re-run config ready, NOT launched (needs user OK):
configs/torch_final_simul_beam1_fix.toml. Until re-run, SimulStreaming latencies in Table 3 are biased upward.
Pre-registered "VAD time measured and reported" is not yet done (re-run logs it).
Open: Interspeech double-blind? (author block currently present) - user to decide.

### SimulStreaming re-run with the emit-time fix (9 Dec 2026)
Run: results/final-torch-simul-beam1-fix (213 streams, save_emitted on). Stats: scripts/simul_numbers.py ->
results/simul-numbers.txt, paper/simul_numbers.json (pre-fix copies: results/simul-numbers-prefix.txt,
results/simul_numbers-prefix.json; paper before edit: results/main-before-simulfix.tex).
- SimulStreaming: WER 3.29 -> 3.22 (run-to-run variation, measured compute), median 1.54 -> 1.48 s,
  p90 2.17 -> 2.08 s, p99 3.1 -> 3.0 s, mean 1.87 (unchanged: dominated by one stream, now 45 s), slow 2 -> 1.
- Primary GATE fw - Simul: dWER -0.31 -> -0.23 [-0.42,-0.04], Holm p .007 -> .047 (still significant, barely);
  dMed +0.44 -> +0.50; dMean +0.40 [-0.26,+0.78] p=.17 n.s.
- GATE pt - Simul: dWER -0.23, Holm .014. GATE pt - LA1 pt: Holm .19 -> .37 (Holm order changed).
- Post-hoc greedy+fb - Simul: dWER -0.16 -> -0.08 [-0.25,+0.08], Holm .37; dMed +1.17.
- Pre-registered VAD time: Silero/wrapper uncharged time = 1.8% of real time (4.5% of SimulStreaming's
  charged load 0.41; per stream 1.8-2.5%). Reported in Sec. 7 setup.
Table 3, abstract (0.23 points) and Sec. 7 text updated; 4 pages + references.

### Noise/echo robustness of the gap cue (started 9 Dec 2026)
scripts/explore/gap_cut_noise.py -> results/gap-cut-noise.{jsonl,log}. First test-clean stream per speaker
(40 streams, 1.24 h). Synthetic noise only (white, speech-shaped from dev-clean LTASS, 8-talker dev-clean
babble) at 20/10/5 dB, echo RT60 0.3/0.6 s (Polack model, DRR 0 dB) alone and + babble 10 dB.
Diagnostic only, nothing tuned. Clean on these 40 streams: random 61.7% (n=600), gap 93.4% (n=593).

### AMI protocol (written 9 Dec 2026, BEFORE any AMI audio is decoded)
Question (user): does GATE work on natural conversation? Out-of-domain check; nothing is tuned on AMI.
Data: AMI meeting corpus (CC BY 4.0, official Edinburgh mirror, data/ami/download.sh, ~5 GB), standard
full-corpus ASR test partition: EN2002a-d, ES2004a-d, IS1009a-d, TS3003a-d. Manual annotations 1.6.2,
forced-aligned word times (better than our LibriSpeech pseudo-alignment; absolute latencies are therefore
not comparable across corpora, paired differences are).
Streams (src/sasr/ami.py, chosen from annotations only): each meeting cut into consecutive 120 s windows;
per speaker, windows where that speaker has >= 60 reference words are eligible; one drawn at random
(seed 0), distinct within a meeting. Result: 60 streams, 2.0 h, 16 speakers (3 speakers have no eligible
window: IS1009a B, TS3003a B, TS3003a C).
  ihm: speaker's own headset, reference = that speaker's words (others' crosstalk is not in the reference)
  sdm: Array1-01, same windows, reference = all speakers' words by start time (overlap hurts all policies)
Reference: <w> elements minus punctuation and words marked truncated; fillers kept (Whisper normaliser
drops hmm/mm/uh/um on both sides). Only words entirely inside the window.
Policies (configs/ami_ihm.toml, configs/ami_sdm.toml): GATE, LA 1 s, LA 2 s, Offline; faster-whisper
small.en, all settings exactly as configs/final_test.toml. One run each.
Tests: per mic, GATE - LA 1 s and GATE - LA 2 s; WER, mean latency (planned), median, p90, load; paired
speaker bootstrap (16 speakers = clusters; for sdm the cluster is the speaker whose window it is; speakers
recur within a meeting series, so CIs may be optimistic), 10,000 resamples; Holm over the 4 WER tests.
Also reported: GATE decodes per minute (how often gaps fire), Offline WER as the engine's ceiling.
Predictions (stated in chat before running): ihm - GATE keeps lower latency and load than LA with WER not
significantly different, advantage smaller than on LibriSpeech; sdm - advantage largely lost, GATE may be
less accurate (echo/crosstalk fill gaps; false gaps commit cut words). Results are reported either way.
Noise/echo results (results/gap-cut-noise.log; speaker bootstrap, 40 speakers). Gap-minus-random advantage
in "last word correct": clean +31.8 [+27.9,+35.6]; white 20/10/5 dB +25.7/+14.3/+5.0 (5 dB CI [+0.2,+9.7]);
speech-shaped +28.3/+20.7/+12.2; babble +28.0/+23.8/+19.9; echo 0.3/0.6 s alone +32.3/+33.0 (no loss);
echo+babble 10 dB +22.8/+20.5. Advantage stays positive everywhere. Stationary noise is the worst case:
detector fires far more often (white 10 dB 44 gaps/min vs 17.5 clean; 86% not near a clean gap) = false gaps.
Babble makes it fire LESS (10 gaps/min at 5 dB) but the gaps it finds stay useful. My prediction that echo
would hurt most was WRONG for this synthetic echo (DRR 0 dB, no early reflections, babble not reverberated).
AMI reference fix before any analysis (9 Dec, 20:15): the first IHM stream showed the reference still had
HTML entities (you&#39;ve) and AMI's spelled-letter notation (T_V_, L_C_D_). Now decoded and joined as in the
standard AMI preparation (src/sasr/ami.py, test updated). The one-stream run is kept aside in
results/ami-ihm-entitybug and not used. IHM references include fillers but not other speakers' crosstalk,
so crosstalk transcribed from the headset counts as insertions for every policy (first stream: 51 ins).

AMI IHM scoring problem, found at 58/60 IHM streams (9 Dec, ~22:35), before any SDM decode or analysis script:
each headset also picks up the other speakers, and Whisper transcribes them. The IHM reference has only the
wearer's words, so the other speakers' words are scored as insertions. Offline WER is 61.9%, 50.9 points of it
insertions; on some streams the hypothesis has 3-4x as many words as the reference, with few substitutions.
So the channel mapping is right and the reference is incomplete for this audio. My protocol error: standard AMI
IHM scoring uses the wearer's own segmented utterances, not continuous 120 s windows. IHM WER, as scored, measures
how much crosstalk each policy lets through, not recognition accuracy. Own-speaker errors (sub+del), pooled:
GATE 11.3, LA1 10.5, LA2 11.1, offline 11.0. Insertions: GATE 70.1, LA1 59.1, LA2 56.8, offline 50.9.
Latency and load are unaffected: GATE mean 2.56 s / load 0.29, LA1 2.54 / 0.55, LA2 4.50 / 0.31.
SDM is unaffected because its reference holds all speakers' words. Clean-audio fix proposed, not yet done:
the Mix-Headset recording, scored against all speakers' words. No GATE parameter is changed either way.

AMI Mix-Headset run added (9 Dec, before any Mix-Headset decode): configs/ami_mix.toml, mic = "mix" in
src/sasr/ami.py. Same 60 windows, same settings, audio = Mix-Headset (sum of all headsets),
reference = all speakers' words (as for sdm). This is the clean-audio test of natural conversation.
scripts/ami_numbers.py now covers ihm, sdm, mix, with Holm over all six GATE-LA WER tests.
Prediction, written after seeing IHM latency/load and insertions but no mix or sdm result: latency and
load as on IHM (GATE about LA 1 s latency at about half its compute; about 2 s faster than LA 2 s at
similar compute). WER: GATE no better than LA, possibly worse, because GATE commits after one decode and
overlapping talk leaves fewer clean gaps.

EXPERIMENT FREEZE (decided 9 Dec, ~23:50, by the author): no new experiments after the AMI Mix-Headset
run (configs/ami_mix.toml). Out of scope for this paper: a new gap detector (e.g. a neural VAD),
new datasets, models or GATE variants, and any tuning on AMI. The noise/echo and AMI results are used
only to scope the claim (close-talk speech; far-field and stationary-noise failures reported). Remaining
work is paper work only: robustness paragraph or small table within 4 pages, Limitations, abstract
wording, anonymity for double-blind review, repository URL. Only exception: fixing a bug found in
existing code or scoring, logged here.

arXiv preparation (9 Dec): scripts/make_arxiv.py builds the source package (comments stripped,
bibliography inlined, publishability checks, standalone compile); checklist in paper/ARXIV.md.
Test build deferred until the AMI runs finish (no compiles during measured runs).

10 Dec: the laptop restarted at about 01:28 during the Mix-Headset run, after 42 of 240 records (all valid).
Resumed at 10:40 with the runner's resume (existing (stream, policy) pairs skipped, nothing re-decoded).
Stream MEE073-EN2002cC-01800-mix has GATE and LA 1 s from before the restart and LA 2 s and offline after.

AMI RESULTS (10 Dec, 12:35; scripts/ami_numbers.py -> results/ami-numbers.txt). 60 streams x 120 s per mic.
Paired speaker bootstrap, Holm over the six GATE-LA WER tests.
  mix (clean close-talk conversation, all speakers' words):
    GATE 23.96 WER, mean/med lat 3.25/2.56 s, load 0.26; LA1 23.55, 2.64/2.26, 0.55; LA2 23.78, 5.00/4.10, 0.32; offline 24.79.
    GATE-LA1: WER +0.41 [-0.31,+1.13] Holm .83; lat +0.61 [+0.39,+0.82]; med +0.30; p90 +2.02; load -0.29.
    GATE-LA2: WER +0.18 n.s.; lat -1.75 [-2.08,-1.46]; load -0.055.
  sdm (far field): GATE 31.30, 4.78/3.59 s, 0.25; LA1 29.98, 2.89/2.37, 0.55; LA2 30.87, 5.75/4.43, 0.32; offline 30.32.
    GATE-LA1: WER +1.33 [+0.33,+2.37] Holm .028 (deletions +2.2); lat +1.89; load -0.29.
    GATE-LA2: WER +0.43 n.s.; lat -0.97 [-1.37,-0.51]; load -0.07.
  ihm (crosstalk-confounded WER, see 9 Dec note): GATE-LA1 WER +13.1 (insertions +12.4), lat +0.00, load -0.25;
    GATE-LA2 WER +15.1, lat -1.94, load -0.01.
Against the predictions:
  ihm "lower latency and load than LA, WER n.s.": load yes; latency equal to LA1 (not lower), lower than LA2;
    WER significantly worse, through crosstalk insertions (scoring confound, but a real single-decode weakness).
  sdm "advantage largely lost, GATE may be less accurate": confirmed against LA1 (slower by 1.9 s, +1.3 WER).
  mix "latency as on ihm; WER no better than LA": WER confirmed (n.s.); latency wrong against LA1
    (0.61 s slower, not equal), right against LA2 (1.75 s faster at lower load).
Summary: in every condition GATE is faster than LA 2 s at lower load, with WER not significantly different where
the scoring is valid (sdm, mix). Against LA 1 s it halves compute; it is faster on read speech (-0.44 s),
equal on single headsets, slower in multi-party audio (+0.6 s clean, +1.9 s far field).

Paper updated with noise and AMI results (10 Dec): new Section 8 "Noise and conversation" with Table 4
(AMI mix and SDM), the headset deviation stated, abstract, contributions, Limitations and Conclusion
rescoped (latency gain over LA 1 s holds for read speech, not meetings; faster than LA 2 s everywhere).
The cause of the meeting latency loss is reported as not isolated (mix decode rate 29.9/min vs 28.0
on test-clean, so not simply missing gaps). Text tightened throughout to fit 4 pages + references;
the "Where GATE's PyTorch cost goes" paragraph was removed for space. New reference: carletta2005ami (verify).

### Pre-publication review (10 Dec 2026): numbers audit, methodology review, citation check
Three independent reviewer agents; every finding checked against the sources before changing the paper.
- Numbers: 4 errors fixed (latency/load "p<0.001" claim false vs no gaps 2 s; Table 4 LA 1 s mix WER 23.5
  not 23.6 and offline SDM latency 63.8 not 63.9 (double rounding); greedy GATE vs SimulStreaming p90 4.7
  not 4.8). Table 2 caption: held-out exceptions reworded, bold defined for WER.
- Methodology: AMI wording corrected (Mix condition added after IHM decoding, now stated with the planned
  IHM result +13.1 WER [7.2, 20.7]); SimulStreaming re-run disclosed (WER 3.29 -> 3.22); "each ran once"
  corrected; latency defined as over correctly recognised words (as the code does); timing-bias argument
  made exact; "matches" claims replaced by n.s. wording; "no gaps 3 s closes most of the gap" corrected
  (it is 0.12 more accurate than GATE, n.s., but slower); "design streams" named; AMI CI caveat (16
  speakers, 4 per series); SimulStreaming cross-engine result labelled system-level, same-engine first in
  the abstract; claim narrowed to "cheapest operating point among internals-free policies tested".
- Citations: all 17 entries verified. DEVL's 10.72% vs 3.45% no longer cited as an LA-vs-offline gap
  (DEVL attributes it to decoding settings). Added Ma et al. 2020 (computation-aware latency) and the
  Scout Network (trained word-boundary decoding trigger); novelty claim narrowed to training-free;
  Whisper-Streaming's VAD mode named. Repository URL added to the conclusion.

### External review (ChatGPT, 20 points; 10 Dec 2026), checked before acting. Freeze kept: no new decodes.
New analyses of existing logs (scripts/review_checks.py -> results/review-checks.txt):
- Latency over words recognised correctly by BOTH policies (stored latencies mapped back to reference
  words by re-running the alignment; 0 of 1065 count mismatches): GATE - LA 1 s -0.439 s [-0.559, -0.318]
  over 50,592 common words (paper's pooled -0.44 s), GATE - LA 2 s -2.02, GATE - Edge+pause +0.02 n.s.
  -> the latency gain is not a word-selection effect (points 7, 8 partly).
- Gap-window metric variants, 40-stream clean set (gap-cut-noise.jsonl): exact last word gap 48.1% vs random
  30.7%; last two 93.4 vs 61.7; last word anywhere in the window 94.4 vs 71.2 -> the advantage is not an
  artefact of the last-two tolerance (point 3). Low exact rates in both arms are consistent with the
  pseudo-alignment putting the next word's start inside the gap.
Paper changes: those two results; "commits are final, so WER counts irreversible errors: GATE within +0.03
[-0.17, +0.23] of offline" (points 1, 4); CI bounds GATE's WER cost vs LA 1 s at 0.25 points (point 6);
word probability = faster-whisper's mean token probability, uncalibrated (13); empty-gap-decode loss
quantified, 0.03% of words (14); Limitations list of what was not measured (revision rates, gap
precision/recall, full noise runs, buffer-rule sweeps, agreement/confidence-gate ablations, live run).
Not changed, with reasons: 5 (all-213 primary was the protocol; held-out within 0.03 and reported),
9 (AMI is the conversational test), 15 (already split policy vs system level; the critique's "beam-5
GATE ran out of memory" is wrong, that was SimulStreaming), 20 (conclusion already scoped).
Needs new experiments, frozen: 2, 11, 12, 16, 17, 18, 19, and commit-revision rates (1, 4).

### Second external review (162 points, 10 Dec 2026), checked before acting. Freeze kept.
Most points repeat the first review (already handled) or need new experiments (listed in Limitations).
New measurement: GATE's gap detector costs 0.09% of real time on one CPU thread (scripts/detector_cost.py
-> results/detector-cost.txt; 40 streams, 1.02 h), vs SimulStreaming's VAD 1.8%: the uncharged detector
does not affect the compute comparison (point 79). Text changes: contributions name the new element
(decoding at short inter-word gaps; commit rules adapt LocalAgreement and AlignAtt's edge criterion)
(points 2, 4, 5, 161); output is committed words only, never revised (139-145); Holm p_H confirmatory,
unadjusted p descriptive (55, 56); word probability = arithmetic mean of token probabilities (29, 30);
Limitations list extended (interim-hypothesis changes, commit-type shares, confidence calibration).
Not changed: points already handled (held-out reporting, non-inferiority bound, paired-word latency,
gap-metric variants, SimulStreaming policy vs system level, AMI as conversational test, scope wording),
point 11 (both window-test arms use identical 4 s windows, so context length is controlled), and
reproducibility points 147-153 (configs, per-stream runs.jsonl, scripts per table, and the 21 re-runs in
results/ablation-small-testclean/runs.contended.jsonl are all in the repository).
