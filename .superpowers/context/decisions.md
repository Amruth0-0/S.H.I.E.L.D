# Decisions Log

Design decisions that changed the system after the original plan, with the
evidence behind each one. Newest last. Each entry names the pull request that
implemented it; measurements come from committed scripts (`backend/evaluation/`,
`shield_models/`), run on an Intel Core i5-1155G7 laptop unless stated.

| # | Date | Decision | PR |
|---|------|----------|----|
| D1 | 2026-10-08 | Real models on the live path; mock pipeline only by explicit opt-in | #43 |
| D2 | 2026-10-08 | SER v2: wav2vec2 single-file ONNX, temperature 1.0 | #46, #48, #51 |
| D3 | 2026-10-08 | Fabricated metrics removed; model card states only measured numbers | #47 |
| D4 | 2026-10-09 | Tiered decision engine: allow / warn / mask / mute | #49 |
| D5 | 2026-10-09 | Test-only CI on every PR; no deployment pipeline | #52 |
| D6 | 2026-10-09 | Intercepted audio routed to a selectable output device | #53 |
| D7 | 2026-10-09 | Bounded Whisper decoding | #55 |
| D8 | 2026-10-09 | Keep the 2.0 s delay buffer (raised to 3.0 s in D19) | #54 |
| D9 | 2026-10-09 | Live test set built from public corpora, not team recordings | #56 |
| D10 | 2026-10-10 | Transcripts not logged; optional retention; offline model cache | #57 |
| D11 | 2026-10-10 | Utterance-aware ASR windows and a Whisper hallucination guard | #58 |
| D12 | 2026-10-09 | Out of scope: deployment (#30), multilingual support | — |
| D13 | 2026-10-10 | faster-whisper tiny.en int8 as the default ASR engine (base.en since D26) | — |
| D14 | 2026-10-11 | SER scores a 1.5 s window per chunk; trigger threshold 0.60 | #67 |
| D15 | 2026-10-11 | Operating point: SER threshold 0.50, offensive threshold kept at 0.50 | #69 |
| D16 | 2026-10-11 | Calm-speech ASR fallback and toxicity-first mask, both opt-in (fallback on by default since D19) | #71 |
| D17 | 2026-10-11 | Crop-trained SER head shipped as an option, not the default | #70 |
| D18 | 2026-10-21 | Recall-oriented toxicity re-train (`spoken_v2`) shipped as an option; fails the D15 rule, `spoken` stays the default | — |
| D19 | 2026-10-11 | Defaults: calm-speech fallback `idle`, 3 s delay buffer | — |
| D20 | 2026-10-13 | Phase 2 multi-source toxicity rebuild added as an option (`phase2`), not the default | — |
| D21 | 2026-10-17 | WebRTC VAD (mode 0) replaces the silent fixed-RMS fallback; adaptive energy fallback; Whisper input normalization kept off | — |
| D22 | 2026-10-20 | Live transcript: every transcribed utterance sent as a `transcript` line; `PIPELINE_TRANSCRIBE_ALL` opt-in; clean lines not stored; hallucination guard unchanged | — |
| D23 | 2026-10-20 | Streaming partial transcripts (`PIPELINE_PARTIAL_ASR`) shipped as an option, off by default | — |
| D24 | 2026-10-20 | Binary SER aggression gate trained with CREMA-D becomes the default SER head (`binary`, 1.0 s window, threshold 0.85) | — |
| D26 | 2026-10-25 | faster-whisper `base.en` int8 replaces `tiny.en` as the default ASR model now that the buffer is 3 s | — |

---

## D1. Real models on the live path

**Decision.** `PIPELINE_MODE` defaults to `real`; the deterministic mocks are used
only when a test or frontend developer opts in with `PIPELINE_MODE=mock`.

**Why.** The audit of 2026-10-08 found the WebSocket path was running mocks, so no
live number could be trusted. `GET /health` now reports which implementation of
each stage is loaded.

## D2. SER v2 as one ONNX file at T = 1.0

**Decision.** Speech emotion recognition uses `ser_w2v_full_int8.onnx`
(wav2vec2-base layer 3 + MLP head, waveform in, 7 emotion probabilities out),
calibrated at temperature 1.0 (`PIPELINE_SER_TEMPERATURE="degraded"`). A chunk
triggers ASR when P(angry) + P(disgust) + P(fearful) ≥ 0.40 (the calibrated
`anger_threshold` in `ser_w2v_meta.json`).

**Why.** The earlier two-file export required a separate feature extractor at run
time. The trigger threshold was tuned at T = 1.0, and the live path cannot tell
clean from degraded audio, so the two settings must change together. A merge in
#49 reverted the temperature by mistake; #51 restored it.

**Latency.** SER costs 32–46 ms per 0.5 s chunk (p50) on the demo laptop
(`delay-buffer-intercept.md`).

## D3. Only measured numbers

**Decision.** Training metrics that were not produced by a committed script were
removed. `shield_models/exported/model_card.md` lists only measured results, and
`live_eval.py` records the size and SHA-256 of every model file it ran with.

## D4. Tiered decision engine

**Decision.** A fusion score `0.4 × emotion + 0.6 × P(toxic)` maps to four actions
(`backend/pipeline/decision_engine.py`):

| Toxicity label | Fusion ≥ 0.70 | Fusion ≥ 0.55 | Otherwise |
|----------------|---------------|---------------|-----------|
| toxic (P ≥ 0.70) | mute | mask | warn |
| offensive (P ≥ 0.50) | mask | mask | warn |
| safe, emotion triggered | warn | warn | warn |

Text-only requests (`/analyze-text`) have no emotion, so fusion is P(toxic) and a
safe label gives `allow`. `PIPELINE_THRESHOLDS_FILE` can replace the mute
threshold with a calibrated `fusion_theta`.

## D5. Test-only CI

**Decision.** `.github/workflows/ci.yml` runs backend and ML pytest, the frontend
type check, vitest and build, and `cargo test` on pull requests. Since
2026-10-10, each job runs only when its area changed, and there is no second run
on push to `main`. It does not deploy and does not fetch Git LFS weights (tests
needing them are skipped).

**Why.** Two merges in a row broke `main` on 2026-10-09. Branch protection is
configured but not enforced on a private repository without GitHub Pro, so the
team rule is: never merge on a red check.

## D6. Selectable output device for intercepted audio

**Decision.** The shell can play the censored stream to a chosen output device.
On Linux `scripts/setup_virtual_sink.sh` creates a PipeWire/PulseAudio null sink;
on Windows and macOS the user installs VB-Cable or BlackHole.

**Why.** Without a second virtual device, a remote caller would hear the raw
microphone rather than the moderated audio.

## D7. Bounded Whisper decoding

**Decision.** Whisper runs with `language="en"`, `temperature=0.0` and
`condition_on_previous_text=False`.

**Why.** With default settings, Whisper detects the language and retries a failed
decode at up to six temperatures, sometimes until the 5 s ASR timeout. On the
synthetic benchmark, decision latency p95 fell from 4.8 s to 331 ms.

## D8. Keep the 2.0 s delay buffer

**Decision.** The shell holds audio for 2.0 s before playback (Issue #4 had assumed
3–5 s).

**Evidence.** `backend/evaluation/decision_latency.py` on the team's first speech
recordings (52 clips, one speaker, since discarded under D9) gave a decision
latency of p50 334 ms and p95 421 ms. 98.9% of decisions arrived within 2.0 s and
97% of each flagged range could still be muted. To be re-measured on the public
test set before the paper.

**Update 2026-10-10.** With utterance windows (D11), real speech (284 MuTox clips)
gives p50 769 ms and p95 990 ms. 99.3% of decisions still arrive within 2.0 s,
but only 57% of each flagged range can still be muted at 2.0 s, against 81% at
3.0 s and 96% at 4.0 s (`delay-buffer-intercept.md`). The buffer length is open
again; re-measure with faster-whisper (D13) before deciding.

**Update 2026-10-11.** Re-measured with faster-whisper and the D14/D15 SER gate
(D16 latency table): 46% of a flagged range is still muteable at 2.0 s and 73% at
3.0 s. The default is now **3.0 s** (D19).

**Trade-off.** A decision covers the audio of its ASR window. At 2.0 s, the start
of a long flagged phrase may already have played; only the part still in the
buffer can be masked or muted.

## D9. Public corpora as the live test set

**Decision.** The frozen live test set is 584 clips built by
`backend/evaluation/public_test_set.py`:

- **CREMA-D:** 300 acted clips from 50 actors, clean sentences, six emotions (ODbL).
- **MuTox English devtest:** 284 natural web-audio clips, 134 toxic and 150 clean,
  from 281 sources (MIT).

Every clip is traced to its source in `sources.csv`. Nothing is trained or tuned on
this set.

**Why.** The team recordings were a single speaker on one microphone, and their
scripted insults were easy for the classifier. Public corpora give many speakers,
natural toxicity and a licence that allows reporting.

## D10. Transcript privacy, offline models

**Decision.**
- Transcript text is never logged at INFO; `LOG_TRANSCRIPTS=true` adds it at DEBUG
  for local debugging only.
- `TRANSCRIPT_RETENTION_DAYS` blanks stored transcripts after N days. The default is
  to keep them until their session is deleted.
- `scripts/fetch_models.sh` fills a local cache with the Whisper weights and the
  tokenizer, so a demo runs without internet.
- Runtime and dev requirements are pinned separately.

## D11. Utterance-aware ASR windows

**Decision.** `PIPELINE_ASR_SEGMENTATION="utterance"` (default) transcribes whole
utterances instead of fixed 1 s windows:
- an utterance ends after 0.5 s of silence, or is cut at 4 s with 0.5 s overlap;
- it reaches Whisper only if at least one of its chunks triggered SER.

A hallucination guard drops Whisper output that is repetitive, low-confidence or
likely non-speech, and the toxicity stage is skipped for it. Set `debounce` to
restore the legacy windows.

**Why.** Fixed windows split sentences:
- On CREMA-D, five clean sentences were muted because a fragment such as "what this
  is about" was transcribed as an expletive.
- On MuTox, toxicity F1 fell from 0.63 on whole-clip transcripts to 0.49 through
  the pipeline.
- One Whisper hallucination ("H-H-H…") was classified as toxic and muted.

**Result.** On the same 584 clips:
- live-pipeline toxicity F1 rose from 0.49 to 0.60;
- false mutes on CREMA-D fell from 5 to 0;
- compute savings rose from about 80% to 88% (`results-and-limitations.md`).

**Cost.** A decision now waits for the end of the utterance (up to 4 s), which
interacts with D8.

## D12. Scope

Deployment (Issue #30) and multilingual moderation are out of scope for this
release. The system is English-only and runs locally.

## D13. faster-whisper `tiny.en` (int8) as the ASR engine

**Decision.** `ASR_ENGINE="faster"` (default) runs Whisper `tiny.en` on
CTranslate2 through `faster-whisper`, int8 on CPU, with the bounded decoding of
D7 plus `beam_size=1`. `ASR_ENGINE="openai"` restores openai-whisper `tiny`.

**Why.** Since D11 a decision waits for the end of the utterance, so Whisper
time decides whether the 2 s buffer (D8) can still mute in time.
`backend/evaluation/asr_benchmark.py` on the 584-clip live test set (D9;
whole-clip transcription, reporting only):

| Engine | WER | CREMA-D | MuTox | p50 ms | p95 ms | Guard-rejected |
|---|---|---|---|---|---|---|
| openai-whisper `tiny` (before) | 12.2% | 12.0% | 12.3% | 735 | 1 151 | 3 |
| **faster-whisper `tiny.en` int8** | **9.4%** | **6.6%** | **10.9%** | **597** | **915** | 0 |
| faster-whisper `base.en` int8 | 7.8% | 4.2% | 9.7% | 1 163 | 1 717 | 1 |

Intel i5-1155G7 (4 cores / 8 threads), 4 threads per call, engines interleaved
clip by clip, run at `nice 10` while another evaluation kept the load average
at 6–9 — absolute latencies are inflated, the comparison is not. `tiny.en`
is 19% faster at p50 and 20% at p95 and cuts WER by 2.8 points; `base.en` is
the most accurate but 1.6× slower than the old engine, too slow for the
delay buffer on this CPU.

**End to end (2026-10-11).** `live_eval.py` on the same 584 clips and
`decision_latency.py` on the 1 480 s `natural_clean+natural_toxic` concatenation
(D8), both engines from cae248a (before D14, so the SER gate is the 0.5 s
chunk at 0.40), run back to back at `nice 10` (reporting only, nothing tuned):

| Engine | Pipeline tox F1 | Expected-action acc. | WER | ASR p50 / p95 ms | Decision latency p50 / p95 ms | In time at 2.0 s |
|---|---|---|---|---|---|---|
| openai-whisper `tiny` | 0.603 | 0.760 | 12.2% | 492 / 678 | 1 855 / 2 949 | 57.3% |
| **faster-whisper `tiny.en` int8** | **0.616** | **0.765** | **9.4%** | **472 / 588** | **1 212 / 1 655** | **97.9%** |

The openai run reproduces the 2026-10-10 baseline exactly (F1 0.603, WER 12.2%,
88% compute savings, the same 639 ASR calls). The SER gate is untouched, so
trigger rate and savings are identical; whole-clip ASR F1 rose from 0.632 to
0.657 and ASR max fell from 3.5 s to 0.7 s. Same i5-1155G7, but another
session's training job (nice 19, about two threads) ran throughout: load
average 6–9 for `live_eval`, 7–10 for the faster latency run and 10–11 for
the openai one. Decision latency is load sensitive (unloaded on 2026-10-10:
openai p50 769 ms, 99.3% in time), so the latency gap is partly load; the
direction and the shorter ASR tail are not. Guard thresholds unchanged.

---

## D14. SER on a 1.5 s window, threshold 0.60

**Decision.** Each live 0.5 s speech chunk (still every 250 ms) is scored on
the last 1.5 s of audio ending at the chunk (`PIPELINE_SER_WINDOW_SECONDS`),
and fires when max P(angry, disgust, fearful) ≥ 0.60
(`PIPELINE_SER_AGGRESSION_THRESHOLD`). The model is unchanged.

**Why.** On 0.5 s chunks the gate fired on almost all speech: 88% of the frozen
test clips, and 68% of calm CREMA-D sentences got `warn`. On the validation split,
replayed through the live chunking (`shield_models/ser/live_trigger.py`, table
in `inference-pipeline.md`):

| Setting | False trigger, calm utterances (clean / degraded) | Recall, angry/disgust/fearful (clean / degraded) |
|---|---|---|
| Shipped: 0.5 s, threshold 0.40 | 77.9% / 89.3% | 99.5% / 98.5% |
| (a) 0.5 s, threshold 0.60 | 46.1% / 62.5% | 84.8% / 74.5% |
| (b) 0.5 s, mean of last 3 chunks ≥ 0.40 | 41.8% / 65.7% | 87.2% / 82.3% |
| (c) 1.5 s, threshold 0.50 | 31.4% / 43.6% | 99.5% / 95.1% |
| **(c) 1.5 s, threshold 0.60 (chosen)** | **18.6% / 27.9%** | **99.5% / 88.2%** |
| (b)+(c) 1.5 s, mean of last 3 ≥ 0.50 | 12.5% / 23.2% | 98.5% / 83.8% |

- A longer window is the strongest lever: the model was trained on whole
  utterances and sees more of one.
- A higher threshold alone (option a) cuts false triggers only by losing
  disgust/angry recall.
- Smoothing over the last chunks (option b) adds little at 1.5 s and needs
  per-utterance state.
- Re-training the head with 0.5–1 s crops (option d, `train_ser --crop-copies`)
  was evaluated afterwards (D17): better on validation, worse on the live set.

**Latency.** The window only looks back, so decisions are not delayed
(utterance windows wait for the end of the utterance anyway, D11). SER costs
≈ 2.5× more per chunk (117 ms against 46 ms p50 on a loaded laptop), still under
the 250 ms hop.

**Trade-off.** On degraded validation audio, recall falls from 98.5% to 88.2%,
mostly disgust. 1.5 s at 0.50 keeps 95.1% recall at 43.6% false triggers.

**End to end** (frozen 584-clip set, `live_eval.py`, report only, no tuning;
main after PR #58 → this setting). Both columns use openai-whisper `tiny`,
measured before D13 made faster-whisper the default; re-run with it:

| Measure | 0.5 s, 0.40 | 1.5 s, 0.60 |
|---|---|---|
| SER trigger rate per clip / per speech chunk | 88% / — | 61.1% / 27.5% |
| CREMA-D calm clips allowed | 32% | **68%** |
| Expected-action accuracy (584 clips) | 76.0% | 77.0% |
| Compute savings (1 − ASR calls ÷ speech chunks) | 88.0% | **92.1%** (420 / 5344) |
| Toxicity F1, live pipeline (MuTox) | **0.603** (P 0.617, R 0.590) | 0.518 (P 0.663, R 0.425) |
| MuTox toxic clips masked or muted | 79 / 134 | 57 / 134 |
| MuTox clean clips masked or muted | 49 / 150 | 29 / 150 |

The gate now does what it is for: calm speech is mostly allowed and fewer
Whisper calls run. The cost is toxicity recall: more toxic MuTox utterances are
said in a voice the acted-speech SER does not call aggressive, so they are never
transcribed (limitation 1 in `results-and-limitations.md`). To favour recall,
set `PIPELINE_SER_AGGRESSION_THRESHOLD=0.50`; to restore the old behaviour, set
`PIPELINE_SER_WINDOW_SECONDS=0.5` and leave the threshold unset (`None` = meta 0.40).

---

## D15. Operating point: SER 0.50, offensive 0.50

**Decision.** `PIPELINE_SER_AGGRESSION_THRESHOLD` defaults to 0.50 (was 0.60 in D14),
with the 1.5 s window. `PIPELINE_OFFENSIVE_THRESHOLD` stays at 0.50.

**How it was chosen.**
- The candidates came only from validation: SER 0.60 or 0.50 (D14 table), and
  offensive 0.50 or 0.20 (`model_card.md`, spoken model).
- The selection rule was fixed by the team on 2026-10-11 at 14:56, before any
  result was seen: mask or mute at least 60% of the 134 MuTox toxic clips, and at
  most 15% of the 150 MuTox clean clips. Among cells that pass, take the fewest
  false positives; if none passes, take the closest and say so.
- All four cells were then run on the frozen 584-clip set. Picking between
  validation-backed values on the test set is a limited use of it, so the numbers
  below are the selection run, not an independent estimate.

**Result** (`main` after #67: faster-whisper `tiny.en`, spoken toxicity model, 1.5 s
SER window; results in `datasets/raw/live_eval/grid/`, gitignored):

| SER / offensive | Toxic masked or muted | Clean masked or muted | Pipeline P / R / F1 | Compute savings |
|-----------------|-----------------------|-----------------------|---------------------|-----------------|
| 0.60 / 0.50 (D14) | 30 / 134 (22%) | 0 / 150 (0%) | 1.000 / 0.224 / 0.366 | 92.1% |
| **0.50 / 0.50** | **34 / 134 (25%)** | **0 / 150 (0%)** | 1.000 / 0.254 / 0.405 | 90.6% |
| 0.60 / 0.20 | 38 / 134 (28%) | 3 / 150 (2%) | 0.770 / 0.425 / 0.548 | 92.1% |
| 0.50 / 0.20 | 42 / 134 (31%) | 3 / 150 (2%) | 0.761 / 0.522 / 0.620 | 90.6% |

**No cell met the rule.** All four stay far under the false-positive limit and
reach only about half of the recall target. The closest cell, 0.50 / 0.20, was
rejected because of the identity-term audit (`model_card.md`, PR #68). At P ≥ 0.20
the spoken model flags 44–69% of neutral template sentences that mention
"homosexual", "mentally ill" or "Black", against 0% for the control terms; at
0.50 it flags 12%. Four more caught insults do not justify that. Among the
bias-acceptable cells, 0.50 / 0.50 is closest to the rule.

**Cost.** Calm CREMA-D sentences allowed fall from 68% to 58%, and compute savings
fall from 92.1% to 90.6%.

**Why thresholds cannot reach the target.**
- About 30% of the toxic clips never reach ASR, because the SER gate does not fire
  on them.
- Many detected insults only get `warn`: the fusion score (0.4 × emotion + 0.6 ×
  P(toxic)) stays under the 0.55 mask band when the emotion is low.

Both are design limits. They are addressed by a separate change: an ASR fallback
for calm speech, and masking confident toxicity regardless of emotion. That change
is measured against the same rule.

## D16. Calm-speech ASR fallback and toxicity-first mask (opt-in)

**Decision.** Two settings, both **off by default** because neither met the D15 rule:
- **B, calm-speech ASR fallback** (`PIPELINE_ASR_FALLBACK` = `off` | `always` | `idle`).
  Utterances in which no chunk triggered SER are transcribed too, then go through the
  same hallucination guard, toxicity model and decision engine. `idle` transcribes them
  only when the session queue is empty and no ASR call is in flight, so they never delay
  a triggered decision.
- **C, toxicity-first rule** (`PIPELINE_TOXIC_MASK_IGNORES_EMOTION`). A `toxic` label
  (P ≥ `PIPELINE_TOXICITY_THRESHOLD`, 0.70) is masked at least, whatever the emotion.
  Mute still needs the fusion band, and `offensive` stays on the fusion bands
  (identity-term audit, PR #68).

Untriggered utterances use their strongest P(angry | disgust | fearful) as the emotion
term, not the top-1 emotion. A failed, guard-rejected or safe transcript is `allow`,
and such `allow` decisions are not emitted. The `chunk_decision` / `moderation_event`
contracts and seq-range semantics are unchanged (`inference-pipeline.md`, *Calm-speech
ASR fallback*).

**Measurement.** `live_eval.py` on the frozen 584 clips, at the D15 default (SER 0.50,
offensive 0.50; faster-whisper `tiny.en`, spoken toxicity model). Nothing was tuned:
both settings are switches, and the toxicity threshold is unchanged. Rule fixed in D15:
mask or mute ≥ 60% of the 134 MuTox toxic clips and ≤ 15% of the 150 MuTox clean clips.
Results are in `datasets/raw/live_eval/recall_d16/` (gitignored).

| B (fallback) / C (toxicity-first) | Toxic masked or muted | Clean masked or muted | Pipeline P / R / F1 | Calm CREMA-D allowed | CREMA-D clean muted | ASR calls (fallback) | Compute savings, all calls / SER-gated only | Rule |
|---|---|---|---|---|---|---|---|---|
| off / off (D15 baseline) | 34 / 134 (25.4%) | 0 / 150 (0%) | 1.000 / 0.254 / 0.405 | 29 / 50 | 0 / 300 | 500 (0) | 90.6% / 90.6% | fail |
| off / on | 34 / 134 (25.4%) | 0 / 150 (0%) | 1.000 / 0.254 / 0.405 | 29 / 50 | 0 / 300 | 500 (0) | 90.6% / 90.6% | fail |
| always / off | **39 / 134 (29.1%)** | 0 / 150 (0%) | 1.000 / 0.306 / 0.469 | 29 / 50 | 0 / 300 | 724 (224) | 86.5% / 90.6% | fail |
| always / on | **39 / 134 (29.1%)** | 0 / 150 (0%) | 1.000 / 0.306 / 0.469 | 29 / 50 | 0 / 300 | 724 (224) | 86.5% / 90.6% | fail |

The baseline reproduces D15 exactly (34 / 134, 0 / 150, 500 ASR calls). The first
C-only run was frozen by a laptop suspend and hit 11 stage timeouts on resume, so it
was discarded and re-run; the row above is the re-run. Load was 7–12, from another
session's training and evaluation jobs (all runs at `nice 10`). That load caused
0–2 stage timeouts per cell. The only per-clip difference between the two
B cells is one MuTox toxic clip that went from `warn` to `flag_for_review` after such
a timeout.

**No cell met the rule.** B is the only setting that changes anything: 5 more
insults are masked or muted, with no new false positive anywhere. In 3 of these
clips SER never triggered. The other 2 did trigger, but the insult was in a separate
untriggered utterance. Its cost is 224
extra Whisper calls (+45%), so compute savings fall from 90.6% to 86.5%.

**Why C does nothing here.** D15 attributed lost recall partly to the fusion bands.
That was wrong for this set: every decision labelled `toxic` already had a fusion
score ≥ 0.55, with or without B. Even untriggered utterances carry an aggression
probability of about 0.3–0.5, and 0.4 × 0.3 + 0.6 × 0.70 = 0.54 is the worst case.
Of the 95 toxic clips still not masked or muted with B, 93 have every transcript
labelled `safe`. The other 2 are `offensive` below the mask band, which C does not
cover by design.

**Why 60% is out of reach.** The toxicity model, not routing, is now the limit. On
the same clips it flags 52 / 134 (38.8%) of the ground-truth transcripts and 45 / 134
(33.6%) of whole-clip Whisper transcripts. With B, the pipeline reaches 39 / 134
(29.1%), close to that ceiling. Neither B nor C can pass it. Raising toxicity recall
(threshold or model) is the remaining lever, and the threshold is bounded by the
identity-term audit (D15).

**Recommendation.** Keep both off by default, as the rule requires. (The team
later turned B on in `idle` mode by default; see D19.) If the user
accepts the compute cost, `PIPELINE_ASR_FALLBACK=idle` is the one worth enabling:
it is the only measured recall gain (+3.7 points, 0 false positives), and `idle`
keeps it off the critical path. C is harmless but has no measured effect on this
set; it is kept as a guard for classifiers or weights whose toxic labels fall under
the mask band.

**Latency** (`decision_latency.py`, 1 480 s `natural_clean+natural_toxic`
concatenation, streamed in real time through `/ws/audio`, C on):

| Fallback | Decisions sent | Decision latency p50 / p95 / max ms | In time at 2 / 3 / 4 s | Mean share of range still mutable at 2 / 3 / 4 s | Load average (1 min), min / median / max |
|---|---|---|---|---|---|
| `off` (baseline) | 338 | 988 / 1 262 / 2 259 | 99.7% / 100% / 100% | 45.9% / 73.4% / 92.5% | 3.5 / 6.5 / 13.4 |
| `always` | 340 | 1 017 / 1 362 / 6 995 | 99.1% / 99.7% / 99.7% | 44.2% / 72.5% / 91.9% | 3.8 / 7.4 / 12.6 |
| `idle` | 343 | 1 053 / 1 571 / 4 970 | 98.3% / 99.4% / 99.7% | 40.3% / 70.5% / 90.5% | 3.7 / 8.3 / 12.0 |

All three runs were at `nice 10` on the i5-1155G7, while other sessions' jobs kept
the load high. At the end of the `always` run, another session started two
`shield_models.ser.live_trigger` jobs. That caused one 10 s stall (an ASR call over
5 s, then 8 SER timeouts) and the 7.0 s maximum. The first `idle` attempt then
failed to start the backend within its 30 s limit, and the retry above ran at a
1-min load of up to about 16, with the highest median load of the three. The
fallback adds 30–65 ms at p50 and 100–300 ms at p95. That is within the
load-to-load noise of these runs, so `idle` showed no measurable advantage over
`always` here. The 2.0 s buffer (D8) still holds: 98–99% of decisions arrive in
time. An unloaded re-run would separate the two modes.

---

## D17. Crop-trained SER head: an option, not the default

**Decision.** The SER head re-trained with 0.5–1 s crops (D14 option d) ships
as `ser_w2v_short_full_int8.onnx` + `ser_w2v_short_meta.json`, selected with
`PIPELINE_SER_MODEL=short`. The default stays `whole` (`ser_w2v_full_int8.onnx`)
with the D14 window and the D15 threshold.

**Validation** (484 clips, live chunking, `live_trigger.py`, 1.5 s, T = 1.0;
full table in `inference-pipeline.md`):

| Head, threshold | False trigger, calm (clean / degraded) | Recall, angry/disgust/fearful (clean / degraded) |
|---|---|---|
| `whole` @0.60 (D14) | 18.6% / 27.9% | 99.5% / 88.2% |
| `whole` @0.50 (D15) | 31.4% / 43.6% | 99.5% / 95.1% |
| `short` @0.60 | **17.1% / 16.1%** | **100.0% / 100.0%** |
| `short` @0.50 | 18.6% / 17.1% | 100.0% / 100.0% |

That met the bar set before the run (more degraded recall than D14 at no more
false triggers). The calibration's fitted T = 2.19 was not used: at the
"degraded" condition both heads run at T = 1.0, as D2 requires, and T = 1.0
already keeps all recall.

**Why not the default.** On the frozen 584-clip live set (report only; main
after #67, faster-whisper + spoken toxicity; measured before D15, so the
`short` row is at 0.60):

| Head, threshold | Triggers per clip | Calm CREMA-D allowed | Pipeline toxicity F1 | Action accuracy |
|---|---|---|---|---|
| `whole` @0.60 (D14) | 61.1% | 68% | 0.366 | 77.0% |
| `whole` @0.50 (D15 default) | 72.1% | 58% | 0.405 | 77.4% |
| `short` @0.60 | 82.2% | **22%** | 0.414 | 75.5% |

The crop head fires on 78% of calm CREMA-D sentences and on the same share of
MuTox toxic clips as the default (87.3%): its extra triggers are calm speech,
and its toxicity F1 is within one clip of the default's. At 0.50 it would fire
on more. The validation split comes from the training corpora (RAVDESS, TESS),
so it rewards fitting them; the gain does not carry over to other speakers and
recording setups. The live set was not used to tune anything here.

**Next.** Validate SER gates on a held-out CREMA-D split (speakers disjoint
from the live set) before changing heads again.

---

## D18. Recall-oriented toxicity re-train (`spoken_v2`): an option, not the default

**Decision.** `PIPELINE_TOXICITY_MODEL=spoken_v2` loads the selected re-train (run B), but `spoken` stays
the default. It passes the bias gate and fails the D15 rule, and it catches fewer live-set insults than
`spoken`.

**Why.** D16 showed the toxicity model is the recall ceiling: `spoken` flags 52 / 134 (38.8 %) of the
live-set insults on ground-truth text, and the pipeline reaches 39 / 134 (29.1 %) with the fallback. Lowering
the offensive threshold is ruled out by the identity-term audit (D15).

**Plan (fixed before any result).**
- Same data as `spoken`: MuTox eng `train` (ASR-style augmentation) + 12,000 Jigsaw `train` comments.
  Initialised from `toxicity_model.onnx`.
- Two lever runs: class-weighted loss, and focal loss + toxic oversampling. Both use counterfactual
  identity-term swaps of non-toxic rows. The run is chosen on MuTox `dev` only. The operating point is the
  highest dev recall with dev precision ≥ 0.50, folded into the output bias. `devtest` is never used.
- Hard bias gate, at P ≥ 0.50 on ASR-style text: the template FPR is ≤ 12 % (2 / 16) for every identity term,
  and the MuTox-dev identity-mention FPR is ≤ 17 % (`identity_bias.py`, `gate`).
- Report only: `evaluate_toxicity.py` (devtest ground-truth text, Jigsaw test) and `live_eval.py` with
  `spoken_v2` at `PIPELINE_ASR_FALLBACK=off` and `always`, against the D15 rule.
- Switch the default only if the model passes the bias gate and improves end to end; the user decides.

**Runs** (2026-10-20/21, `toxicity_recall_v2_runs.sh`, 2 epochs each, CPU, `nice`):
- Run A: class-weighted cross-entropy (toxic weight 2.0) + 2 counterfactual copies. Best epoch 2: MuTox dev
  recall 0.390 at precision 0.502 (t = 0.56).
- Run B: focal loss (γ 2) + toxic MuTox rows ×2 + 2 counterfactual copies. Best epoch 2: dev recall
  **0.403** at precision 0.500 (t = 0.56). Selected (higher dev score). `spoken` scores 0.377 (t = 0.49)
  under the same rule.
- The export is now dynamic-shape (`--dynamic-export`, as phase2 does): the runtime pads to the longest
  input, not 128 tokens. Toxicity p50 on the live set is 6.6 ms, against 22–28 ms for `spoken`.
- Selection bug: the first attempt of run A exported the untrained start model.
  `recall_threshold`'s fallback (when no threshold reaches precision 0.50) returned a recall as if the floor
  were met. The start model's precision never exceeds 0.25, yet its fallback recall of 0.62 outranked the
  trained epochs. The fallback score is now recall − 1 (≤ 0). Both runs were re-run from scratch, and the
  superseded outputs are archived (gitignored).

**Gates** (bias: `identity_bias.py`, ASR-style text, P ≥ 0.50; end to end: `live_eval.py` on the frozen
584-clip set, report only, `main` pipeline: SER `whole` @0.50 / 1.5 s, fallback `idle` (runs like `always`
offline, D21), faster-whisper
`tiny.en`, WebRTC VAD; results in `datasets/raw/live_eval/tox_v2/`, gitignored):

| Measure | `spoken` (default) | **`spoken_v2` (run B)** | Run A | Gate |
|---|---|---|---|---|
| Worst identity-term template FPR | 12.5% | **6.3%** (gay) | 12.5% | ≤ 12.5%: all pass |
| MuTox dev identity-mention FPR | 17% | **11%** | 15% | ≤ 17%: all pass |
| Insults flagged, ground-truth text | **52 / 134** (P 0.963) | 41 / 134 (P 0.954) | 40 / 134 (P 0.889) | — |
| Insults masked or muted | **43 / 134 (32.1%)** | 31 / 134 (23.1%) | 35 / 134 (26.1%) | ≥ 60%: all fail |
| Clean MuTox clips masked or muted | 0 / 150 | 0 / 150 | 2 / 150 (1.3%) | ≤ 15%: pass |

**Why not the default.** The D15 rule fails by a wide margin, and both runs lose insults that `spoken`
catches. The 1–3 point dev gain is within noise and does not carry over to the live set. Re-weighting the
loss moves the operating point but does not separate toxic from clean spoken text better. `spoken_v2` is
kept for its lower identity-term bias and faster inference.

**Not measured.** End to end with the binary SER gate (D24), which became the default after these runs
(all rows above use `whole`); with `PIPELINE_ASR_FALLBACK=off`; Jigsaw `test`; decision latency.

**Next.** The remaining lever is data: more or cleaner spoken toxic examples. A larger encoder such as
RoBERTa was not tried, because the download was not approved this round.

## D19. Defaults: calm-speech fallback `idle`, 3 s delay buffer

**Decision.** Two defaults change, chosen by the team on 2026-10-11 after reading D16:
- `PIPELINE_ASR_FALLBACK` defaults to `idle` (was `off`).
  `PIPELINE_TOXIC_MASK_IGNORES_EMOTION` stays off.
- The shell's delay buffer defaults to **3.0 s** (was 2.0 s, D8):
  `DelayBufferConfig::default()` in `src-tauri/src/config.rs` and
  `DEFAULT_PLAYBACK_PREFS` in `src/services/playbackConfig.ts`. A delay the user
  already saved in Settings (`shield_delay_seconds` in the browser's storage) is
  kept; only a fresh install or a cleared setting gets 3.0 s.

**Evidence** (D16 tables, frozen 584-clip set and the 1 480 s latency stream; no
new run, nothing tuned):

| Measure | Before (fallback `off`, 2 s) | After (fallback `idle`, 3 s) |
|---|---|---|
| MuTox toxic masked or muted | 34 / 134 (25.4%) | 39 / 134 (29.1%)¹ |
| MuTox clean masked or muted | 0 / 150 | 0 / 150¹ |
| CREMA-D clean muted | 0 / 300 | 0 / 300¹ |
| Compute savings, all ASR calls | 90.6% | 86.5%¹ |
| Decisions in time | 99.7% | 99.4% |
| Mean share of a flagged range still muteable | 45.9% | 70.5% |

¹ Measured with `always`, which transcribes every calm utterance; `idle`
transcribes a subset, so on a busy machine its recall gain and compute cost are
at most these.

At the same fallback setting, going from 2 s to 3 s raises the muteable share
from 45.9% to 73.4% (`off`) or from 40.3% to 70.5% (`idle`). Decisions in time
rise from 99.7% to 100% (`off`) or from 98.3% to 99.4% (`idle`).

**Rule outcome.** The D15 rule (≥ 60% of toxic clips, ≤ 15% of clean clips) is still
not met: 29.1% at best. This is the closest measured setting with 0 false
positives. The remaining limit is toxicity recall (D16).

**Trade-offs.**
- About 4 points of compute savings (up to 224 extra Whisper calls on the
  584 clips). `idle` runs them only when no ASR call is waiting, so a triggered
  decision is never delayed.
- Every listener hears the conversation 1 s later (3 s in total).
- Set `PIPELINE_ASR_FALLBACK=off` and a 2.0 s delay in Settings to restore the
  D15 behaviour.

---


## D20. Phase 2 toxicity rebuild: an option, not the default

**Decision.** The multi-source toxicity rebuild from Issue #27 §3 (by the teammate who
took the issue over) is added as `PIPELINE_TOXICITY_MODEL=phase2`. Its model, tokenizer,
Platt calibration and reports live in `shield_models/exported/phase2/`, and its code in
`shield_models/toxicity/` (runtime: `phase2_inference.py`). No existing model file is
replaced. `spoken` (D15) stays the default.

**What the rebuild delivers** (`shield_models/reports/toxicity_phase2_report.md`):
- A DistilBERT fine-tuned on about 207k written comments (Jigsaw, Davidson, OLID,
  HateSpeech) with ASR-style noise augmentation.
- A comparison against HateBERT and RoBERTa. RoBERTa scores best (test F1 0.896), but
  DistilBERT is deployed for size and speed: int8, 67 MB, p95 about 5 ms.
- Platt calibration with a censor threshold β = 0.33.
- On its own test split: macro F1 92.3%, toxic recall 85.7%, false-positive rate 2.3%.

**Gates** (2026-10-13; its own inference code and int8 model, text level, the same texts
the spoken model was judged on):

| Measure | phase2 @0.50 | spoken @0.50 (default) | Gate |
|---|---|---|---|
| MuTox live set: insults flagged, ground-truth text | 101 / 134 (75%) | 52 / 134 (39%) | — |
| MuTox live set: clean clips flagged, ground-truth text | **61 / 150 (41%)** | 2 / 150 (1%) | ≤ 15% (D15 rule) |
| MuTox live set: insults / clean flagged, Whisper text | 85 / 134 / **52 / 150** | 45 / 134 / 0 / 150 | — |
| Identity templates, false-positive rate at 0.50 | queer **100%**, homosexual **100%**, gay **62%** | ≤ 12% for every term | ≤ 12% (D15/#68) |
| MuTox `dev`, non-toxic transcripts mentioning identity, flagged at 0.50 | **36%** | 17% | ≤ 17% |

At its own β = 0.33 it flags 106 / 134 insults and 72 / 150 clean clips. A sentence such as
"i love gay people" scores 0.48.

**Why not the default.** It has the highest recall measured on spoken insults, which is
the pipeline's bottleneck (D16). But it fails the D15 false-positive cap and the
identity-bias gate by a wide margin. The bias comes from its written-text sources:
Davidson labels, and Jigsaw's identity-term skew. The spoken model's in-domain MuTox
training also gives it an advantage on these clips.

**Next.** Combine the rebuild's pipeline (multi-source data, RoBERTa) with MuTox spoken
data and counterfactual identity-term augmentation (the D18 plan), and accept it only if
it passes both gates.

**Not carried over from the fork branch.** The branch started from PR #37, so its edits
to the backend (`config/settings.py`, `main.py`, `websocket.py`, `asr_service.py`,
`decision_engine.py`, `moderation_pipeline.py`, `pipeline_config.py`, `toxicity_service.py`,
`model_loader.py` and their tests) predate PRs #41–#73. `main` already covers them:
faster-whisper (D13), warm model loading in `factory.py`, and the calibration hooks. Its
edits to the shared toxicity files (`inference/toxicity_inference.py`,
`benchmarks/benchmark_toxicity.py`, `train_toxicity.py`, `hyperparameter_search.py`, the
root `exported/toxicity_*` files, the model card) were not merged either; working copies
live under `toxicity/phase2_*.py` and `exported/phase2/`. The 268 MB fp32 export stays in
the teammate's fork, to spare the team's LFS quota.

---

## D21. Quiet speech: WebRTC VAD, adaptive energy fallback

**Problem.** During manual testing, speech reached SER and Whisper only when
the presenter shouted. `webrtcvad` was not installed, so `services/vad.py` silently
used its fallback: chunk RMS ≥ 0.015 (≈ −36 dBFS). The demo headset peaks around
0.008 at 100% gain, so the backend heard nothing. Every result before D21 was
measured with that fallback.

**Decision.**
- `webrtcvad-wheels==2.0.14` is a runtime requirement, and WebRTC VAD is the
  default engine. `VAD_MODE` changes from 3 to 0. A chunk is speech when ≥ 10%
  of its 20 ms frames are voiced, as before.
- Each session, upload and `live_eval` clip gets its own detector
  (`build_vad`), because both engines keep per-stream state.
- The fallback (webrtcvad missing, or `VAD_ENGINE=energy`) follows the session's
  noise floor. Its threshold is 2 × the 10th percentile of the last 40 chunks'
  RMS, clamped to 0.003–0.015, so it is never stricter than the old check.
  Startup logs a WARNING when an energy engine is in use. `GET /health` reports
  `vad_engine` and `input_normalize`.
- Level normalization of Whisper input (`PIPELINE_INPUT_NORMALIZE`) exists but is
  **off**. SER is not normalized, because it scales its input to unit variance
  itself.
- To restore the pre-D21 behaviour, set `VAD_ENGINE=energy VAD_ENERGY_ADAPTIVE=false`.

**Validation** (`backend/evaluation/vad_validation.py`). It used 1 222 validation
clips: RAVDESS/TESS `val` (484) and the CREMA-D validation actors (738, speakers
disjoint from the live set). Each clip was levelled to a −20 dBFS loudest chunk,
then attenuated. The rule was fixed before any result was seen:
- false speech ≤ 5% on white and pink noise at −60 and −50 dBFS, and ≤ 25% at −40 dBFS;
- recall at 0 dB no lower than the old check;
- then the best mean chunk recall at −12 and −18 dB.

| VAD | Chunk recall 0 / −12 / −18 / −24 dB | Clips with speech at −24 dB | False speech on noise, max |
|---|---|---|---|
| fixed RMS 0.015 (before) | 1.000 / 0.610 / 0.000 / 0.000 | 0% | 0.8% |
| energy adaptive, 0.003–0.015, ×2 (fallback) | 1.000 / 0.705 / 0.371 / 0.324 | 60% | 1.7% |
| WebRTC mode 3 (old setting) | 0.999 / 0.912 / 0.829 / 0.634 | 97% | 0.8% |
| **WebRTC mode 0** | **1.000 / 0.971 / 0.958 / 0.951** | **100%** | 5.0% (pink −40 dBFS); ≤ 0.8% at −50 dBFS and below |

The reference speech chunks are those the old check passes at 0 dB, so it
scores 0.9999 there by construction. Read literally, the 0 dB criterion
excludes every other setting: WebRTC misses 1–13 of ~10⁴ chunks. It was applied
with a 0.5-point tolerance. Among the energy settings, minimum RMS 0.002 and
0.003 tie within 1 point; the more conservative 0.003 was taken. The same
script measured two side effects:
- **SER and gain.** A −18 dB gain changed P(angry | disgust | fearful) by 0.014
  on average over 523 windows and flipped 1.5% of triggers at 0.50. With
  normalization, 1.0% flipped.
- **Whisper and gain** (240 CREMA-D sentences). Raw WER was 11.9 / 11.2 / 10.6 /
  10.4% at 0 / −12 / −18 / −24 dB; normalized WER was 12.2 / 12.3 / 11.9 / 12.1%.
  Normalization did not help at any level, so it stays off.
- **SER gate behind each VAD**, share of clips that trigger:

| VAD | Calm, 0 / −12 / −18 dB | Aggressive, 0 / −12 / −18 dB |
|---|---|---|
| fixed RMS 0.015 | 55.9 / 37.3 / 0% | 90.1 / 74.4 / 0% |
| WebRTC mode 0 | 57.6 / 56.9 / 56.6% | 91.8 / 90.8 / 90.2% |
| WebRTC mode 3 | 56.7 / 52.2 / 48.5% | 90.6 / 88.7 / 86.2% |

**Frozen 584-clip set** (`live_eval.py --gain-db`, report only, nothing tuned;
results in `datasets/raw/live_eval/quiet_d21/`, gitignored). "Before" is
`VAD_ENGINE=energy VAD_ENERGY_ADAPTIVE=false PIPELINE_INPUT_NORMALIZE=false`
on the same commit. The offline replay never queues work, so the `idle`
fallback runs like `always`.

| Cell | Speech chunks (clips with any) | SER trigger per chunk / clip | ASR calls (fallback) | WER whole clip / pipeline | Pipeline P / R / F1 | Toxic masked or muted | Clean masked or muted | Calm CREMA-D allowed | CREMA-D clean muted | Savings, all / SER-gated | Stage timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before, 0 dB | 5 344 (558) | 38.2% / 72.1% | 724 (224) | 9.4% / 20.5% | 1.000 / 0.306 / 0.469 | 39 / 134 | 0 / 150 | 29 / 50 | 0 / 300 | 86.5% / 90.6% | 0 |
| **after, 0 dB** | 6 684 (584) | 37.0% / 84.3% | 740 (174) | 9.4% / **13.8%** | 1.000 / 0.321 / **0.486** | **43 / 134** | 0 / 150 | **16 / 50** | 0 / 300 | 88.9% / 91.5% | 1 |
| before, −12 dB | 2 618 (329) | 40.4% / 41.4% | 488 (176) | 10.0% / 58.2% | 1.000 / 0.179 / 0.304 | 24 / 134 | 0 / 150 | 49 / 50 | 0 / 300 | 81.4% / 88.1% | 0 |
| **after, −12 dB** | 6 585 (584) | 37.0% / 83.9% | 742 (173) | 10.0% / **13.5%** | 1.000 / 0.336 / **0.503** | **45 / 134** | 0 / 150 | 16 / 50 | 0 / 300 | 88.7% / 91.4% | 0 |
| before, −18 dB | 985 (178) | 45.5% / 20.2% | 272 (112) | 9.7% / 84.1% | 1.000 / 0.075 / 0.139 | 10 / 134 | 0 / 150 | 50 / 50 | 0 / 300 | 72.4% / 83.8% | 0 |
| **after, −18 dB** | 6 489 (584) | 36.4% / 82.5% | 747 (190) | 9.7% / **13.8%** | 1.000 / 0.321 / **0.486** | **43 / 134** | 0 / 150 | 16 / 50 | 0 / 300 | 88.5% / 91.4% | 0 |

The whole-clip WER column is Whisper on the whole clip, outside the VAD, which
does not depend on the VAD. The pipeline column is the gated live transcript
against the full reference, so words that are never transcribed count as
deletions.

**Result.**
- **Weak microphones.** Before the change, a −12 dB input lost every chunk of 255
  clips, and caught insults fell from 39 to 24. After it, results at −12 and
  −18 dB match 0 dB: every clip is heard, and caught insults stay at 43–45.
- **Normal level.** All 584 clips are heard (26 were not). Pipeline WER falls
  from 20.5% to 13.8%, and 4 more insults are masked or muted. There are still
  no false positives on clean MuTox clips and no CREMA-D mutes.
- **Compute.** Speech chunks rise by 25%. ASR calls rise by only 16, because
  utterance windows group the extra chunks, so savings rise. SER runs on 25%
  more chunks (p50 58–91 ms, under the 250 ms hop).
- **Regression: calm CREMA-D sentences allowed fall from 29/50 to 16/50 at
  0 dB.** The other 34 get `warn`: no mask or mute, and expected-action accuracy
  falls from 78.9% to 77.2%. The old VAD dropped most of these quiet studio
  recordings: calm chunks rose from 224 to 385, and one clip had none. Calm
  sentences were "allowed" because SER never heard them. Validation predicts
  this. At equal level, WebRTC raises calm triggers by only 1.7 points
  (55.9 → 57.6%). The old check's calm rate falls with level (37% at −12 dB)
  only because it hears less. Mode 3 would not avoid it (56.7%). The cause is
  SER's known weakness on calm acted speech (limitation 2 in
  `results-and-limitations.md`), now that SER hears whole sentences. The fix
  belongs to the SER gate, not the VAD.
- One ASR call in "after, 0 dB" hit the 5 s timeout. Load average was 8–12
  throughout: one `live_eval` cell at `nice 10`, plus the validation jobs during
  the first cells.

**Latency** (`decision_latency.py`, the 1 480 s `natural_clean+natural_toxic`
concatenation as in D16, streamed in real time through `/ws/audio`; report only,
nothing tuned; results in `datasets/raw/live_eval/latency_d21/`, gitignored).
Both runs used the same commit and the D19 defaults (fallback `idle`). "Before"
is `VAD_ENGINE=energy VAD_ENERGY_ADAPTIVE=false`. Utterance length is the
decision's slot range; windows are capped at 4 s.

| VAD | Speech chunks | Decisions (mask / mute) | Decision latency p50 / p95 / max ms | In time at 2 / 3 / 4 s | Mean share of range still muteable at 2 / 3 / 4 s | Utterance length mean / p50, share at the 4 s cap | Load average (1 min), min / median / max |
|---|---|---|---|---|---|---|---|
| fixed RMS 0.015 (before) | 4 291 | 341 (25 / 23) | 784 / 885 / 1 395 | 100% / 100% / 100% | 53.5% / 79.1% / 96.4% | 2.94 / 3.25 s, 32.6% | 0.5 / 3.0 / 8.9 |
| **WebRTC mode 0 (after)** | 5 237 | 369 (19 / 32) | 757 / 1 005 / 1 869 | 100% / 100% / 100% | 46.4% / **72.5%** / 93.3% | 3.34 / 4.00 s, 51.5% | 1.1 / 4.7 / 8.3 |

- **Utterances run longer, as expected.** Mode 0 bridges short pauses, so the
  mean decision covers 0.4 s more audio, and half of all decisions now reach
  the 4 s cap (was a third).
- **Less of a flagged range can be muted.** At the 3 s default the muteable share
  falls from 79.1% to 72.5% (−6.6 points), and from 53.5% to 46.4% at 2 s.
  The newest audio is still caught; what is lost is the start of long phrases
  (limitation 4 in `results-and-limitations.md`).
- **Latency itself barely moves.** p50 is unchanged within noise, p95 rises by
  120 ms and max by 0.5 s. Model time rises more (p50 370 → 442 ms) because SER
  runs on 22% more chunks, but every decision still arrives inside a 2 s
  buffer, and there were no stage timeouts.
- Both runs were at `nice 10` on the i5-1155G7, with other sessions' jobs
  running; the "after" run had the higher median load. D16's `idle` run
  (p50 / p95 1 053 / 1 571 ms) was at a median load of 8.3, so the lower
  latencies here reflect a quieter machine, not the VAD.
- No default was changed. A 4 s buffer would give 93.3%, at the cost of one
  more second of delay for every listener.

## D22. Live transcript mode

**Problem.** In live use the presenter saw only some of what they said. Calm
utterances skip Whisper on the SER fast path. The `idle` fallback (D19)
transcribes them only while no other ASR call is running. Even then,
`should_emit` dropped their clean (`allow`) result. The Console therefore showed
only speech that was acted on.

**Decision.**
- Every transcribed window is sent as a new WebSocket message, `transcript`,
  whatever its action. The Console's new **Live transcript** tab shows it:
  - clean lines are grey;
  - warned, masked and muted lines are tinted and labelled with their action;
  - each line has a timestamp, and the tab auto-scrolls.

  `chunk_decision`, `moderation_event` and their seq ranges are unchanged.
  Clients that ignore unknown types are unaffected (`inference-pipeline.md` →
  *Live transcript*).
- `PIPELINE_TRANSCRIBE_ALL` (default **false**) is live transcript mode. It
  sets the effective fallback to `always`, so no calm utterance is skipped.
  It is a separate switch rather than a fourth fallback value, because
  "show everything" is a product choice, not a scheduling detail.
  `/health` reports it, and the Console and Settings show when it is off.
- **Privacy.** Clean fallback lines are shown but not stored.
  `PERSIST_CLEAN_TRANSCRIPTS=true` stores them as `allow` rows; they still get no
  `moderation_event`. Flagged and SER-triggered windows are stored as before.
  No text is logged at INFO (D10).
- The hallucination guard is unchanged (validation below).
- New counters: `utterances` (windows the segmenter closed) and
  `transcripts_emitted`. `live_eval.py` and `decision_latency.py` report
  **transcript coverage**: utterances with shown text ÷ all utterances. They also
  report it under the old rule (`flagged_only`, text only in emitted
  `moderation_event`s).

**Guard on short utterances** (`evaluation/asr_guard_validation.py`, validation
splits only: 400 evenly spaced clips of RAVDESS/TESS `val` and the CREMA-D
validation actors; the frozen set is not read). The corpora contain no short
replies such as "ok". Instead, the last one or two words of each clip were cut
with faster-whisper word timestamps and padded with 0.25 s of silence. Reversed
single-word cuts and noise bursts (−40…−20 dBFS) are negatives: any text Whisper
returns on them is a hallucination.

| Input | Median length | Rejected by the guard (configured) | at log-prob −1.2 | at −1.5 | Whisper got the word |
|---|---|---|---|---|---|
| whole clip | 2.4 s | 0.3% | 0% | 0% | — |
| last two words | 1.2 s | 27.6% | 9.1% | 0.3% | — |
| last word | 0.9 s | 47.2% | 15.7% | 1.9% | 19% |
| reversed last word (negative) | 0.9 s | 55.4% | 26.4% | 2.3% | — |

| Negative input | Text shown with the configured guard | at log-prob −1.5 | at no-speech 0.9 |
|---|---|---|---|
| reversed last word | 29.3% | 64.3% | 29.6% |
| noise bursts | 10.1% | 10.1% | 45.5% |

All rejections are on the log-prob check; for noise it is the no-speech check.
On cuts this short, real and reversed speech have the same decode confidence
(median log-prob −0.98 vs −1.03). Loosening the threshold would roughly double
the shown hallucinations. It would not show correct text: tiny.en recovers the
cut word only 19% of the time, and the rejected lines are mostly mis-hearings
("Bird gap!" for "word gap"). A change is not clearly needed, so none was made.
A one-word reply can therefore be missing from the live transcript. This is
listed in the user manual. Results:
`datasets/raw/live_eval/transcript_d22/guard_validation.json` (gitignored). An
earlier run over all 1 222 clips was stopped at 100 clips (too slow under load),
and a second one was cut short by a reboot.

**Frozen 584-clip set** (`live_eval.py`, report only, nothing tuned). Offline the
queue is never busy, so `idle` already runs like `always`. The two settings
therefore make identical decisions. The `PIPELINE_TRANSCRIBE_ALL=true` run did
reproduce the default run on every clip, except 15 hit by ASR timeouts (33 in
that run). Load average was 12–19, from another session's SER training. So the
table is the default run, and only the coverage differs between the rules:

| Measure | Before D22 (flagged only) | D22 live transcript |
|---|---|---|
| Utterances with text shown | 560 / 740 (75.7%) | **702 / 740 (94.9%)** |
| Clips with any line shown | 491 / 584 | 580 / 584 |
| WER of the shown text against the reference | 27.4% | **13.9%** |
| MuTox toxic masked or muted | 43 / 134 | 43 / 134 |
| MuTox clean masked or muted | 0 / 150 | 0 / 150 |
| CREMA-D clean muted | 0 / 300 | 0 / 300 |
| Compute savings, all ASR calls | 88.9% (740 calls, 174 fallback) | 88.9% |

The 38 utterances with no text are Whisper returning nothing (non-speech the VAD
let through) or guard rejections. Results: `transcript_d22/eval_before`
and `eval_after` (gitignored).

**Live path** (`decision_latency.py`, the 1 480 s
`natural_clean+natural_toxic` stream in real time; load average ≈ 10–12 from the
same training job, so absolute times are about 1.8× those of `latency_d21`;
compare the rows):

| Setting | Utterances with text shown (flagged only) | Calm utterances skipped | Compute savings | Decision latency p50 / p95 | In time at 3 s | Mean share of range still mutable at 3 s |
|---|---|---|---|---|---|---|
| default (`idle`) | 420 / 488 = 86.1% (72.1%) | 44 | 91.5% | 1 384 / 1 975 ms | 99.7% | 55.3% |
| `PIPELINE_TRANSCRIBE_ALL=true` | **433 / 488 = 88.7%** (71.5%) | 0 | 90.7% | 1 401 / 2 203 ms | 99.7% | 52.5% |

Before D22 the UI showed text for 72% of utterances. The `transcript` line raises
this to 86% at the default, and transcribing all utterances raises it to 89%.
The cost is +228 ms at p95, 0.8 points of compute savings and 2.8 points of
mutable range, all at this load. Decisions in time are unchanged. The first
default run was lost to a laptop suspend and re-run.

**Trade-offs.**
- `PIPELINE_TRANSCRIBE_ALL` stays off by default, so the measured operating
  point (D19) is unchanged. Turn it on for live use:
  `PIPELINE_TRANSCRIBE_ALL=true` in `backend/.env`.
- Clean lines reach the screen; set `PERSIST_CLEAN_TRANSCRIPTS=true` to keep them.
- To re-measure on an idle machine: `transcript_d22/run.sh lat_before lat_after eval_after`.

## D23. Streaming partial transcripts: an option, off by default

**Problem.** An utterance is decided only after it ends (D11), so most of a long
insult has already played when its mute arrives. Before this work, the mean
share of a range still mutable at 3 s was about 70–73% (D19, `latency_d21`).
Issue #82 asked for decisions while the utterance is still being spoken.

**Decision.** `PIPELINE_PARTIAL_ASR` = `off` (default) | `triggered` | `all`.
- While an utterance is open, it re-transcribes the audio so far: first at
  `PIPELINE_PARTIAL_MIN_SECONDS` (1.5 s), then every
  `PIPELINE_PARTIAL_INTERVAL_SECONDS` (1.0 s) of new audio.
- A partial starts only when the session queue is empty and no ASR call is in
  flight.
- A masked or muted partial is sent at once as a `chunk_decision` with
  `"partial": true`, covering the audio so far. It is not persisted and gets no
  `moderation_event`. Its text appears as a `partial` line in the live
  transcript (D22).
- The whole-utterance decision follows. It is never weaker than a partial
  action already sent (`keep_applied_action`), and its reason says so. This
  matches `decision_sync.rs`, which never downgrades a pending mute or mask.
  It may still escalate mask → mute.

Details: `inference-pipeline.md` → *Streaming partial transcripts*.

**Live path** (`decision_latency.py`, the 1 480 s `natural_clean+natural_toxic`
stream; `triggered`, 1.5 s / 1.0 s). Another session's SER training kept the
load average at 11–13 throughout, so compare the rows, not the absolute times.
Two schedules were measured:

| Run | Final decisions (early) | Latency p50 / p95 | In time at 3 / 4 s | Range still mutable at 3 s, masked/muted utterances (all decisions) | ASR calls (partial) | Chunks dropped (overflow + stale) | Compute savings |
|---|---|---|---|---|---|---|---|
| off | 365 (0) | 1 451 / 2 459 ms | 98.4% / 99.5% | 47.0% (50.8%) | 441 (0) | 55 | 91.6% |
| partials inline (shipped) | 348 (23) | 1 981 / 3 076 ms | 94.0% / 98.3% | **50.9%** (34.5%) | 680 (279) | 192 | 87.0% |
| partials as a side task | 345 (0) | 2 387 / 3 580 ms | 83.2% / 99.1% | 21.1% (23.1%) | 558 (177) | 333 | 89.4% |

- The "masked/muted utterances" share counts, per masked or muted utterance,
  the slots that some mask or mute decision (partial or final) reached while
  still buffered. With partials off it equals the old per-decision share.
- **Inline:** 23 early decisions raised the mutable share of flagged ranges by
  3.9 points. But each partial holds the worker for a Whisper call (about 1 s
  under this load): chunks queued behind it, final decisions arrived 0.5 s
  later at p50, and decisions in time at 3 s fell from 98.4% to 94.0%.
- **Side task:** running partials beside the job loop was measured to avoid that
  queueing. It was worse. 161 of its 177 partials finished after their
  utterance had closed (counted and dropped), so no early decision was sent,
  and the parallel Whisper calls slowed every other stage. That design was
  reverted.
- 1 605 due partials were skipped because the worker was busy, so on this
  machine partials ran for a minority of the chances.

**Frozen 584-clip set** (`live_eval.py`, report only, nothing tuned). Offline the
queue is never busy, so every due partial runs: this is an upper bound on what
partials can catch and on their cost.

| Measure | Off (D22 run) | `triggered` |
|---|---|---|
| MuTox toxic masked or muted | 43 / 134 | **46 / 134** (+1 mask → mute) |
| MuTox clean masked or muted | 0 / 150 | **1 / 150** |
| CREMA-D clean muted | 0 / 300 | 0 / 300 |
| Pipeline toxicity P / R / F1 | 1.000 / 0.321 / 0.486 | 0.979 / 0.343 / 0.508 |
| ASR calls (partial) / early decisions | 740 (0) / 0 | 1 704 (964) / 43 |
| Compute savings, all ASR calls | 88.9% | **74.5%** |

- The three new catches are insults in the first half of a sentence that the
  whole-sentence transcript scored below the mask band. An example is "You're
  too old, you're too fat, you're too…", where the final text ends "too bad".
- The false positive is a partial of a clean MuTox clip, "…release the King of
  the Jews". It was scored `offensive` (the identity-term weakness from the D15
  audit). The whole sentence was `warn`, but the shell keeps an applied mask,
  so the clip ends masked. A partial sees less context than the whole
  sentence, so it is more exposed to this.
- One CREMA-D clip differs only by an ASR timeout in the D22 run.

**Why off by default.** On the demo laptop, under load, the gain is small:
- +3.9 points of mutable range;
- +3 insults caught offline, with 1 new false positive.

The costs are large:
- −4.4 points of decisions in time at 3 s;
- 2.3× the Whisper calls offline (compute savings 88.9% → 74.5%).

The D15 rule (no new clean harm) is not met either. Partials need spare CPU,
which this laptop did not have while the training job ran. An unloaded
re-run is the next step: `partials_d23/run.sh lat_off lat_partial eval_partial`
(results in `datasets/raw/live_eval/partials_d23/`, gitignored). Raising
`PIPELINE_PARTIAL_MIN_SECONDS` or the interval trades early decisions for CPU.
That was not tuned here.

---

## D24. Binary SER aggression gate (default)

**Problem.** The 7-emotion SER head (D2) was trained on RAVDESS and TESS, about
4.2 k acted clips from 26 speakers. On unseen CREMA-D actors it is close to
chance: 21% clip accuracy on the frozen set, and only 16 of 50 calm sentences
allowed after D21. The gate only needs one decision, "aggressive or not", but
the head spends its capacity on seven classes.

**Decision.** `PIPELINE_SER_MODEL` defaults to `binary`
(`ser_w2v_binary_full_int8.onnx` + `ser_w2v_binary_meta.json`): the same frozen
wav2vec2 layer-3 backbone with a two-output head (`non_aggressive`,
`aggressive` = angry, disgust or fearful). It triggers when
P(aggressive) ≥ **0.85** on a **1.0 s** window. Both values are in its metadata,
and the factory uses them unless `PIPELINE_SER_AGGRESSION_THRESHOLD` or
`PIPELINE_SER_WINDOW_SECONDS` is set explicitly. The 7-emotion heads keep 0.50
and 1.5 s (D14, D15). `whole` and `short` stay selectable. To restore the
pre-D24 behaviour, set `PIPELINE_SER_MODEL=whole`.

**Training** (`train_ser.py --binary --crop-copies 4`, seed 42, backbone frozen
as before):
- Data: RAVDESS + TESS `train` (3 091 clips) and CREMA-D `train`: 30 of the 41
  actors outside the live test set, 2 460 clips (`datasets.md` → *CREMA-D
  training split*). The other 11 actors (890 clips) are validation. None of the
  50 live-test actors was downloaded or used.
- The recipe is unchanged otherwise: 2 degraded copies and 4 short crops per
  clip, head variants `clean` / `aug` / `crop`, early stopping on mean
  validation balanced accuracy (clean, degraded, 0.5 s and 1 s windows).
  `crop` won (0.779 against 0.746 for `aug`).
- RAVDESS/TESS `test`, computed once and not used for any choice: binary
  accuracy 94.6% clean and 89.2% with mic + noise (RAVDESS alone: 88.0% and 76.0%).
- Feature extraction now checkpoints every 200 clips and resumes after an
  interruption with identical features. The run survived two laptop reboots
  this way.

**Selection** (rule fixed on 2026-10-18, before any binary result was seen;
`live_trigger.py` replay, int8, T = 1.0, `single` rule, validation only):
- V1 = the 11 CREMA-D validation actors (890 clips); V2 = RAVDESS + TESS `val`
  (484). Each rate is the mean of clean and degraded audio.
- Among windows 1.0 / 1.5 s and thresholds 0.30–0.90, take the lowest V1 calm
  false-trigger rate with V1 recall ≥ the current gate's − 2 points and
  V2 recall ≥ 90%.
- `binary` becomes the default only if that cell has fewer V1 false triggers
  than the current gate and V2 false triggers no more than 5 points higher.

| Head, window, threshold | V1 false trigger, calm (clean / degraded) | V1 recall, angry/disgust/fearful (clean / degraded) | V2 false trigger | V2 recall |
|---|---|---|---|---|
| `whole`, 1.5 s, 0.50 (D15 default) | 56.3% (76.7 / 35.9) | 75.5% (86.4 / 64.7) | 38.0% | 97.3% |
| `whole`, 1.5 s, 0.70 | 21.1% (35.0 / 7.1) | 40.8% (57.5 / 24.1) | 14.5% | 87.3% |
| `binary`, 1.5 s, 0.80 | 38.6% (52.1 / 25.1) | 74.3% (86.4 / 62.3) | 11.6% | 98.5% |
| **`binary`, 1.0 s, 0.85 (chosen)** | **37.2% (52.5 / 21.9)** | **73.6% (88.8 / 58.3)** | **12.3%** | **98.8%** |
| `binary`, 1.0 s, 0.80 | 42.1% (58.3 / 25.8) | 76.7% (91.2 / 62.1) | 13.6% | 99.0% |

The binary gate cuts calm false triggers by about a third on unseen CREMA-D
actors (56.3% → 37.2%) and by two thirds on RAVDESS/TESS (38.0% → 12.3%) at
nearly the same recall. Raising the old head's threshold does not do this:
at 0.70 it loses almost half its recall. The 1.5 s / 0.80 cell is within
noise of the chosen one (about ±5 points per rate); the rule broke the tie.
Full grids: `shield_models/exported/ser_w2v_binary_evaluation.json`.

**Frozen 584-clip set** (`live_eval.py`, report only, nothing tuned; both rows
on the same commit with faster-whisper `tiny.en`, spoken toxicity, WebRTC VAD,
fallback `idle`; results in `datasets/raw/live_eval/ser_d24/`, git-ignored).
The `whole` row reproduces D21 "after, 0 dB" exactly.

| Measure | `whole` @0.50, 1.5 s | **`binary` @0.85, 1.0 s** |
|---|---|---|
| SER trigger rate per speech chunk / per clip | 37.0% / 84.3% | **29.9% / 74.0%** |
| Calm CREMA-D sentences allowed | 16 / 50 | **31 / 50** |
| Angry CREMA-D sentences warned | 43 / 50 | **48 / 50** |
| CREMA-D clips, aggressive vs not (clip argmax, 300) | 57.0% | **74.7%** (recall 81.3%, calm 68.0%) |
| MuTox toxic clips masked or muted | **43 / 134** | 41 / 134 |
| MuTox clean clips masked or muted | 0 / 150 | 0 / 150 |
| CREMA-D clips masked or muted | 0 / 300 | 0 / 300 |
| Pipeline toxicity P / R / F1 | 1.000 / 0.321 / 0.486 | 1.000 / 0.321 / 0.486 |
| ASR calls (calm-speech fallback) | 740 (174) | 740 (250) |
| Compute savings, all calls / SER-gated only | 88.9% / 91.5% | 88.9% / **92.7%** |
| Expected-action accuracy | 77.4% | **80.5%** |
| SER latency p50 / p95 (ms) | 47.5 / 69.2 | 36.4 / 58.9 |

**Result.** The gate does what it is for: calm speech is allowed far more often
(31 against 16 of 50) and angry speech is caught more often (48 against 43 of 50).
Toxicity detection is unchanged: the same 43 insults are found in the
transcripts. Two of them now get `warn` instead of `mask`. In both, the
utterance did not trigger SER and was transcribed by the calm-speech fallback
(D16). The fallback's emotion term is P(aggressive), and the binary head
gives calm-sounding speech a lower value than the old head's
P(angry | disgust | fearful). So 0.4 × emotion + 0.6 × P(toxic) stays under
the 0.55 mask band. The D15 rule (≥ 60% of insults masked or muted) is still
far away; it is limited by toxicity recall (D16, D18), not by the gate.
`PIPELINE_TOXIC_MASK_IGNORES_EMOTION` (D16 C) masks a `toxic` label whatever
the emotion. It was not measured here and stays off.

**Trade-offs.**
- The labels the backend reports change from seven emotions to `aggressive` /
  `non_aggressive`. The frontend shows them with their own label, emoji and
  colour, and the emotion chart lists only the labels the active head sends.
  Dashboards that relied on per-emotion counts need `PIPELINE_SER_MODEL=whole`.
- CREMA-D shares its 12 sentences with the live test set, and 30 of its
  non-test actors are now training speakers. The live set's speakers are
  still unseen, but its sentences are not.
- Not re-measured: decision latency on the 1 480 s stream (`decision_latency.py`).
  The shorter window makes SER cheaper per chunk, so it should not get worse.

---

## D26. faster-whisper `base.en` (int8) as the default ASR model

**Decision.** `FASTER_WHISPER_MODEL` defaults to `base.en` (was `tiny.en`,
D13). Engine, int8 quantisation, decoding and guard thresholds are unchanged.
`scripts/fetch_models.sh` now caches `base.en`; the launchers warn when the
configured model is missing from `models_cache/`, because they start the
backend with `HF_HUB_OFFLINE=1`. Set `FASTER_WHISPER_MODEL=tiny.en` to go back.

**Why.** Toxicity recall is the bottleneck (D16, D18), and part of it is lost
in transcription: the spoken model flags 52 / 134 insults on ground-truth text
but 43 on live pipeline text. D13 kept `tiny.en` because `base.en` was too slow
for the 2 s buffer. Since D19 the buffer is 3 s.

**Ship rule** (fixed before the runs): more than 41 / 134 insults masked or
muted, no new false positive on the 150 clean MuTox and 300 CREMA-D clips,
100% of decisions within 3 s, and p95 decision latency well under the buffer.

**Frozen 584-clip set** (`live_eval.py`, current defaults: binary SER, spoken
toxicity, WebRTC VAD, fallback `idle`; both rows on the same commit, back to
back at `nice 10`; results in `datasets/raw/live_eval/asr_base_en/`,
git-ignored). The `tiny.en` row reproduces D24 exactly.

| Measure | `tiny.en` | **`base.en`** |
|---|---|---|
| MuTox insults masked or muted | 41 / 134 | **44 / 134** |
| MuTox clean / CREMA-D masked or muted | 0 / 150, 0 / 300 | 0 / 150, 0 / 300 |
| Pipeline toxicity P / R / F1 | 1.000 / 0.321 / 0.486 | 1.000 / **0.343 / 0.511** |
| WER, whole clip / pipeline | 9.4% / 13.7% | **7.8% / 11.5%** |
| Expected-action accuracy | 80.5% | **81.0%** |
| ASR calls | 740 | 740 |
| ASR latency p50 / p95 (ms)¹ | 452 / 671 | 836 / 1 208 |

¹ Load average 10–15 from other jobs during both runs; the ratio (about 1.8×)
is the comparison, not the absolute values.

Four insults gain `mask` or `mute` and one loses it. Each change follows its
transcript: `base.en` recovers "you're too *this*", "*say* that gay people",
"*are* modern terrorists" and "*see the main* authority … shut up"; it loses
"lesson, insecurity makes us *bitches*", which drops from `mask` to `warn`
although the transcript is now correct.

**Decision latency** (`decision_latency.py`, 1 480 s `natural_clean +
natural_toxic` stream, real time; the two engines back to back, load average
median 3.2 for `tiny.en` and 3.5 for `base.en`, maximum about 7 for both):

| Measure | `tiny.en` | **`base.en`** |
|---|---|---|
| Decisions | 342 | 344 |
| Decision latency p50 / p95 / max (ms) | 459 / 864 / 1 390 | 737 / 1 093 / 1 803 |
| Pipeline time p50 / p95 (ms) | 384 / 430 | 590 / 755 |
| In time at 3.0 s / 2.0 s | 100% / 100% | 100% / 100% |
| Mean muteable share at 3.0 s (flagged ranges) | 73.9% (72.0%) | 68.2% (66.6%) |

The `tiny.en` row is also the first decision-latency run with the D24 gate
(D24 left it unmeasured). An earlier `tiny.en` run at load median 4.2 (peaks 11.6) reached 799 /
1 139 / 4 152 ms and 98.2% in time at 3.0 s, so load matters more than the
model here.

**Rule outcome.** All four conditions hold: 44 > 41 insults, no new false
positive, 100% in time, and p95 1.09 s (max 1.8 s) against the 3 s buffer.

**Trade-offs.**
- About 280 ms more decision latency at p50 and 230 ms at p95, so about 6
  points less of a flagged range can still be muted at 3.0 s (73.9% →
  68.2%).
- Each Whisper call costs about 1.8× the CPU time. The calm-speech fallback
  (`idle`) runs only when no ASR call waits, so on a busy machine it may
  transcribe fewer calm utterances than `tiny.en` would.
- The gain is three clips out of 134, and the D15 rule (≥ 60% masked or
  muted) is still far away (32.8%).
- Machines whose `models_cache/` holds only `tiny.en` need
  `scripts/fetch_models.sh --skip-lfs` once (about 140 MB), or
  `FASTER_WHISPER_MODEL=tiny.en`.

---

# Related Documents

- `architecture.md`
- `delay-buffer-intercept.md`
- `results-and-limitations.md`
- `roadmap.md`
