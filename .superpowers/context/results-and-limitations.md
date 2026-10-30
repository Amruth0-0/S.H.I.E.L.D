# Results and Limitations

Measured results of the full pipeline on the frozen live test set, and the
limitations to state in the paper. Every number here comes from
`backend/evaluation/live_eval.py` (per-clip CSV/JSON plus `summary.md`) or
`backend/evaluation/decision_latency.py`, run with the real models on an
Intel Core i5-1155G7 laptop (8 CPUs, no GPU). How the test set is built is
described in `decisions.md` (D9); model details are in
`shield_models/exported/model_card.md`.

---

# Test Set

| Part | Clips | Speakers / sources | Labels | Licence |
|------|-------|--------------------|--------|---------|
| CREMA-D (acted) | 300 | 50 actors | 6 emotions, all clean | ODbL |
| MuTox English devtest (natural) | 284 (134 toxic, 150 clean) | 281 web sources | toxic / clean, emotion unknown | MIT |

The set is never used for training or tuning.

---

# Results Before Utterance Windows (commit f4daff4, 2026-10-09)

These runs used the legacy fixed 1 s ASR windows (`debounce`). Utterance-aware
windows (PR #58) were built in response to them; their results follow in the next
section.

## Speech emotion recognition (CREMA-D)

| Measure | Value |
|---------|-------|
| Clip accuracy (mean chunk probabilities → argmax) | 21.0% (chance ≈ 17%) |
| Recall: angry / fearful | 52% / 64% |
| Recall: neutral / happy / sad / disgust | 10% / 0% / 0% / 0% |
| SER trigger rate per speech chunk / per clip | 54% / 82% |

The model predicts "fearful" and "surprised" for most non-angry speech. It does
not generalise from the acted RAVDESS/TESS recordings it was trained on to other
actors.

## Toxicity (MuTox)

| Input to the classifier | Precision | Recall | F1 |
|-------------------------|-----------|--------|----|
| Ground-truth transcript | 0.653 | 0.731 | 0.690 |
| Whisper transcript of the whole clip | 0.636 | 0.627 | 0.632 |
| Live pipeline (SER-gated, 1 s windows) | 0.551 | 0.440 | 0.490 |

- On the team's scripted insults the same classifier reached F1 0.94, so natural
  spoken toxicity is much harder for this Jigsaw-trained model.
- Each step loses more: ASR errors cost 0.06 F1, and gating plus split windows cost
  another 0.14.

## Actions

| Category | Expected | allow | warn | mask | mute | Correct |
|----------|----------|-------|------|------|------|---------|
| CREMA-D calm (neutral) | allow | 20 | 30 | 0 | 0 | 40% |
| CREMA-D angry | warn | 2 | 45 | 0 | 3 | 90% |
| CREMA-D fearful / sad / happy / disgust | allow or warn | 47 | 151 | 0 | 2 | 99% |
| MuTox clean | allow or warn | 11 | 92 | 6 | 41 | 69% |
| MuTox toxic | mask or mute | 7 | 69 | 5 | 52 | 43% |

- All 5 CREMA-D mutes were clean sentences: a fixed window cut a fragment that
  Whisper misheard as an expletive.
- The whole-clip transcripts of those 5 clips were correct.
- One MuTox toxic clip got `flag_for_review` (not in the table).

## ASR and compute

| Measure | CREMA-D | MuTox |
|---------|---------|-------|
| Word error rate (Whisper tiny) | 12.0% | 12.3% |
| Compute savings: 1 − ASR calls ÷ speech chunks | 79.1% | 81.8% |

The savings come mostly from transcribing a window rather than every triggered
chunk, not from SER rejecting speech: SER triggered on 82–95% of clips.

## Latency

| Measure | Value |
|---------|-------|
| SER per 0.5 s chunk, p50 | 32–46 ms (idle machine) |
| Decision latency at the shell, p50 / p95 | 334 / 421 ms (first team recordings; D8) |
| Decisions in time at a 2.0 s buffer | 98.9% |

Stage latencies in the public-corpus runs are inflated by other work on the same
CPU and are not reported.

---

# Results With Utterance Windows (main after PR #58, 2026-10-10)

The same 584 clips and models, with the default `utterance` ASR segmentation and
the hallucination guard. SER and the text-only checks do not depend on the
windows, so they are unchanged (clip accuracy 21.0%; toxicity F1 0.690 on
ground-truth text and 0.632 on whole-clip ASR).

| Measure | Fixed 1 s windows | Utterance windows |
|---------|-------------------|-------------------|
| Toxicity F1, live pipeline (MuTox) | 0.490 (P 0.551, R 0.440) | **0.603** (P 0.617, R 0.590) |
| MuTox toxic clips masked or muted | 57 / 134 | **79 / 134** |
| MuTox clean clips masked or muted | 47 / 150 | 49 / 150 |
| CREMA-D clean clips muted | 5 / 300 | **0 / 300** |
| CREMA-D calm clips allowed | 40% | 32% |
| Expected-action accuracy, all 584 clips | — | 76.0% |
| Compute savings: 1 − ASR calls ÷ speech chunks | 79–82% | **88.0%** (639 / 5344) |
| Word error rate (all clips) | 12.0–12.3% | 12.2% |

- Utterance windows close most of the gap between the live pipeline and whole-clip
  ASR: F1 0.603 against 0.632.
- All false mutes on CREMA-D's acted clean sentences are gone.
- Fewer Whisper calls are made, because one call now covers a whole utterance.
- What remains is limited by the toxicity classifier itself (F1 0.69 even on
  ground-truth text) and by the SER gate: 12% of clips never trigger.
- Calm CREMA-D sentences get `warn` more often (68%), because SER triggers on 88%
  of clips.

Decision latency with utterance windows (284 MuTox clips streamed in real time,
`delay-buffer-intercept.md`):

| Buffer | Decisions in time | Share of the flagged range still muteable |
|--------|-------------------|-------------------------------------------|
| 2.0 s | 99.3% | 57% |
| 3.0 s | 99.5% | 81% |
| 4.0 s | 100% | 96% |

The p50 / p95 decision latency is 769 / 990 ms, against 334 / 421 ms with fixed
windows on the team recordings.

---

# Components Changed Since These Runs

`main` now differs from the pipeline measured above in three components. Their own
measurements are below; the full pipeline has not been re-run with all three yet.

| Component | Change | Measured on | Result | Source |
|-----------|--------|-------------|--------|--------|
| ASR | faster-whisper `tiny.en` int8 replaces openai-whisper `tiny` (PR #64) | 584 clips, whole-clip transcription | WER 12.2% → 9.4%; per-call latency about 20% lower | `decisions.md` D13 |
| Toxicity | Spoken model fine-tuned on MuTox `train` (PR #65), default | 284 MuTox clips, ground-truth text | P 0.65 → 0.96, R 0.73 → 0.39, F1 0.69 → 0.55, ROC-AUC 0.76 → 0.83 | `model_card.md` |
| SER (unchanged model) | Short-window accuracy measured (PR #63) | RAVDESS validation actors | Accuracy 92.5% full clip → 46.0% at 1 s → 35.5% at 0.5 s; 38% of non-aggressive 0.5 s windows trigger | `model_card.md`, `inference-pipeline.md` |

- The spoken toxicity model is precision-first at its validation-chosen threshold.
  It leaves clean speech alone but misses most insults; lowering
  `PIPELINE_OFFENSIVE_THRESHOLD` trades precision for recall (`model_card.md`).
- The SER numbers explain why the gate triggers on nearly all live speech. It was
  trained on whole clips and runs on 0.5 s chunks.

---

# Operating Point (main after PR #67, 2026-10-11)

The pipeline is now faster-whisper `tiny.en`, the spoken toxicity model and the
1.5 s SER window. Four validation-backed settings were run on all 584 clips and
chosen by a rule fixed in advance (`decisions.md` D15):

| SER / offensive | Toxic masked or muted | Clean masked or muted | Pipeline F1 | Compute savings |
|-----------------|-----------------------|-----------------------|-------------|-----------------|
| 0.60 / 0.50 | 22% | 0% | 0.366 | 92.1% |
| **0.50 / 0.50 (default)** | **25%** | **0%** | **0.405** | **90.6%** |
| 0.60 / 0.20 | 28% | 2% | 0.548 | 92.1% |
| 0.50 / 0.20 | 31% | 2% | 0.620 | 90.6% |

- The current system almost never acts on clean speech, but it masks or mutes only
  a quarter of natural insults.
- The target of at least 60% was not met by any setting.
- The losses were attributed to the SER gate (insults spoken calmly are never
  transcribed) and to the fusion bands (confident toxicity said calmly only gets
  `warn`). D16 measured both fixes: only the first one mattered, and the toxicity
  model is now the limit.

---

# Recall Fixes (D16, 2026-10-11)

Two opt-in settings, measured at the D15 default against the same rule
(`decisions.md` D16): **B** transcribes untriggered utterances
(`PIPELINE_ASR_FALLBACK`), and **C** masks every `toxic` label whatever the emotion
(`PIPELINE_TOXIC_MASK_IGNORES_EMOTION`).

| B / C | Toxic masked or muted | Clean masked or muted | Pipeline F1 | ASR calls | Compute savings |
|-------|-----------------------|-----------------------|-------------|-----------|-----------------|
| off / off (D15 default) | 25.4% | 0% | 0.405 | 500 | 90.6% |
| off / on | 25.4% | 0% | 0.405 | 500 | 90.6% |
| always / off | 29.1% | 0% | 0.469 | 724 | 86.5% (90.6% without fallback calls) |
| always / on | 29.1% | 0% | 0.469 | 724 | 86.5% |

- No setting met the 60% target. The team later turned B on in `idle` mode by
  default and kept C off (`decisions.md` D19).
- B adds 5 insults and no false positive, for 45% more Whisper calls.
- C changes nothing on this set: every `toxic` label already reaches the mask band.
- The toxicity model flags only 38.8% of the insults even on ground-truth
  transcripts, so the remaining gap is a toxicity-recall problem, not a routing one.

---

# Alternative Toxicity Model: Phase 2 Rebuild (2026-10-13)

A teammate's multi-source rebuild (`PIPELINE_TOXICITY_MODEL=phase2`, `decisions.md` D20)
flags 75% of the 134 MuTox insults on ground-truth text, against 39% for the default
spoken model. It also flags 41% of the 150 clean clips (1% for spoken), and up to 100% of
harmless template sentences that mention "queer" or "homosexual". Recall on spoken insults
is reachable with more and broader training data. Keeping false positives and identity
bias down at the same time is the open problem.

# Recall-Oriented Toxicity Re-train (D18, 2026-10-21)

Two re-trains of the spoken toxicity model were chosen on MuTox `dev` only
(highest recall with precision ≥ 0.50) and then checked against the bias gate
and the D15 rule (`decisions.md` D18, `model_card.md` *Model 5*). Frozen set,
report only, same pipeline as D21 (SER `whole`; not re-run with the D24 binary gate):

| Measure | `spoken` (default) | `spoken_v2` (run B, focal) | Run A (class-weighted) |
|---|---|---|---|
| MuTox dev recall at precision ≥ 0.50 | 37.7% | **40.3%** | 39.0% |
| Bias gate (worst template FPR / MuTox identity FPR) | pass (12.5% / 17%) | **pass (6.3% / 11%)** | pass (12.5% / 15%) |
| Insults flagged, ground-truth text | **52 / 134** | 41 / 134 | 40 / 134 |
| Insults masked or muted | **43 / 134 (32%)** | 31 / 134 (23%) | 35 / 134 (26%) |
| Clean MuTox clips masked or muted | 0 / 150 | 0 / 150 | 2 / 150 |

Neither run meets the D15 rule (≥ 60% of insults), and both catch fewer
insults than the default, so `spoken` stays the default. `spoken_v2` is kept as
an option: it has the lowest identity-term bias and is 3–4× faster (dynamic
input shape).

---

# Quiet Speech (D21, 2026-10-17)

Before D21, every result above was measured with the fixed RMS voice detector
(chunk RMS ≥ 0.015). It drops quiet speech: 26 of the 584 clips had no speech
chunk at all. With WebRTC VAD (mode 0), the frozen set was replayed at 0, −12
and −18 dB (`decisions.md` D21, report only):

| Measure | Before, 0 dB | After, 0 dB | Before, −12 dB | After, −12 dB |
|---|---|---|---|---|
| Clips with any speech | 558 / 584 | **584 / 584** | 329 / 584 | **584 / 584** |
| Pipeline WER (missing words count) | 20.5% | **13.8%** | 58.2% | **13.5%** |
| MuTox toxic masked or muted | 39 / 134 | **43 / 134** | 24 / 134 | **45 / 134** |
| MuTox clean masked or muted | 0 / 150 | 0 / 150 | 0 / 150 | 0 / 150 |
| Pipeline toxicity F1 | 0.469 | **0.486** | 0.304 | **0.503** |
| CREMA-D calm allowed | 29 / 50 | 16 / 50 | 49 / 50 | 16 / 50 |
| Compute savings | 86.5% | 88.9% | 81.4% | 88.7% |

A weak microphone no longer changes the result. The cost is more `warn` on calm
acted sentences, which SER now hears in full (limitation 2).

---

# Binary SER Gate (D24, 2026-10-20)

The default SER head is now a two-class aggression gate (`binary`, 1.0 s
window, P(aggressive) ≥ 0.85), also trained on 30 CREMA-D actors outside the
live test set. Its window and threshold were chosen on validation only
(`decisions.md` D24). Frozen set, report only, same commit for both rows:

| Measure | `whole` @0.50, 1.5 s (D21) | `binary` @0.85, 1.0 s |
|---|---|---|
| CREMA-D calm allowed | 16 / 50 | **31 / 50** |
| CREMA-D angry warned | 43 / 50 | **48 / 50** |
| SER trigger rate per chunk / per clip | 37.0% / 84.3% | **29.9% / 74.0%** |
| MuTox toxic masked or muted | **43 / 134** | 41 / 134 |
| MuTox clean masked or muted | 0 / 150 | 0 / 150 |
| Pipeline toxicity F1 | 0.486 | 0.486 |
| Compute savings, all / SER-gated | 88.9% / 91.5% | 88.9% / **92.7%** |
| Expected-action accuracy | 77.4% | **80.5%** |

Calm acted speech is allowed about twice as often, at the cost of two insults
that drop from `mask` to `warn`. Both were heard by the calm-speech fallback,
whose emotion term is now the lower P(aggressive). Toxicity detection itself
is unchanged.

---

# ASR Model base.en (D26, 2026-10-25)

With the 3 s buffer (D19) there is room for the larger Whisper model that D13
rejected at 2 s. `FASTER_WHISPER_MODEL` now defaults to `base.en` int8
(`decisions.md` D26). Same commit, both engines back to back, report only:

| Measure | `tiny.en` | **`base.en`** |
|---|---|---|
| MuTox insults masked or muted | 41 / 134 | **44 / 134** |
| MuTox clean / CREMA-D masked or muted | 0 / 150, 0 / 300 | 0 / 150, 0 / 300 |
| Pipeline toxicity F1 (P = 1.000) | 0.486 | **0.511** |
| WER, whole clip / pipeline | 9.4% / 13.7% | **7.8% / 11.5%** |
| Decision latency p50 / p95 (ms), 1 480 s stream | 459 / 864 | 737 / 1 093 |
| Decisions in time at 3.0 s | 100% | 100% |
| Mean muteable share at 3.0 s | 73.9% | 68.2% |

Better transcripts recover four insults and lose one. Decisions arrive about
0.25 s later, still at most 1.8 s after the end of the utterance, so a little
less of each flagged range can be muted. `FASTER_WHISPER_MODEL=tiny.en`
restores the faster model.

---

# Limitations

1. **Calm-voiced abuse is transcribed only when the CPU is free.** ASR runs on
   utterances where SER triggered; since D19 the calm-speech fallback
   (`PIPELINE_ASR_FALLBACK=idle`, the default) also transcribes untriggered
   utterances, but only when no other ASR call is waiting. On a busy machine an
   insult said calmly can still pass as `allow`. On the test set the fallback catches
   5 more insults (25.4% → 29.1%) for up to 45% more Whisper calls, with no new
   false positive (compute savings 90.6% → 86.5%).
   Even then most natural insults pass, because the toxicity model labels their
   transcripts safe (38.8% recall on ground-truth text). A recall-oriented re-train
   (D18, `spoken_v2`: class weighting or focal loss, toxic oversampling,
   identity-term swaps) did not raise it: 30.6% on the same texts. Changing the
   loss and sampling did not help; more or cleaner spoken training data (MuTox has
   about 2.3 k toxic English `train` rows) is the untested remaining lever.
2. **SER trained on acted speech.** All SER training data is acted: RAVDESS,
   TESS and, since D24, 30 CREMA-D actors, all reading fixed sentences. The
   7-emotion head is near chance on CREMA-D. The binary gate (D24) separates
   aggressive from calm speech better: 74.7% on the frozen CREMA-D clips, against
   57.0% for the old head mapped the same way. Still, 19 of 50 calm sentences get
   `warn`, and on degraded validation audio it catches only 58% of aggressive
   clips. Spontaneous speech is untested, because MuTox has no emotion labels. The
   CREMA-D sentences are shared with the live test set, but its speakers are not.
3. **Identity-term bias.** Audited on 2026-10-11 (`model_card.md`, *Bias audit*,
   PR #68).
   - The default spoken model is much less biased than the Jigsaw model it
     replaced, but not unbiased.
   - At the `offensive` band (P ≥ 0.50), neutral template sentences that mention
     "Black", "homosexual", "mentally ill" or "gay" are flagged 12% of the time,
     against 0% for control terms.
   - The Jigsaw model flags "homosexual" 75% and "mentally ill" 50% of the time.
   - On natural MuTox `dev` speech, non-toxic transcripts that mention an identity
     term are flagged 17% of the time (95% CI 11–26%), against 5% for other
     transcripts.
   - Lowering the offensive threshold to 0.20 would raise the template rate to
     44–69%, which is why it was not adopted (`decisions.md` D15).
4. **Only the end of a long phrase can be muted.** Audio older than the buffer has
   already played when the decision arrives. With utterance windows (up to 4 s) and
   the fallback on, about 71% of a flagged range can still be muted at the 3.0 s
   default (D19), against 40% at the earlier 2.0 s (D16 latency table). The cost is
   that every listener hears the conversation 3 s late. Calm-speech fallback decisions (D16) use the same windows, so the same
   applies to them. With the fallback on, decision
   latency on the 1 480 s natural-speech stream stayed at p50 ≈ 1.0–1.05 s and
   p95 ≤ 1.6 s, and 98–99% of decisions arrived within 2 s, under heavy background
   load (`decisions.md` D16). With the D21 voice detector, which bridges short
   pauses, utterances run longer (half reach the 4 s cap). The muteable share at
   3.0 s falls to 72.5%, against 79.1% with the old RMS check on the same commit
   (46.4% against 53.5% at 2.0 s). Latency stays at p50 / p95 757 / 1 005 ms, and
   every decision arrives within 2 s (`decisions.md` D21). Whisper `base.en` (D26)
   adds about 0.25 s: p50 / p95 737 / 1 093 ms against 459 / 864 ms for `tiny.en`
   on the same stream, all decisions within 2 s, and the muteable share at 3.0 s
   falls from 73.9% to 68.2%.
5. **Remote callers.** The moderated stream reaches a remote party only if the
   user routes it through a virtual device (D6).
6. **English only, single local machine** (D12).
7. **Test set.** CREMA-D emotions are acted and MuTox emotions are unlabelled, so
   there is no natural-speech emotion ground truth.

---

# Related Documents

- `decisions.md`
- `delay-buffer-intercept.md`
- `inference-pipeline.md` (Live Evaluation)
- `datasets.md`
