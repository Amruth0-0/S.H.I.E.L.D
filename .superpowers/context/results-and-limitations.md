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

---

# Limitations

1. **Calm-voiced abuse is never transcribed.** ASR runs only on utterances where SER
   triggered, so an insult said calmly passes as `allow`. This is the price of the
   compute savings.
2. **SER trained on acted speech.** RAVDESS and TESS contain a few dozen actors
   reading fixed sentences. On CREMA-D accuracy is near chance, so the SER gate acts
   mostly as a loudness and arousal detector.
3. **Toxicity trained on written comments.** The Jigsaw comments differ from
   spoken insults. The model also inherits Jigsaw's identity-term bias: sentences
   that mention identity groups are scored more toxic. This has not been audited
   here.
4. **Only the end of a long phrase can be muted.** With a 2.0 s buffer, audio older
   than 2 s has already played when the decision arrives. Utterance windows (up to
   4 s) make decisions arrive later than fixed windows did.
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
