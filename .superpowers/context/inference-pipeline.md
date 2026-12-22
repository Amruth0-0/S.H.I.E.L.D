# Inference Pipeline

This document describes the complete runtime execution flow of S.H.I.E.L.D., from the moment a user speaks until a moderation decision is displayed on the dashboard.

Unlike `architecture.md`, which describes the system structure, this document focuses on **how data flows through the system during inference**.

---

# Objectives

The inference pipeline is designed to:

- Process live audio streams.
- Detect emotions from speech.
- Generate accurate transcriptions.
- Detect toxic or abusive language.
- Combine multiple signals into a moderation decision.
- Provide results with minimal latency.
- Support future scalability.

---

# End-to-End Pipeline

```text
User Speech
      │
      ▼
Audio Capture
      │
      ▼
WebSocket Streaming
      │
      ▼
FastAPI Backend
      │
      ▼
Audio Preprocessing
      │
      ▼
Speech Emotion Recognition
      │
      ▼
Speech-to-Text (Whisper)
      │
      ▼
Text Preprocessing
      │
      ▼
Toxicity Classification
      │
      ▼
Decision Engine
      │
      ▼
Moderation Result
      │
      ▼
Dashboard Update
```

---

# Step 1 — Audio Capture

The user speaks through a microphone.

The frontend captures audio in small chunks suitable for streaming.

Responsibilities:

- Record microphone input.
- Buffer audio.
- Encode audio.
- Stream continuously.

Output:

```
Audio Chunks
```

---

# Step 2 — Audio Streaming

Audio chunks are transmitted to the backend using WebSockets.

Reasons for using WebSockets:

- Low latency
- Continuous streaming
- Bidirectional communication
- Reduced overhead

The backend should acknowledge incoming chunks when required.

Output:

```
Streaming Audio
```

---

# Step 3 — Audio Preprocessing

The backend prepares incoming audio before inference.

Possible operations include:

- Resampling
- Noise reduction
- Silence removal
- Normalization
- Voice Activity Detection (VAD)
- Audio segmentation

The preprocessing pipeline should remain independent of individual models.

## Voice activity detection and input level (D21)

Each session (and each `POST /sessions/{id}/analyze` upload or `live_eval` clip)
gets its own detector from `services/vad.py::build_vad()`, because both engines keep
per-stream state.

| Engine (`GET /health` `pipeline.config.vad_engine`) | When | Speech if |
|---|---|---|
| `webrtc` (default) | `webrtcvad-wheels` installed, `VAD_ENGINE=auto` | ≥ `VAD_SILENCE_THRESHOLD` (0.1) of the chunk's 20 ms frames are voiced at `VAD_MODE` (0) |
| `energy_adaptive` | webrtcvad missing, or `VAD_ENGINE=energy` | chunk RMS ≥ clamp(`VAD_ENERGY_FLOOR_RATIO` (2) × 10th percentile of the last 40 chunks' RMS, `VAD_ENERGY_MIN_RMS` (0.003), `VAD_ENERGY_THRESHOLD` (0.015)) |
| `energy_fixed` | as above with `VAD_ENERGY_ADAPTIVE=false` | chunk RMS ≥ 0.015 (the pre-D21 check) |

The backend logs a **WARNING** at startup when an energy engine is in use. Until
D21, webrtcvad was not installed and the fixed 0.015 check ran silently. It
passed no speech from a quiet headset at 100% gain (peaks around 0.008 RMS).

**Whisper input (option, off by default).** With `PIPELINE_INPUT_NORMALIZE=true`,
`utils/audio_level.py::normalize_level` raises each ASR window before
Whisper. The target is `PIPELINE_INPUT_TARGET_DBFS` (−20), measured as the RMS
of the louder half of its 20 ms frames. The gain is capped at
`PIPELINE_INPUT_MAX_GAIN_DB` (+20) and by a −1 dBFS peak limit, and the
function never attenuates. Only VAD-gated utterances reach it, and
`live_eval.py` applies it to its whole-clip Whisper check too. It stays off
because, on 240 CREMA-D validation sentences, Whisper `tiny.en` was not hurt
by quiet input: raw WER was 11.9 / 11.2 / 10.6 / 10.4% at 0 / −12 / −18 / −24 dB,
and normalized WER was 12.2 / 12.3 / 11.9 / 12.1%. Once the VAD lets quiet
speech through, the models need no gain.

**SER is not normalized.** The model scales its waveform to unit variance itself
(`shield_models/ser/model.py::normalize_waveform`). On 523 validation windows a
−18 dB gain moved P(angry | disgust | fearful) by 0.014 on average and flipped
1.5% of triggers at 0.50. Normalizing first flipped 1.0%, so it adds nothing.

Validation (`backend/evaluation/vad_validation.py`, 1 222 clips) and the
frozen-set before/after are in `decisions.md` D21.

Output:

```
Clean Audio
```

---

# Step 4 — Speech Emotion Recognition (SER)

Every speech chunk (500 ms, after VAD) is scored by the SER model.  On the
live WebSocket path this happens on a per-session worker task, never on the
receive loop (see "Live Scheduling" below).

The model does not see only the 0.5 s chunk: it scores the last
**1.0 s** (the default `binary` head's window, from its metadata) or
`PIPELINE_SER_WINDOW_SECONDS` (**1.5 s**, the 7-emotion heads, or whenever it is
set explicitly) of audio ending at the chunk's end, cut from the job's rolling window
(`ser_service.ser_analysis_audio`).  Chunks still arrive every 250 ms, and
the window only looks back, so no decision waits longer; the cost is SER
compute (≈ 2.5× a 0.5 s window, see *Short-window trigger* below).

SER v2 (`shield_models/inference/ser_inference.py`, metadata in
`shield_models/exported/ser_w2v_meta.json`) is one self-contained ONNX graph —
no Hugging Face download, works offline (only `onnxruntime` + `numpy`):

```text
PCM int16 ─► float waveform (16 kHz, ≥ 1 600 samples = 0.1 s)
          ─► ser_w2v_full_int8.onnx   (fp32 fallback: ser_w2v_full.onnx; Git LFS)
               [wav2vec2-base layers 0–3 ─► mean+std pool (1536-d) ─► z-normalise ─► MLP]
          ─► 7 logits (non-finite → error, pipeline falls back to neutral)
          ─► softmax(logits / T)   T = meta.temperature[PIPELINE_SER_TEMPERATURE]
                                   default "degraded" = 1.0
```

`PIPELINE_SER_MODEL` selects the head: `binary` (default since D24, see
*Binary aggression gate* below), `whole` (the file above, trained on whole
clips) or `short` (`ser_w2v_short_full_int8.onnx` +
`ser_w2v_short_meta.json`, int8 only, the same recipe also trained on
0.5–1 s crops).  Both have T("degraded") = 1.0, so switching the head alone
keeps the trigger at the same temperature.  `short` is not the default: see
*Short-window trigger* and decisions.md D17.

Calibration: `anger_threshold` (0.40) was tuned at T = 1.0
(`meta.anger_threshold_condition = "degraded"`), and the live path cannot
tell clean from degraded audio, so the default `PIPELINE_SER_TEMPERATURE` is
`"degraded"`.  The offline "clean" temperature (T = 0.614) sharpens the
distribution and would raise the trigger rate at the same threshold; only
switch it together with `PIPELINE_SER_AGGRESSION_THRESHOLD`.
`backend/tests/test_ser_calibration.py` guards this.

Labels: neutral, happy, sad, angry, fearful, disgust, surprised.

Trigger (emotion-aware): SER forwards audio to ASR only when

```text
max(P(angry), P(disgust), P(fearful)) ≥ PIPELINE_SER_AGGRESSION_THRESHOLD   (default 0.50;
                                                                            None = meta anger_threshold 0.40)
```

The metadata's 0.40 was tuned on whole clips.  With the 1.5 s window
(decisions.md D14) validation supports 0.50 and 0.60; the live default is 0.50,
chosen by the operating-point study on the frozen set under a rule fixed in
advance (D15).  Change the window and threshold together.

A confident "happy" or "surprised" prediction never triggers ASR.  When
triggered, `SERResult.emotion/confidence` report the aggression emotion that
fired; otherwise the top-1 prediction.

Example output:

```json
{
    "emotion": "angry",
    "confidence": 0.81,
    "triggered": true,
    "raw_scores": {"neutral": 0.05, "angry": 0.81, "...": 0.0}
}
```

The backend treats the model as a black box behind `RealSERInference`.

## Binary aggression gate (default, D24)

`PIPELINE_SER_MODEL=binary` (the default) loads `ser_w2v_binary_full_int8.onnx`
+ `ser_w2v_binary_meta.json`: the same frozen backbone and recipe with a
two-output head (`non_aggressive`, `aggressive`), trained on RAVDESS, TESS and
30 CREMA-D actors outside the live test set (`train_ser.py --binary`).

```text
PCM ─► last 1.0 s ─► ser_w2v_binary_full_int8.onnx ─► 2 logits ─► softmax (T = 1.0)
    ─► trigger when P(aggressive) ≥ 0.85
```

- The metadata carries `trigger_labels: ["aggressive"]`, `anger_threshold`
  0.85 and `window_seconds` 1.0. `pipeline/factory.py` uses them unless
  `PIPELINE_SER_AGGRESSION_THRESHOLD` / `PIPELINE_SER_WINDOW_SECONDS` are set
  explicitly (`ser_trigger_threshold`, `ser_window_seconds`).
- `SERResult.emotion` is `aggressive` or `non_aggressive`. The calm-speech
  fallback (D16) uses P(aggressive) as its emotion term.
- Chosen on validation with `live_trigger.py` under a rule fixed in advance:
  on the 11 held-out CREMA-D validation actors, calm false triggers fall from
  56.3% to 37.2% at 73.6% recall (old gate 75.5%); on RAVDESS/TESS validation
  from 38.0% to 12.3% at 98.8% recall. On the frozen set (report only), 31 of
  50 calm CREMA-D sentences are allowed (16 before). Tables: decisions.md D24.
- `live_trigger.py` scores P(aggressive) for any two-output model; it caches
  logits by model file name, so give each model its own name.

## Short-window trigger

SER v2 was trained on whole utterances.  On 0.5 s chunks its validation
clip accuracy falls from 92.5% (full clips) to 35.5%, and almost any speech
crosses the trigger: live, SER fired on 88% of the frozen test clips and
calm sentences got `warn` 68% of the time.

`shield_models/ser/live_trigger.py` replays the **validation** split
(RAVDESS actors 05 and 14, TESS split by word; 484 clips) through the live
chunking: 0.5 s chunks every 0.25 s, the backend's energy VAD (the engine before D21), one clip = one
utterance, the utterance goes to Whisper if any chunk fires.  Before the VAD,
each clip is scaled so its loudest chunk is at −20 dBFS RMS; without that,
the quiet RAVDESS recordings fail the absolute VAD threshold and most calm
RAVDESS clips are never scored.  SER normalises the waveform itself, so the
scaling changes only which chunks count as speech.

Validation split, 484 clips (204 angry/disgust/fearful, 280 calm); "false
trigger" = share of calm clips (neutral, happy, sad, surprised) sent to
Whisper, "recall" = share of angry/disgust/fearful clips sent; "degraded" =
mic band-limit + clipping + 10 dB white noise. Shipped int8 model, T = 1.0.

| Option | Window | False trigger, calm utterances (clean / degraded) | Recall, angry/disgust/fearful (clean / degraded) | Disgust recall (clean / degraded) |
|---|---|---|---|---|
| shipped setting | 0.5 s | 77.9% / 89.3% | 99.5% / 98.5% | 98.5% / 95.6% |
| (a) threshold 0.50 | 0.5 s | 61.4% / 76.1% | 95.1% / 91.2% | 85.3% / 79.4% |
| (a) threshold 0.60 | 0.5 s | 46.1% / 62.5% | 84.8% / 74.5% | 61.8% / 48.5% |
| (b) mean of 3 chunks | 0.5 s | 41.8% / 65.7% | 87.2% / 82.3% | 66.2% / 61.8% |
| (b) 2-of-3 chunks @0.50 | 0.5 s | 30.7% / 50.7% | 77.5% / 70.1% | 51.5% / 44.1% |
| (c) 1.0 s window @0.50 | 1 s | 41.1% / 60.4% | 99.5% / 93.1% | 100.0% / 79.4% |
| (c) 1.5 s window @0.50 | 1.5 s | 31.4% / 43.6% | 99.5% / 95.1% | 100.0% / 89.7% |
| **(c) 1.5 s window @0.60 (chosen)** | 1.5 s | 18.6% / 27.9% | 99.5% / 88.2% | 100.0% / 73.5% |
| (b)+(c) 1.5 s + mean of 3 @0.50 | 1.5 s | 12.5% / 23.2% | 98.5% / 83.8% | 97.1% / 61.8% |
| (d) reference: head re-trained, no crops | 0.5 s | 93.6% / 73.6% | 100.0% / 95.6% | 100.0% / 86.8% |
| (d) reference + 1.5 s + mean of 3 | 1.5 s | 28.2% / 13.2% | 98.0% / 95.6% | 97.1% / 88.2% |
| (d) crop head (`short`), T = 1.0 | 0.5 s @0.60 | 30.4% / 29.6% | 99.5% / 99.0% | 100.0% / 98.5% |
| **(d) crop head (`short`), T = 1.0** | 1.5 s @0.60 | **17.1% / 16.1%** | **100.0% / 100.0%** | 100.0% / 100.0% |
| (d) crop head (`short`), T = 2.19 (fitted, clean) | 1.5 s @0.60 | 15.0% / 10.4% | 100.0% / 98.5% | 100.0% / 98.5% |

The "(d) reference" rows use a head re-trained by the same recipe on the same
train split (no crops), at T = 1.0; its probabilities are near-saturated at
that temperature, so a higher threshold barely moves it. It is a reference for
a re-trained model, not a candidate.

The "(d) crop head" rows are `train_ser --crop-copies 4 --variants crop`
(4 random 0.5–1 s crops per training clip, half of them degraded, on top of
the clean and augmented clips; seed 42).  Head validation accuracy: 95.9%
clean, 93.4% degraded, 78.8% on 0.5 s windows, 88.0% on 1 s windows (the
shipped head: 35.5% on 0.5 s).  Calibration fitted T = 2.19 on clean
validation clips; the degraded condition stays at 1.0 as for the shipped
head.  On validation it is better than the shipped head at every window.

**It does not carry over to the live test set** (584 clips, report only,
main after #67, faster-whisper + spoken toxicity; run before D15 moved the default to 0.50):

| Head, 1.5 s window | Threshold | Trigger per clip / chunk | CREMA-D calm allowed | Pipeline toxicity F1 (recall) | Action accuracy | Compute savings |
|---|---|---|---|---|---|---|
| `whole` (D14) | 0.60 | 61.1% / 27.5% | **68%** | 0.366 (0.224) | 77.0% | 92.1% |
| `whole` (default, D15) | 0.50 | 72.1% / 38.2% | 58% | 0.405 (0.254) | 77.4% | 90.6% |
| `short` | 0.60 | 82.2% / 45.0% | 22% | 0.414 (0.261) | 75.5% | 89.2% |

On the live set, the crop head fires on 78% of calm CREMA-D sentences (its
most common prediction on calm live clips is disgust) and on the same share of MuTox toxic clips as the
default whole head at 0.50 (87.3%).  Its extra triggers are calm speech, and
its toxicity F1 is within one clip of the default's.  The
validation split is RAVDESS + TESS, the corpora the head was trained on, so
it cannot show this; a held-out CREMA-D validation split would.

Result: a 1.5 s window at threshold 0.60 (`single` rule) keeps the recall of
the shipped setting on clean speech (99.5%) and cuts calm-utterance false
triggers about 4× (77.9% → 18.6%; degraded 89.3% → 27.9%).  The price is
recall on degraded audio (98.5% → 88.2%, mostly disgust).  If that matters
more than compute, 0.50 with the same window keeps 95.1% degraded recall at
43.6% degraded false triggers.  Temporal smoothing (`mean`/`k-of-n` over the last chunks) helps at
0.5 s but adds little on top of the longer window, and needs per-utterance
state, so it is not used live.  Re-training the head with short crops
(`train_ser --crop-copies`, option d) wins on validation but not on the live
test set; it ships as `PIPELINE_SER_MODEL=short`, not as the default (D17).

Commands (validation only; the script refuses other splits):

```bash
python -m shield_models.ser.live_trigger --manifest ser_manifest.csv --data-root datasets/raw \
    --model shield_models/exported/ser_w2v_full_int8.onnx --out runs/ser/live_trigger.json
# out-of-domain check (CREMA-D held-out actors, see below)
python -m shield_models.ser.live_trigger --manifest datasets/metadata/ser_cremad_val.csv \
    --model shield_models/exported/ser_w2v_full_int8.onnx --windows 1.5 \
    --out runs/ser/live_trigger_cremad.json
```

### Out-of-domain check: CREMA-D held-out actors

The table above uses validation clips from the training corpora. That
validation can mislead. The crop-trained head (`train_ser --crop-copies`,
`ser_w2v_short_full_int8.onnx`, branch `feat/ser-crop-head`) beat the shipped
head there: at 1.5 s and 0.60, false triggers were 17.1% / 16.1% against
18.6% / 27.9%. On the frozen live test set, though, it fired on 78% of calm
CREMA-D sentences, against 32% for the shipped head. Gate choices are
therefore also checked on a second validation split: 738 CREMA-D clips from
the 41 actors who are not in the live test set (`datasets.md` → *CREMA-D
held-out actors*). Of these, 369 are calm (neutral, happy, sad; CREMA-D has
no surprised) and 369 are angry, disgust or fearful. `live_trigger` refuses
the run if any of the live test set's speakers is in the manifest.

The table uses a 1.5 s window, the `single` rule, int8 models, T = 1.0, and
the same chunking, VAD and "degraded" condition as the table above.

| Head | Threshold | False trigger, calm (clean / degraded) | Neutral only (clean / degraded) | Recall, angry/disgust/fearful (clean / degraded) | Angry / disgust / fearful recall, clean |
|---|---|---|---|---|---|
| **shipped (whole clips), live default** | 0.50 | 74.5% / 39.0% | 80.5% / 30.9% | 85.1% / 57.7% | 82.1% / 85.4% / 87.8% |
| shipped (whole clips) | 0.55 | 64.5% / 28.5% | 69.1% / 23.6% | 78.3% / 46.1% | 77.2% / 78.9% / 78.9% |
| shipped (whole clips) | 0.60 | 56.9% / 21.1% | 62.6% / 15.4% | 72.1% / 36.0% | 74.8% / 70.7% / 70.7% |
| shipped (whole clips) | 0.65 | 46.1% / 14.4% | 52.8% / 10.6% | 62.1% / 28.7% | 64.2% / 61.0% / 61.0% |
| shipped (whole clips) | 0.70 | 37.7% / 9.5% | 39.8% / 7.3% | 54.2% / 19.5% | 57.7% / 51.2% / 53.7% |
| crop-trained | 0.50 | 89.4% / 62.9% | 93.5% / 58.5% | 93.2% / 77.0% | 92.7% / 94.3% / 92.7% |
| crop-trained | 0.55 | 88.3% / 60.2% | 93.5% / 56.1% | 92.7% / 76.1% | 91.9% / 94.3% / 91.9% |
| crop-trained | 0.60 | 86.7% / 57.5% | 91.9% / 53.7% | 92.4% / 74.2% | 91.1% / 94.3% / 91.9% |
| crop-trained | 0.65 | 84.8% / 55.6% | 89.4% / 52.0% | 91.1% / 71.8% | 89.4% / 93.5% / 90.2% |
| crop-trained | 0.70 | 84.3% / 51.2% | 87.8% / 46.3% | 90.5% / 69.4% | 88.6% / 93.5% / 89.4% |

What the table shows:

- **This split reproduces the live ranking; the in-domain split did not.**
  At 0.60 the crop-trained head fires on 92% of calm neutral clips, against
  63% for the shipped head. The crop head's probabilities are near
  saturated, so 0.50–0.70 barely moves it. It stays not recommended.
- **The shipped head separates CREMA-D poorly.** At the live default (0.50)
  it sends 74.5% of calm clips to Whisper, against 31.4% in-domain, and
  catches 85.1% of aggressive ones, against 99.5%. Raising the threshold
  trades the two almost one-for-one: 0.70 means 37.7% false triggers but
  54.2% recall. No threshold in this range gives a low false-trigger rate
  together with high recall.
- **Degraded audio lowers both rates here.** Noise flattens the model's
  output on unfamiliar speakers. In-domain, degraded audio raised false
  triggers instead.

The recommended setting for the 7-emotion head (1.5 s, 0.50; D14, D15) is
unchanged. The default head is now the binary gate (D24), which separates
CREMA-D better; it is compared on the 11 CREMA-D validation actors of
`ser_cremad_split.csv`, because the other 30 of these 41 actors are its
training speakers.
The thresholds trade calm false triggers against recall as in D15, and this
split does not favour another threshold or head. Before a new SER head or
gate setting replaces the shipped one, check it on this split as well as on
the RAVDESS + TESS validation split. A real improvement needs a head that
separates CREMA-D better (for example one trained on more corpora); it will
not come from tuning the threshold. Each rate is over 369 clips (123 for
neutral alone), so the 95% intervals are about ±5 points (±9 for neutral).

---

# Step 5 — Speech-to-Text

The utterance containing the triggering chunk is passed to Whisper once it
ends (see *Utterance Windows*).  Whisper output then passes the
*ASR Hallucination Guard* before it reaches the toxicity model.

## ASR engines

`ASR_ENGINE` selects the implementation behind `ASRService`
(`pipeline/asr_service.py`); both use the bounded decoding of D7 (English,
`temperature=0`, no conditioning on earlier text) and report the segment
confidence the hallucination guard needs.

| `ASR_ENGINE` | Service | Model setting | Runtime |
|---|---|---|---|
| `openai` | `WhisperASRService` | `WHISPER_MODEL_SIZE` (`tiny`) | openai-whisper on PyTorch, fp32 |
| `faster` (default) | `FasterWhisperASRService` | `FASTER_WHISPER_MODEL` (`base.en`, D26; `tiny.en` before) | faster-whisper on CTranslate2, `FASTER_WHISPER_COMPUTE_TYPE` (`int8`), `beam_size=1`, `ASR_CPU_THREADS` threads (0 = library default) |

Both load from the offline cache filled by `scripts/fetch_models.sh`
(`models_cache/whisper/<size>.pt`, `models_cache/faster-whisper/<name>/`, Hub
revisions pinned in `shield_models/model_cache.py`); a model missing from the
cache is downloaded on first use.  Compare engines with
`backend/evaluation/asr_benchmark.py` (WER and per-call latency on the frozen
live test set); D13 records the measured numbers.

Responsibilities:

- Convert speech into text.
- Preserve punctuation where possible.
- Support multilingual inference in future versions.

Example output:

```text
I am really frustrated with this situation.
```

---

# Step 6 — Text Preprocessing

Before toxicity detection, the transcription may undergo preprocessing.

Typical operations:

- Remove unnecessary whitespace.
- Normalize punctuation.
- Handle Unicode.
- Preserve contextual meaning.

Avoid aggressive cleaning that changes sentence intent.

---

# Step 7 — Toxicity Classification

The cleaned transcription is evaluated using a transformer-based NLP model
(DistilBERT, int8 ONNX), which outputs a single P(toxic). `PIPELINE_TOXICITY_MODEL`
picks the weights:

| Value | File | Trained on |
|-------|------|------------|
| `spoken` (default) | `toxicity_spoken_int8.onnx` | Jigsaw release fine-tuned on MuTox natural speech transcripts + Jigsaw (`shield_models/training/train_toxicity.py`) |
| `spoken_v2` | `toxicity_spoken_v2_int8.onnx` | Recall-oriented re-train of `spoken` (D18): focal loss, toxic MuTox rows ×2, identity-term swaps. Passes the bias gate, catches fewer live-set insults than `spoken` (31 against 43 / 134 masked or muted); dynamic-shape export, p50 6.6 ms. Optional |
| `jigsaw` | `toxicity_model_int8.onnx` | Jigsaw written comments only (original release) |

The `spoken` model's validation-chosen threshold (MuTox dev) is folded into its
output bias, so the bands below apply to both models unchanged. Accuracy of
both on held-out speech transcripts: `shield_models/exported/model_card.md`.

`RealToxicityInference` maps P(toxic) onto pipeline labels:

| P(toxic) | Label | Confidence |
|----------|-------|------------|
| ≥ `PIPELINE_TOXICITY_THRESHOLD` (0.70) | `toxic` | P |
| ≥ `PIPELINE_OFFENSIVE_THRESHOLD` (0.50) | `offensive` | P |
| otherwise | `safe` | 1 − P |

Labels the decision engine understands (the binary model currently produces
only safe / offensive / toxic):

- Safe
- Offensive
- Toxic
- Hate Speech
- Threat
- Harassment

Example output:

```json
{
    "label": "Toxic",
    "confidence": 0.91
}
```

---

# Step 8 — Decision Engine

The Decision Engine (`backend/pipeline/decision_engine.py`) combines the SER
and toxicity outputs into one **fusion score**:

```text
fusion = PIPELINE_EMOTION_WEIGHT × emotion_confidence
       + PIPELINE_TOXICITY_WEIGHT × P(toxic)        (P(toxic) = 1 − confidence for safe labels)
```

Rules, highest priority first:

| # | Condition | Action |
|---|-----------|--------|
| 1 | ASR fallback (transcription failed / timed out) | `flag_for_review` (`allow` for an untriggered utterance) |
| 2 | SER did not trigger and nothing was transcribed | `allow` (fast path) |
| 3 | toxic-tier label (`toxic`, `harassment`, `hate_speech`, `threat`, any unrecognised non-safe label) | fusion ≥ mute threshold → `mute`; ≥ mask threshold → `mask`; P(toxic) ≥ toxicity threshold with `PIPELINE_TOXIC_MASK_IGNORES_EMOTION` → `mask`; else `warn` |
| 4 | `offensive` | fusion ≥ mask threshold → `mask`; else `warn` |
| 5 | safe / unknown label | `warn` if SER triggered, `allow` for an untriggered utterance |

Rule 5's reason text tells the two labels apart: `safe` says the transcript is
safe; `unknown` (empty or guard-rejected ASR output, so toxicity never ran) says
no transcript was available and names the guard's rejection reason, so the warn
rests on emotion alone and never claims the speech was safe.

Untriggered utterances reach rules 3–5 only through the calm-speech ASR
fallback (`PIPELINE_ASR_FALLBACK`, *Utterance Windows* below, D16).  Their
emotion term is the strongest P(angry | disgust | fearful) in the utterance
(`aggression_result`), not the top-1 emotion, so a confident `neutral` never
counts as anger.  They fail open: a failed, empty (guard-rejected) or safe
transcript is `allow`, exactly as without the fallback.

**Toxicity-first rule** (`PIPELINE_TOXIC_MASK_IGNORES_EMOTION`, default off,
D16): a `toxic` label is masked at least, whatever the emotion; `mute` still
needs the fusion band, and `offensive` stays on the fusion bands (identity-term
audit, `model_card.md`).

A toxic or offensive label therefore never yields `allow`. The tiers cover
everything the binary classifier produces (safe / offensive / toxic) while
multi-class labels from other classifiers fall into the toxic tier
(`hate_speech` / `threat` are reported as "Critical severity" in the reason).

Thresholds (`PipelineConfig`, from Settings / `.env`):

| Setting | Default | Meaning |
|---------|---------|---------|
| `PIPELINE_FUSION_MUTE_THRESHOLD` | 0.70 | toxic-tier label muted at/above |
| `PIPELINE_FUSION_MASK_THRESHOLD` | 0.55 | non-safe label masked at/above (warn below) |
| `PIPELINE_THRESHOLDS_FILE` | unset | calibrated `thresholds.json`; its `fusion_theta` replaces the mute threshold |
| `PIPELINE_TOXICITY_THRESHOLD` / `PIPELINE_OFFENSIVE_THRESHOLD` | 0.70 / 0.50 | P(toxic) label bands (Step 7) |
| `PIPELINE_TOXICITY_MODEL` | `spoken` | toxicity weights: `spoken` (MuTox fine-tune), `spoken_v2` (D18, optional, fails the D15 rule) or `jigsaw` (original) (Step 7) |
| `PIPELINE_SER_MODEL` | `whole` | SER head: `whole` (whole clips) or `short` (also 0.5–1 s crops) (Step 4, D17) |
| `PIPELINE_TOXIC_MASK_IGNORES_EMOTION` | `false` | toxicity-first rule above (D16) |

`PipelineConfig` rejects `mask > mute` or `offensive > toxicity` thresholds.

Text-only moderation (`POST /sessions/{id}/analyze-text`) uses
`DecisionEngine.decide_text`: no audio, so fusion = P(toxic) and a safe label
is `allow`; non-safe labels follow rules 3–4.

The decision logic stays configurable and independent of individual models.

---

# Step 9 — Moderation Event

For every decision on the ASR path (SER triggered), the worker:

1. persists it with `crud.persist_moderation_event` (decision row + audit entry),
2. records it with `latency_logger.record`,
3. sends a `moderation_event` message matching `frontend/src/types/index.ts → ModerationEvent`:

```json
{
  "type": "moderation_event",
  "payload": {
    "id": "42",
    "sessionId": "abc123",
    "timestamp": "2026-10-08T12:00:00+00:00",
    "emotion":  {"emotion": "angry", "confidence": 0.81, "timestamp": "..."},
    "toxicity": {"label": "toxic", "confidence": 0.97, "timestamp": "...", "isToxic": true, "score": 0.97},
    "transcript": "…",
    "severity": "mute",
    "action": "mute",
    "reason": "Toxic language detected: emotion='angry' (0.81), toxicity='toxic' (0.97), fusion=0.91. Muting.",
    "fusionScore": 0.91,
    "latencyMs": 412.3,
    "chunkId": "abc123_000012",
    "startSec": 2.75,
    "endSec": 3.25
  }
}
```

`id` is the persisted Decision row id (a UUID only if persistence failed), so
live events and `GET /sessions/{id}/events` share ids. Serialisation lives in
`backend/views/moderation_events.py`.

Mappings: `fearful → fear`, `surprised → surprise`; action
`flag_for_review → flag`; severity `allow → safe`, `mask / flag_for_review → flag`.

`toxicity.confidence` is the confidence of the predicted label, so a `safe`
label carries 1 − P(toxic). `toxicity.score` is P(toxic) for every label
(0 for `unknown`); the UI shows `score`, never `confidence`, as the toxicity
percentage.

Fast-path allows (SER not triggered) are only latency-logged — they are
neither persisted nor emitted, to avoid four DB rows and UI events per
second of speech.

### Live transcript (D22)

Every transcribed window is also sent as a `transcript` message, clean ones
included, after its `chunk_decision` / `moderation_event` (if any). It is
built by `inference_worker.build_transcript_message` and serialised by
`moderation_events.transcript_payload`. It matches
`frontend/src/types/index.ts → TranscriptEvent`:

```json
{
  "type": "transcript",
  "payload": {
    "id": "abc123:8",
    "sessionId": "abc123",
    "timestamp": "2026-10-18T12:00:00+00:00",
    "text": "see you at eight",
    "action": "allow",
    "severity": "safe",
    "toxicityScore": 0.004,
    "startSec": 2.0, "endSec": 3.75,
    "startChunkIdx": 8, "endChunkIdx": 14,
    "eventId": null,
    "persisted": false,
    "untriggered": true
  }
}
```

- `id` is stable per window (`<session>:<first seq>`; after a max-length cut the
  next window starts earlier than the cut, never at the same seq). The client
  replaces a line with the same id in place.
- `eventId` is the matching `moderation_event` id, or null when the window was
  not emitted as one (a clean fallback `allow`).
- A window with no text is sent only when it was acted on (e.g. an SER-only
  `warn`, shown as "[no words recognised]").
- `chunk_decision`, `moderation_event` and their seq ranges are unchanged.
  Clients that ignore unknown message types (the shell bridge, older
  dashboards) are unaffected.
- **Privacy:** a clean fallback transcript is shown but not persisted.
  `PERSIST_CLEAN_TRANSCRIPTS=true` stores it as an `allow` decision row with
  its audit entry (`inference_worker.should_persist`), still without a
  `moderation_event`. Flagged windows and triggered `allow`s are persisted as
  before (D10 retention applies). Transcript text never reaches the INFO log
  (`LOG_TRANSCRIPTS` adds it at DEBUG only).
- Without `PIPELINE_TRANSCRIBE_ALL`, the `idle` fallback skips calm
  utterances while another ASR call runs, so the transcript has gaps. The
  Console says so when `/health` reports `transcribe_all: false`.
- Only the live WebSocket path sends it; `POST /sessions/{id}/analyze` is
  unchanged.

The worker also reports its progress as `processing_status` messages, sent
only when the stage changes:

```json
{"type": "processing_status",
 "payload": {"stage": "transcription", "sessionId": "abc123", "chunkIndex": 12, "elapsedMs": 18.4}}
```

Stages: `emotion_detection` per speech chunk; `transcription` →
`toxicity_analysis` → `decision` once per ASR window (in utterance mode
usually after an `idle`, since the window closes on the silence that
follows); `idle` when the queue is empty. (`capturing` exists in the frontend type for the
demo mode only.)

### Offline analysis (same path)

`POST /sessions/{id}/analyze` decodes an uploaded file to 16 kHz mono PCM and
feeds it in 250 ms frames through the same `AudioChunker` (500 ms / 250 ms
overlap) → VAD → `run_inference_job` (SER → segmenter → ASR → guard →
toxicity → decision) used by the live worker. At the end of the upload, it
analyzes any trailing samples in an unpadded final window and flushes the last
utterance. Decoded clips shorter than 100 ms return 422 because they fall
below the speech emotion model's minimum input length. Triggered decisions
are persisted and returned as `ModerationEvent`s with a most-severe summary.
Send raw 16 kHz PCM as `audio/pcm` or `application/octet-stream`, and send MP3
without an ID3 tag as `audio/mpeg` so it can be distinguished from raw samples.

---

# Step 10 — Dashboard Update

The frontend updates the moderation dashboard in real time.

Possible updates include:

- Alert cards
- Session timeline
- Emotion charts
- Toxicity indicators
- Live notifications

The frontend should never perform moderation logic.

---

# Latency Goals

The pipeline should prioritize low latency.

Target:

| Stage | Target Latency | Notes |
|--------|----------------|-------|
| Audio Capture | < 20 ms | — |
| Streaming | < 50 ms | — |
| SER | < 30 ms (mock) / < 150 ms (real) | Runs on every chunk; measured ≈ 24 ms p50 / 30 ms p95 per 500 ms chunk (int8, see below) |
| Whisper (faster-whisper base.en int8, CPU) | < 1 000 ms | Runs only when SER triggers or the CPU is idle; `tiny.en` measured 597 ms p50 / 915 ms p95 per utterance under heavy background load (D13), `base.en` about 1.8× that (D26); decision latency p95 1 093 ms on the 1 480 s stream |
| Toxicity | < 80 ms (mock) / < 100 ms (real) | Runs only when ASR succeeds |
| Decision Engine | < 20 ms | Pure logic, no IO |
| Dashboard Update | < 50 ms | — |
| **End-to-end (full path)** | **< 1 000 ms** | SER + ASR + Toxicity + Decision |

These targets may evolve as the system matures.

## Measured SER latency (2026-10-09)

`python -m shield_models.benchmarks.benchmark_ser --precision {int8,fp32} --runs 500`
— `SERInference.predict` on a 0.5 s chunk, batch 1, warm (20 warm-up calls),
onnxruntime 1.29.0 CPU provider with default intra-op threads.

Hardware: 11th Gen Intel Core i5-1155G7 @ 2.50 GHz (4 cores / 8 threads),
15 GB RAM, Linux, `powersave` governor, laptop with other workloads running
(load average 2–5).

| Model | p50 (median of 5 runs) | p95 (median of 5 runs) | p50 range | p95 range | Process RSS | File |
|-------|------------------------|------------------------|-----------|-----------|-------------|------|
| `ser_w2v_full_int8.onnx` (default) | 24.1 ms | 30.0 ms | 13.8–37.6 ms | 15.7–51.8 ms | ≈ 895 MB | 58 MB |
| `ser_w2v_full.onnx` (fallback) | 26.9 ms | 35.4 ms | 17.6–34.2 ms | 29.1–53.7 ms | ≈ 970 MB | 126 MB |

Both are well inside the 150 ms real-model budget and below 10 % of real time
(RTF ≈ 0.05).

Since D14 the live path scores a 1.5 s window per chunk.  Measured on the same
laptop under heavy load (load average 13, 40 calls each, int8): 0.5 s → 46 ms
p50 / 99 ms p95, 1.0 s → 66 / 111 ms, 1.5 s → 117 / 132 ms.  About 2.5× the
0.5 s cost, still inside the 150 ms budget and the 250 ms chunk hop; re-measure
on an idle machine with `benchmark_ser`.  int8 is only ~10 % faster here, but it is half the size and
~80 MB lighter in RAM, so it stays the default.  Run-to-run spread is large
on this laptop (CPU frequency scaling + background load); re-measure on the
demo machine.  Most of the RSS (~740 MB) is the `shield_models.inference`
import (torch/transformers/pandas pulled in by other modules), not SER: the
int8 session itself adds ~100 MB.

---

# Rolling Audio Context Window

When SER triggers on a 500 ms chunk, forwarding only that chunk to Whisper
provides insufficient context for a coherent transcript.

Instead, the pipeline collects the last N seconds of audio (default: 4 seconds,
configurable via `PIPELINE_ASR_WINDOW_SECONDS`) from the session buffer and
passes this window to ASR.

This ensures the transcript covers the full utterance that triggered the alert,
not just the final 500 ms fragment.

The triggering chunk is always included as the final segment of the window.
The window is cut from `RollingAudioBuffer.recent_audio()` when the chunk is
enqueued, so worker lag never shifts it.

## Utterance Windows

Chunks overlap by 250 ms, so transcribing a window per triggered chunk would
re-run Whisper on the same audio four times a second.  The legacy fix — fixed
non-overlapping windows of ≥ 1 s — cut sentences wherever the threshold fell:
in the first live evaluation (2026-10-09) "Go away, you annoying piece of
trash" became "Go out there you annoying" + "peace of trash.", and toxicity F1
dropped from 0.97 (whole-clip Whisper text) to 0.73 through the live path.

`UtteranceSegmenter` (`services/inference_worker.py`, default
`PIPELINE_ASR_SEGMENTATION=utterance`) transcribes whole utterances instead:

- Every speech chunk (VAD) extends the open utterance, which starts at its
  first speech chunk.  SER runs on every chunk as before.
- The utterance is sent to Whisper **once**, and only if at least one of its
  chunks triggered SER (the strongest triggered SER result goes to the
  decision engine).  Untriggered utterances never reach Whisper, unless the
  calm-speech fallback below is on.
- It closes when
  - `PIPELINE_UTTERANCE_END_SILENCE_SECONDS` (0.5 s) of non-speech follow its
    last speech chunk — the receive loop enqueues one non-speech marker per
    pause once it is that long (`submit_silence`);
  - it reaches `PIPELINE_UTTERANCE_MAX_SECONDS` (4.0 s).  The next window then
    starts `PIPELINE_UTTERANCE_OVERLAP_SECONDS` (0.5 s) before the cut, so a
    word on the cut is transcribed whole at least once;
  - no job arrives for 1 s (the client stopped streaming), or the upload ends
    (`POST /sessions/{id}/analyze`).
- Index contract unchanged: the request ends at the utterance's last speech
  chunk and `asr_window_range` extends the decision's inclusive seq range back
  over the transcribed audio, so the range is exactly the utterance (plus the
  overlap after a cut).  Chunks straddling a speech edge count as speech, so a
  range can include one extra 250 ms slot at either end.
- Triggered chunks that did not themselves close a window are counted as
  `asr_debounced`.

Fragments also caused false **mutes**: in a 300-clip CREMA-D evaluation
(50 unseen speakers) all 5 clean sentences that were muted came from partial
windows — e.g. "I wonder what this is about" → "I wonder what the fuck", "The
airplane is almost full" → "The Airplayers Those fools" — while DistilBERT
scored the true sentences ≈ 0.0005.  Replaying those 5 clips with the real
models (2026-10-09):

| Clip | `debounce` windows → action | `utterance` window → action |
|------|------------------------------|-----------------------------|
| crema1005 angry | "The airplane is up." + "almost bull" → **mute** | "The airplane is almost full." → warn |
| crema1006 angry | "" (guard / empty) → warn | "I wonder what this is about." → warn |
| crema1036 happy | "The Airplayers" + "" → warn | "The airplane is almost full!" → warn |
| crema1072 angry | "I wonder what the fuck" → **mute** | "I wonder what this is about." → warn |
| crema1072 disgust | "" + "like a new alarm." + "" → warn | "I would like a new alarm clock." → warn |

(`warn` is the SER-only outcome: SER still triggers on calm speech.)  The
fragments are kept as regression tests in `tests/test_asr_segmentation.py`.

### Calm-speech ASR fallback (D16)

`PIPELINE_ASR_FALLBACK` (default `idle` since D19) also sends utterances in which no chunk
triggered SER to Whisper (`AsrRequest.untriggered`), cut and closed exactly like
triggered ones, with the same seq-range semantics:

| Mode | Untriggered utterance is transcribed… |
|------|----------------------------------------|
| `off` | never (the D11 behaviour) |
| `always` | every time (evaluation) |
| `idle` | only when the session queue is empty and no ASR call is in flight in any session (`ModerationPipeline.asr_busy`); otherwise it is dropped and counted as `asr_fallback_skipped`, so a triggered decision is never delayed |

`PIPELINE_TRANSCRIBE_ALL=true` (live transcript mode, D22) overrides the
setting with `always` (`settings.asr_fallback_mode`, also reported as
`/health` `pipeline.config.asr_fallback`, with `transcribe_all`).

- Fallback calls go through the same hallucination guard and toxicity model,
  and count in `asr_invocations` and in `asr_fallback_invocations`.
- Their `allow` decisions are not emitted as decisions (`should_emit`) and not
  persisted unless `PERSIST_CLEAN_TRANSCRIPTS`. Their text still reaches the
  live transcript (`transcript` message, D22). Any other action is emitted as a
  normal `chunk_decision` / `moderation_event`.
- Untriggered utterances have low emotion, so most need the toxicity-first rule
  (Step 8) to reach `mask`.
- Only the `utterance` segmentation supports it; `debounce` ignores it.
- `live_eval.py` reports compute savings with and without the fallback calls.

`PIPELINE_ASR_SEGMENTATION=debounce` restores the legacy `AsrDebouncer`
(windows start where the previous one ended, ASR skipped until
`PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS` of new audio exist) for A/B evaluation.

### Latency and the delay buffer

A decision is late for slot *s* if it reaches the shell after *s* left the
delay buffer (2.0 s when this was written; 3.0 s since D19, which adds 1 s of
headroom to every figure below).  With `P` = queueing + Whisper + toxicity (live eval p95
≈ 0.42 s):

| Window closed by | Decision arrives after the window's **last** slot | After its **first** slot |
|------------------|-----------------------------------|--------------------------|
| silence | end-silence (0.5 s) + `P` ≈ 0.9 s worst case | utterance length + 0.5 s + `P` |
| max length | `P` ≈ 0.4 s | 4.0 s + `P` ≈ 4.4 s |

So the end of every window is always in time (≈ 1.1 s headroom), but only the
last ≈ 2.0 − 0.5 − `P` ≈ 1.1 s of a silence-closed utterance (≈ 1.6 s of a
max-length window) is still muteable: a toxic word early in a long utterance
is detected, logged and persisted, but may already have been played.  This is
the price of whole-sentence context (debounce windows were ≤ 1.25 s, so ~97 %
of each range was muteable).  Lower `PIPELINE_UTTERANCE_MAX_SECONDS` (e.g.
1.5) or raise the shell's delay buffer to trade context for coverage;
`evaluation/decision_latency.py` reports both "in time" and "range still
muteable" for any setting.

Measured A/B (2026-10-09, i5-1155G7, **machine heavily loaded** by another
job — load average ≈ 14, so absolute times are ≈ 3× the idle numbers above;
compare the two rows, not against the 2.0 s budget).  Stream: 24 real MuTox
clips (1–8 s each) separated by 1 s of silence, 131 s,
`decision_latency.py --wav`:

| Segmentation | Decisions | Shell latency p50 / p95 | Model time p50 | In time @ 2.0 s | Range muteable @ 2.0 s |
|--------------|-----------|-------------------------|----------------|-----------------|------------------------|
| `debounce` | 76 | 1 195 / 2 514 ms | 939 ms | 90.8 % | 56.0 % |
| `utterance` | 39 | 1 734 / 2 881 ms | 1 340 ms | 71.8 % | 13.3 % |

Utterance windows halve the Whisper calls and add ≈ 0.5 s (the end
silence) plus a longer decode to each decision.  Re-run both on an idle
machine before choosing the buffer for the demo.

## Streaming partial transcripts (D23)

A silence-closed utterance is decided only after it ends, so a long insult is
mostly played before its decision arrives (*Latency and the delay buffer*).
`PIPELINE_PARTIAL_ASR` (default `off`) transcribes the utterance **while it is
still open**:

| Setting | Default | Effect |
|---------|---------|--------|
| `PIPELINE_PARTIAL_ASR` | `off` | `triggered`: partials for utterances with an SER-triggered chunk; `all`: also calm ones (needs the calm-speech fallback) |
| `PIPELINE_PARTIAL_MIN_SECONDS` | 1.5 | First partial once the open utterance holds this much audio |
| `PIPELINE_PARTIAL_INTERVAL_SECONDS` | 1.0 | Next partial only after this much new audio |

- `UtteranceSegmenter.partial()` offers the audio from the utterance start to
  the latest speech chunk. Each partial re-transcribes the whole prefix (full
  overlap), so the text has the context of everything said so far. A partial
  never runs past `PIPELINE_UTTERANCE_MAX_SECONDS`: that cut is a normal window.
- `run_partial` starts one only when the session queue is empty and no ASR
  call is in flight; otherwise `asr_partial_skipped` is counted and the next
  chunk offers it again. Once started, it holds the worker like any Whisper
  call, so chunks can queue behind it and the utterance's final decision can
  wait. On a loaded laptop this lowered decisions in time at 3 s from 98.4% to
  94.0% (D23). Running partials beside the job loop instead was measured too and
  was worse. Calls count in `asr_invocations` and `asr_partial_invocations`.
- It goes through the same guard, toxicity model and decision engine. A
  `mask` / `mute` is sent at once as a `chunk_decision` with `"partial": true`
  for the prefix's seq range (`partial_decisions_emitted`). It is neither
  persisted nor sent as a `moderation_event`. Its text reaches the live
  transcript as a `partial` line, which the whole-utterance line (same `id`)
  replaces.
- The whole-utterance decision follows as usual. `keep_applied_action` raises
  it to the strongest partial action already sent, with a reason saying so.
  This matches the shell, which never downgrades (`decision_sync.rs`). A later
  decision may still escalate `mask` → `mute`.
- Uploads (`POST /sessions/{id}/analyze`) do not run partials. `live_eval.py`
  does: offline the queue is always empty, so every due partial runs (an upper
  bound on cost). `decision_latency.py` reports, per utterance and per masked or
  muted utterance, the share of the range that some decision (partial or final)
  reached while still buffered.

## ASR Hallucination Guard

Whisper can turn clipped audio or noise into degenerate text (one live-eval
clip became "H-H-H-H-…", which DistilBERT scored toxic → a false mute).
`pipeline/asr_guard.check_transcript` runs after every successful
transcription; output failing any check is logged
(`ASR output rejected (…)`) and replaced by an empty transcript, so no
toxicity call is made and the decision engine falls back to its emotion-only
rule (`warn` when SER triggered, never `mute`/`mask`).  The reason is kept on
`ASRResult.rejected_reason`.

| Check | Setting | Default |
|-------|---------|---------|
| Same word more than N times in a row (`H-H-H-H-H-H`) | `PIPELINE_ASR_MAX_WORD_REPEATS` | 5 |
| zlib compression ratio of the text (Whisper's repetition test) | `PIPELINE_ASR_MAX_COMPRESSION_RATIO` | 2.4 |
| Token-weighted mean log-prob of the decode | `PIPELINE_ASR_MIN_AVG_LOGPROB` | −1.0 |
| Highest segment no-speech probability | `PIPELINE_ASR_MAX_NO_SPEECH_PROB` | 0.8 |

The last two come from Whisper's segments (`ASRResult.avg_logprob`,
`ASRResult.no_speech_prob`, filled by both Whisper engines) and are skipped for
engines that do not report them.  On 59 real MuTox speech clips whisper-tiny
gave avg log-prob −0.19 … −0.85, no-speech ≤ 0.17 and compression ≤ 1.34, so
the defaults leave margin for real speech; Whisper itself already returns no
text for silence, noise and clipped tones.

---

# Live Scheduling (WebSocket)

```text
receive loop ──submit()──► per-session asyncio.Queue ──► SessionInferenceWorker
```

| Setting | Default | Effect |
|---------|---------|--------|
| `PIPELINE_INFERENCE_QUEUE_SIZE` | 8 | When full, the oldest pending chunk is dropped (`inference_dropped_overflow`) |
| `PIPELINE_STALE_CHUNK_SECONDS` | 2.0 | Chunks older than this when dequeued are dropped (`inference_dropped_stale`) |
| `PIPELINE_ASR_SEGMENTATION` | `utterance` | ASR windowing: `utterance` or legacy `debounce` (above) |
| `PIPELINE_UTTERANCE_END_SILENCE_SECONDS` | 0.5 | Non-speech that closes an utterance |
| `PIPELINE_UTTERANCE_MAX_SECONDS` | 4.0 | Longest window sent to Whisper |
| `PIPELINE_UTTERANCE_OVERLAP_SECONDS` | 0.5 | Overlap after a max-length cut |
| `PIPELINE_ASR_FALLBACK` | `idle` | Calm-speech ASR fallback: `off`, `always` or `idle` (above, D19) |
| `PIPELINE_TRANSCRIBE_ALL` | `false` | Live transcript mode: every utterance is transcribed (fallback `always`, D22) |
| `PERSIST_CLEAN_TRANSCRIPTS` | `false` | Also store clean fallback transcripts (D22) |
| `PIPELINE_PARTIAL_ASR` | `off` | Streaming partial transcripts: `off`, `triggered` or `all` (D23, above) |
| `PIPELINE_PARTIAL_MIN_SECONDS` / `…_INTERVAL_SECONDS` | 1.5 / 1.0 | When partials run |
| `PIPELINE_ASR_MIN_NEW_AUDIO_SECONDS` | 1.0 | Legacy `debounce` window length |
| `PIPELINE_INFERENCE_THREADS` | 2 | Shared thread pool for blocking model calls |

Measuring SER-gating savings: `GET /status` → `metrics.pipeline_counters`
(also `GET /health` → `counters`) reports cumulative `speech_chunks`,
`ser_invocations`, `asr_invocations`, `asr_debounced`,
`asr_fallback_invocations`, `asr_fallback_skipped`, `utterances` (ASR windows
the segmenter closed, admitted or not), `transcripts_emitted`,
`asr_partial_invocations`, `asr_partial_skipped`, `partial_decisions_emitted` and
`asr_per_speech_chunk` (ASR calls per speech chunk, fallback included; 1.0 =
no savings). `transcripts_emitted ÷ utterances` approximates the live
transcript's coverage (it also counts text-less flagged lines);
`decision_latency.py` reports the exact share with text.

---

# Failure Handling

## Model loading

Models are loaded once per process (`pipeline/factory.py`).  There is no
silent mock fallback: if any model fails to load (missing weights, Git LFS
pointer, missing dependency), the runtime is marked not ready and:

- `GET /health` → `status: "degraded"`, `pipeline.models.<stage>.error` explains why;
- `GET /health/ready` → 503;
- `/ws/audio/*` sends an `error` (`code: "models_unavailable"`) and closes with 1011;
- `POST /moderation/audio` → 503.

Mocks run only with `PIPELINE_MODE=mock`, and `/health` then reports
`pipeline.mode = "mock"`.

`/health` (and `/health/ready`) also report `pipeline.config`, the decision
settings in effect (`factory.engine_config`): `toxicity_model`, `asr_fallback`,
`toxicity_threshold`, `offensive_threshold`, `fusion_mute_threshold` (the
thresholds file's `fusion_theta` when `PIPELINE_THRESHOLDS_FILE` is present),
`fusion_mask_threshold` and `toxic_mask_ignores_emotion`.  The dashboard's
Settings → Decision Rules table shows them.

## Per-call failures

Each stage should fail independently.

Examples:

If SER fails or times out:

- Return neutral emotion, confidence 0.0.
- Do not forward to ASR.
- Decision engine returns allow (no signal to act on).

If Whisper fails or times out:

- Return `ASRResult(success=False, fallback=True)`.
- Decision engine defaults to `flag_for_review`.
- Never silently allow or crash the pipeline.

If Toxicity Model fails or times out:

- Return a safe fallback result (label=safe, confidence=0.0).
- Continue displaying emotion results.
- Decision engine produces a warn or allow outcome.

The pipeline degrades gracefully rather than terminating completely.

---

# Audit Log

Every moderation decision emits a structured audit log entry via Python's
standard logging module.

Fields included in every entry:

- `session_id`
- `action` (allow / warn / mask / mute / flag_for_review)
- `emotion` and `emotion_confidence`
- `toxicity` label and `toxicity_confidence`
- `fusion_score`
- `asr_fallback` flag
- `total_latency_ms`
- `timestamp`

Audit entries are prefixed `[AUDIT]` and written to the structured log output.
They feed the Logging & Audit stage in the system architecture and provide
the raw data for false-positive analysis during Phase 1 evaluation.

---

# Live Evaluation (labelled test set)

`backend/evaluation/live_eval.py` scores the whole pipeline on the team's
recordings (`datasets.md` → Live Test Set). From `backend/`, after
`git lfs pull`:

```bash
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --validate-only
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval            # all clips
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --limit 5  # smoke run
```

`--data` defaults to `datasets/raw/live_eval`, `--out` to `<data>/results`.
`PIPELINE_MODE` defaults to `real`; `PIPELINE_MODE=mock` runs the flow
without weights (report marked as mock).

**Validation** (always first): every `annotations.csv` row must name an
existing, readable clip of ≥ 0.5 s whose file name parses as
`<speaker>_<mic>_<noise>_<category>_<NN>.wav` and agrees with the
speaker/mic/noise columns, with an SER emotion label, `toxic` 0/1, a
transcript and no duplicate. Failing rows are excluded and listed
(`--strict` exits 1 instead). Warnings, kept: labels different from the
category defaults, non-16 kHz-mono audio (resampled), clips without a row.

**Path**: each clip is a fresh session replayed exactly like
`POST /sessions/{id}/analyze`: 250 ms frames → `AudioChunker` → VAD →
`run_inference_job` (SER → ASR debounce → ASR → toxicity → decision), no
persistence. Two extra calls per clip sit outside the moderation path:
toxicity on the annotated transcript, and Whisper on the whole clip
(`ModerationPipeline.transcribe`) followed by toxicity.

**Metrics** (`summary.json` / `summary.md`, plus `per_clip.csv` and
`per_clip.json` with every chunk's SER scores and decisions):

| Metric | Definition |
|--------|------------|
| SER accuracy, confusion matrix | Clip emotion = argmax of the mean SER probabilities over the clip's VAD speech chunks (`none` without speech) |
| Toxicity P/R/F1 | toxic = label `toxic` or `offensive`; three inputs: `ground_truth_text`, `asr_text` (whole-clip Whisper), `pipeline` (any gated decision toxic) |
| WER | Whole-clip Whisper vs annotated transcript; lower-cased, punctuation stripped; corpus WER = edits ÷ reference words |
| Expected-action accuracy | Clip action = most severe decision (mute > mask > flag_for_review > warn > allow; allow if nothing triggered) vs the category's expected action; also reported without `calm_toxic`, and `calm_toxic_caught` = share of calm insults acted on anyway |
| Trigger rate | Triggered ÷ speech chunks, and share of clips with any trigger |
| Compute savings | 1 − ASR calls ÷ speech chunks (the gate plus the debounce) |
| Transcript coverage (D22) | Utterances (ASR windows the segmenter closed) whose non-empty transcript is sent as a `transcript` line ÷ all utterances; also under the pre-D22 rule (`flagged_only`: only emitted `moderation_event`s showed text), with the WER of each shown text against the reference |
| Latency p50/p95 | SER per speech chunk; ASR, toxicity, pipeline total per decision; whole-clip ASR; real-time factor. Model time only: queueing and delivery are `decision_latency.py`'s job |

Every metric is also broken down per speaker, mic, noise and category. The
report records hardware, git commit, the loaded models (file names, sizes,
SHA-256) and the pipeline thresholds.

**Latency on real speech**: `--concat-for-latency DIR [--categories ...]`
(default `angry_clean angry_toxic`, optional `--gap` seconds of silence)
joins those clips into `DIR/concat_<categories>.wav` and prints the
`evaluation.decision_latency --wav` command to run on it
(`delay-buffer-intercept.md`).

First smoke run (2026-10-09, i5-1155G7, 3 `calm_clean` clips of one
speaker; not a result): plumbing works, WER 0.04, SER p50 15 ms, Whisper
p50 272 ms, savings 0.86, real-time factor 0.23 — but all three calm clips
were classified `fearful` and got `warn`. Watch the `calm_clean` row once
the full set is recorded.

---

# Structured Latency Instrumentation (Phase 2)

In addition to the `[AUDIT]` log, every decision now emits a `[LATENCY]` JSON
log line via `pipeline/latency_logger.py`:

```text
[LATENCY] {"session_id": "...", "chunk_index": 42, "ser_latency_ms": 12.4,
           "asr_latency_ms": 480.1, "toxicity_latency_ms": 95.3,
           "total_latency_ms": 587.8, "action": "mute",
           "pipeline_path": "full", "timestamp": 1700000000.0}
```

These records are parsed offline by `evaluation/latency_analysis.py` to compute
p50/p95/p99 distributions and recommend a delay buffer length for the Native
Shell intercept system.

See `context/delay-buffer-intercept.md` for the full Phase 2 intercept design.

Potential enhancements include:

- Streaming Whisper inference
- Speaker diarization
- Multi-speaker conversations
- Context-aware toxicity detection
- Model ensembles
- GPU inference optimization
- Distributed inference services
- Real-time translation
- Adaptive moderation thresholds

---

# Design Guidelines

When extending the pipeline:

- Keep stages independent.
- Avoid sharing internal model logic.
- Preserve consistent data contracts.
- Minimize end-to-end latency.
- Prefer asynchronous processing.
- Document all new stages.

---

# Related Documents

- project.md
- architecture.md
- datasets.md
- deployment.md
- coding-standards.md
