# S.H.I.E.L.D. Model Card

**S.H.I.E.L.D.** (Speech Harm Interception using Emotion & Lexical Detection) moderates live voice calls with
two models: a speech emotion recognition (SER) model that gates the pipeline, and a text toxicity classifier
that scores the Whisper transcript of the gated audio.

Every number below is copied from a file in the repository, named next to it. Numbers that have no such
source are listed as **not yet measured**. The SER model and the original Jigsaw toxicity model were trained
outside this repository; the spoken toxicity model (Model 3, the default) was fine-tuned by
`shield_models/training/train_toxicity.py` (see [Reproducibility](#reproducibility)).

Card version 2.1 (2026-10-10): adds Model 3 (spoken toxicity). Version 2.0 (2026-10-09) replaced 1.1.0, whose SER figures (CNN+LSTM, 87.2 %, < 25 ms), toxicity latency
figures and listed `.h5` / `.keras` files had no source artifact.

---

## Model 1: Speech Emotion Recognition (SER v2)

| Field | Value |
|-------|-------|
| Architecture | Frozen `facebook/wav2vec2-base`, transformer layer 3 → mean+std pooling (1536-d) → MLP head |
| Labels | neutral, happy, sad, angry, fearful, disgust, surprised (RAVDESS "calm" → neutral) |
| Input | Raw 16 kHz mono float32 audio |
| Training data | RAVDESS + TESS; augmented with white noise (5/10/20 dB) and a cheap-microphone model (training audio only) |
| Selected head | `aug` (chosen on validation, clean + degraded) |
| Files | `ser_w2v_full_int8.onnx` (58 MB, deployed) and `ser_w2v_full.onnx` (126 MB, fallback): single file, raw audio → logits, normalisation + backbone + head inside; `ser_w2v_meta.json`. Git LFS (`git lfs pull`) |
| Sources | `shield_models/ser/docs/decisions_log_entry.md`, `ser_w2v_evaluation.json`, `ser_w2v_latency.json`, `layer_sweep_results.csv` |

### Accuracy (offline test sets)

The headline figure is RAVDESS, whose test actors are not in training. TESS has 2 speakers who appear in
train, validation and test, so TESS accuracy (100 %) and the combined RAVDESS+TESS figures are not measures
of generalisation. RAVDESS test set: 5 actors, 300 clips. Source: `ser_w2v_evaluation.json` → `final_report`.

| Test condition | RAVDESS accuracy (95 % CI) | RAVDESS macro-F1 | Combined RAVDESS+TESS accuracy |
|----------------|----------------------------|------------------|--------------------------------|
| Clean | **72.7 %** (67.4 – 77.4 %) | 0.714 | 87.6 % |
| White noise 10 dB | 58.7 % (53.0 – 64.1 %) | 0.556 | 81.2 % |
| Simulated cheap mic | 68.0 % (62.5 – 73.0 %) | 0.665 | 85.5 % |
| Noise + mic | 59.7 % (54.0 – 65.1 %) | 0.592 | 81.2 % |

Layer choice: on RAVDESS test, the last layer scored 60.3 % and layer 3 scored 72.7 %; the layer was chosen on
validation accuracy only (`decisions_log_entry.md` item 2, `layer_sweep_results.csv`).

**Anger class** (the class that gates the pipeline), RAVDESS clean test, argmax decision: precision 0.733,
recall 0.825, F1 0.776 (40 clips). The anger-threshold figures in `ser_w2v_evaluation.json`
(`anger_test_*`) include TESS and are higher; use the RAVDESS figures.

The int8 models' accuracy has **not been measured**; all accuracy figures above are for the fp32 model.

### Accuracy on short windows (validation, 2026-10-10)

The live path scores 0.5 s chunks; the model was trained on whole utterances. Measured with
`python -m shield_models.ser.eval_windows` on the RAVDESS validation actors of the reproducible split
(actors 05 and 14, 120 clips), `ser_w2v_full_int8.onnx`, T = 1.0, trigger threshold 0.40, windows with
half-window hop, windows more than 25 dB below the clip's loudest window dropped (stand-in for VAD).
"False triggers" = windows of neutral/happy/sad/surprised clips whose `max P(angry, disgust, fearful)` ≥ 0.40.

| Window | Clean: accuracy (macro-F1) | Clean: trigger recall / false triggers | Mic + 10 dB noise: accuracy | Mic + noise: trigger recall / false triggers |
|--------|----------------------------|-----------------------------------------|-----------------------------|----------------------------------------------|
| Full clip | 92.5 % (0.917) | 100 % / 2.8 % | 74.2 % | 75.0 % / 12.5 % |
| 1.0 s | 46.0 % (0.401) | 75.4 % / 31.2 % | 37.9 % | 58.4 % / 26.6 % |
| 0.5 s | 35.5 % (0.292) | 73.6 % / 37.9 % | 25.8 % | 48.9 % / 35.8 % |

Caveats: the shipped model's own training/validation actors were not recorded and cannot be recovered
(per-actor accuracy does not separate seen from unseen actors), so actors 05 and 14 may have been in its
training set and the absolute figures are optimistic. The full-clip → window **drop** on the same clips is the
measured effect. Under mic + noise the energy gate keeps noise-only windows, which lowers those window figures.
On 0.5 s windows the predictions collapse onto fearful / angry / surprised (85 % of clean windows), so more than a
third of non-aggressive speech windows would forward audio to ASR.

**TESS "pleasant surprise".** The shipped model predicts *happy* for 88 % of TESS `ps` clips, including clips
from its training speakers, and every TESS validation error is `surprised → happy`. The recorded 100 % TESS
test accuracy is consistent with the original run having labelled TESS `ps` as happy (an inference; the
training code is lost).

### Calibration and threshold

Source: `ser_w2v_meta.json`, `decisions_log_entry.md` item 5.

| Parameter | Value | How it was chosen |
|-----------|-------|-------------------|
| Temperature, clean audio | T = 0.614 | Fitted on clean validation data. Lowers clean-test ECE from 0.0838 to 0.0397 |
| Temperature, degraded audio | T = 1.0 | Left uncalibrated. A validation-fitted value did not transfer to test in an earlier run, so this choice was informed by test results |
| Temperature in deployment | T = 1.0 | The module cannot tell clean from degraded audio. Backend default `PIPELINE_SER_TEMPERATURE="degraded"`; `meta.anger_threshold_condition` records it |
| Anger threshold | 0.40 | Chosen on validation at T = 1.0 (highest threshold within 0.005 F1 of the best) |
| Re-calibration (2026-10-10) | T(clean) = 0.743, threshold 0.50 | `shield_models/ser/calibrate_thresholds.py` on the reproducible validation split (484 clips, int8): F1 0.958 at 0.50 vs 0.950 at 0.40 for `max P(angry, disgust, fearful)`. Not applied to `ser_w2v_meta.json`; see `shield_models/README.md` |

### Latency (measured)

**Demo laptop (2026-10-09).** 11th Gen Intel Core i5-1155G7 @ 2.50 GHz (4 cores / 8 threads), onnxruntime
1.29.0, default intra-op threads, batch 1, warm, 0.5 s chunk, full `SERInference.predict` call. Median of 5 runs
of 500 calls (`python -m shield_models.benchmarks.benchmark_ser`):

| Model | p50 | p95 | p50 range over runs |
|-------|-----|-----|---------------------|
| `ser_w2v_full_int8.onnx` | 24.1 ms | 30.0 ms | 13.8 – 37.6 ms |
| `ser_w2v_full.onnx` | 26.9 ms | 35.4 ms | 17.6 – 34.2 ms |

The laptop used the `powersave` governor with other work running (load average 2–5), so runs vary.

**Colab (original export).** Source: `ser_w2v_latency.json`. Shared Colab VM (Intel Xeon @ 2.00 GHz, 2 vCPUs), batch 1, warm, 1 ONNX Runtime
thread. Backbone + head, layer 3.

| Window | ONNX fp32 p50 / p95 | ONNX int8 p50 / p95 |
|--------|---------------------|---------------------|
| 0.5 s | 191.6 / 347.2 ms | 103.1 / 190.2 ms |
| 1 s | 364.0 / 655.1 ms | 176.1 / 698.3 ms |

The original 30 ms target is **not met** in any configuration. The revised budget in the decisions log is
p95 ≤ 700 ms for a 1 s window, to be re-measured on the demo machine. These figures are not from the demo
machine.

### Earlier SER models (baselines, not deployed)

| Model | Test accuracy | Source |
|-------|---------------|--------|
| SVM-RBF | 71.8 % | `ser_baseline.json` |
| CNN + BiLSTM on MFCC (Phase 1) | 71.9 % (macro-F1 0.723) | `ser_evaluation.json` at commit `ef75013`; checkpoint `ser_model.pth` (no longer tracked) |
| wav2vec2-base last layer + MLP (SER v1) | 83.75 % (macro-F1 0.835) | `ser_evaluation.json`; files `ser_model.onnx`, `ser_model_int8.onnx`, `wav2vec2_norm_*.npy` |
| wav2vec2-base + MLP, earlier run | 85.1 % | `ser_evaluation_wav2vec2.json` (no matching model file) |

These are combined-test-set figures; the split and the RAVDESS-only accuracy were not recorded for them, so
they are not directly comparable with the 72.7 % above.

---

## Model 2: Toxicity Classification

| Field | Value |
|-------|-------|
| Architecture | `distilbert-base-uncased`, fine-tuned, binary (non_toxic / toxic) |
| Training data | Jigsaw Toxic Comment Classification (any of the 6 Jigsaw labels → toxic) |
| Hyperparameters | lr 2e-5, batch 32, max length 128, up to 5 epochs, early-stopping patience 3 (`toxicity_config.json`). No hyperparameter search was run |
| Training | The log has 4 epochs; best validation F1 0.9087 at epoch 2; ~1170 s per epoch (`toxicity_training_log.json`) |
| Files | `toxicity_model.onnx` (fp32, 265.2 MB), `toxicity_model_int8.onnx` (dynamic int8, 66.9 MB) |
| Sources | `toxicity_evaluation.json`, `toxicity_training_log.json` (restored from commit `ef75013`) |

### Accuracy (Jigsaw held-out test split, 23,814 comments)

| Metric | Value |
|--------|-------|
| Accuracy | 96.88 % |
| Macro-F1 | 0.913 |
| Toxic-class precision | 0.858 (2010 / 2344) |
| Toxic-class recall | 0.831 (2010 / 2418) |
| Confusion matrix [[TN, FP], [FN, TP]] | [[21062, 334], [408, 2010]] |

Precision and recall are computed from the confusion matrix. These are for the fp32 PyTorch model on written
Wikipedia comments; the int8 model's accuracy and accuracy on ASR transcripts have **not been measured**.

### Latency

**Not recorded.** The previous card's figures (p50 33.2 ms, p95 43.5 ms, p99 46.1 ms) have no stored benchmark
output. Re-measure with `python -m shield_models.benchmarks.benchmark_toxicity` and record the hardware.

---

## Model 3: Toxicity Classification, spoken (default)

The Jigsaw model (Model 2) fine-tuned on natural spoken toxicity. Selected with
`PIPELINE_TOXICITY_MODEL=spoken` (default); `jigsaw` selects Model 2.

| Field | Value |
|-------|-------|
| Architecture | Same graph as Model 2 (DistilBERT → [CLS] → Linear 256 → ReLU → Linear 2), initialised from `toxicity_model.onnx` |
| Training data | MuTox English `train` partition (13,617 transcripts of natural web speech, 17 % toxic) + 12,000 random Jigsaw `train` comments. Each MuTox sample is shown Whisper-style (lowercase, no punctuation) with probability 0.5 |
| Validation | MuTox English `dev` (973) for model selection and the threshold; 3,000 Jigsaw `val` comments as a regression check |
| Never used | MuTox `devtest`: the frozen test partition the live evaluation clips come from |
| Hyperparameters | 2 epochs, lr 2e-5 (linear, 6 % warm-up), batch 32, weight decay 0.01, max length 96 tokens, seed 42; CPU only (i5-1155G7, ~45 min per epoch) |
| Threshold | Validation-best P(toxic) = 0.33 (epoch 2), folded into the output bias: P ≥ 0.5 on the exported model ⇔ P ≥ 0.33 before folding, so the pipeline bands are unchanged |
| Files | `toxicity_spoken_int8.onnx` (dynamic int8, 66.6 MB, shipped via Git LFS). The fp32 export (265 MB) is not committed; the training script writes it |
| Sources | `toxicity_spoken_meta.json` (data hashes, config, per-epoch validation log, file hashes) |

Validation (MuTox dev, best threshold): F1 0.347 (Model 2) → 0.446 (epoch 1) → 0.450 (epoch 2).

### Accuracy (held-out, int8, P(toxic) ≥ 0.5 = `offensive` band, what the pipeline acts on)

Both models scored through `ToxicityInference` (`python -m shield_models.benchmarks.evaluate_toxicity`).
"ASR-style" is the same text lowercased without punctuation.

| Test set | Model | Precision | Recall | F1 | ROC-AUC | AP |
|----------|-------|-----------|--------|----|---------|----|
| MuTox eng devtest, ground-truth text (1,945; 337 toxic) | jigsaw | 0.291 | 0.712 | 0.413 | 0.739 | 0.440 |
| | **spoken** | 0.630 | 0.389 | **0.481** | **0.797** | **0.530** |
| MuTox eng devtest, ASR-style text | jigsaw | 0.282 | 0.709 | 0.403 | 0.735 | 0.449 |
| | **spoken** | 0.597 | 0.409 | **0.486** | **0.797** | **0.515** |
| Live evaluation MuTox clips, ground-truth text (284; 134 toxic) | jigsaw | 0.653 | 0.731 | **0.690** | 0.760 | 0.740 |
| | spoken | 0.963 | 0.388 | 0.553 | **0.830** | **0.825** |
| Jigsaw test split (23,814; 2,418 toxic) | jigsaw | 0.886 | 0.802 | 0.842 | 0.987 | 0.926 |
| | spoken | 0.890 | 0.757 | 0.818 | 0.981 | 0.905 |

Reading the table:

- The spoken model ranks spoken toxicity better on every set (higher ROC-AUC and AP, which do not depend on the
  threshold or on the share of toxic samples).
- At the shipped operating point it is **precision-first**: about half the false positives of the Jigsaw model
  on natural speech, at roughly half the recall. The threshold was picked on MuTox dev, where 15 % of samples
  are toxic, close to real traffic. The 284 live clips are balanced (47 % toxic) by construction, which favours
  a recall-heavy threshold, so F1 there drops even though ranking improves.
- To trade precision back for recall, lower `PIPELINE_OFFENSIVE_THRESHOLD`. On MuTox **dev** (validation), the
  spoken model at 0.2 has P 0.303 / R 0.700 vs the Jigsaw model at 0.5 with P 0.244 / R 0.660, so it is ahead
  at that operating point too. This was not re-tuned on devtest.
- Scripted text: on the Jigsaw test split the spoken model loses 0.024 F1 (macro-F1 0.912 → 0.900, accuracy 96.9 % → 96.6 %), mostly recall.

### Live evaluation (584 clips: 300 CREMA-D + 284 MuTox devtest, int8, i5-1155G7)

`backend/evaluation/live_eval.py`, pre-utterance-window pipeline (before PR #58) for both rows. The jigsaw row
combines the two stored runs of 2026-10-09 (`live_eval_mutox/results`, `live_eval/results_cremad`, commit
`f4daff4`); the spoken row is one run of all 584 clips (2026-10-10).

| Metric | jigsaw | spoken |
|--------|--------|--------|
| Toxicity, ground-truth text — P / R / F1 | 0.653 / 0.731 / 0.690 | 0.963 / 0.388 / 0.553 |
| Toxicity, whole-clip Whisper-tiny text — P / R / F1 | 0.636 / 0.627 / 0.632 | 0.976 / 0.298 / 0.457 |
| Toxicity F1, gated live pipeline | 0.490 | 0.315 |
| Expected-action accuracy (all 584) | 0.724 | 0.748 |
| `natural_clean` clips left alone (`allow`/`warn`) | 0.687 | 0.980 |
| `natural_toxic` clips masked or muted | 0.425 | 0.187 |
| CREMA-D clean clips scored toxic | 0 / 300 | 0 / 300 |

On real speech the spoken model almost never acts on clean talk (ground-truth text: 2 false positives in 450 clean clips, vs 52), but
it misses more abuse. Raising recall is a configuration choice (`PIPELINE_OFFENSIVE_THRESHOLD`, see above),
not something re-tuned on this test set.

---

## Not yet measured

| Claim | Status |
|-------|--------|
| Accuracy on live calls (spontaneous speech, real microphones and noise) | Not yet measured |
| SER accuracy on 0.5 s live chunks | Measured on validation (see *Accuracy on short windows*); not on live calls |
| Accuracy of the int8 SER model | Measured on validation windows (*Accuracy on short windows* uses the shipped int8 file); no int8 vs fp32 comparison yet |
| End-to-end latency (audio in → decision) | Measured on recorded speech streamed in real time on the i5-1155G7 laptop: p50 769 ms / p95 990 ms with utterance windows (`delay-buffer-intercept.md`); not yet with faster-whisper |
| Compute savings from gating ASR + toxicity on SER | Measured on the 584-clip live test set: 88% of speech chunks never reach ASR (`results-and-limitations.md`); live calls not measured |
| Latency on the demo machine | SER, ASR (D13) and end-to-end decision latency measured on the laptop above; a dedicated demo machine has not been measured |

---

## Limitations

- **Acted emotion.** RAVDESS and TESS are acted speech by 24 + 2 speakers. Accuracy on spontaneous call audio
  is expected to be lower. RAVDESS actors are North American and TESS speakers are female; other accents, ages
  and recording conditions are not covered. Details: `shield_models/ser/docs/bias_caveats.md`.
- **Small, tuned-on validation set.** Layer, head, calibration and threshold were chosen on a validation set with
  only 2 RAVDESS actors. The degraded test conditions are simulated, not real recordings.
- **Chunk length mismatch.** SER v2 was trained on whole utterances but the live pipeline scores
  0.5 s chunks. On validation, accuracy falls from 92.5 % (full clip) to 46.0 % (1 s) and 35.5 % (0.5 s), and
  the false-trigger rate rises from 2.8 % to 31–38 % (see *Accuracy on short windows*).
- **Calm abuse is never transcribed.** ASR and toxicity run only when SER flags anger. Abuse spoken calmly is
  never transcribed or scored, so it is never censored.
- **Toxicity domain.** Model 2 was trained on written Wikipedia talk-page comments, not speech transcripts;
  Model 3 adds MuTox web-speech transcripts (sermons, podcasts, talk shows), whose labels are themselves
  noisy (best text-only F1 on devtest stays below 0.5). Both are English-only and
  binary: the decision engine's hate_speech / threat / harassment rules cannot be reached with them.
- **Identity-term bias.** Classifiers trained on Jigsaw are known to over-score non-toxic text that mentions
  identity terms (Dixon et al., 2018, "Measuring and Mitigating Unintended Bias in Text Classification"). This
  model has not been audited for it.
- **Jigsaw licensing.** Jigsaw data is obtained through Kaggle under the competition's rules; the comment text
  comes from Wikipedia (CC BY-SA). The repository does not redistribute the text; check the Kaggle data page
  before sharing derived data.

---

## Reproducibility

The released SER and Jigsaw toxicity weights were not trained by code in this repository. SER v2 has a
committed recipe (`shield_models/README.md` → *SER v2 — Reproducible Recipe*). The spoken toxicity model is
reproducible end to end:

```bash
backend/venv/bin/python -m shield_models.training.train_toxicity \
    --mutox datasets/raw/sources/mutox/mutox.tsv \
    --jigsaw-manifest datasets/metadata/jigsaw_manifest.json
backend/venv/bin/python -m shield_models.benchmarks.evaluate_toxicity \
    --live-sources datasets/raw/live_eval/sources.csv --out toxicity_eval.json
```

It needs `git lfs pull` (it starts from `toxicity_model.onnx`), the cached tokenizer, the MuTox TSV and the
Jigsaw manifest (`.superpowers/context/datasets.md`). A per-epoch checkpoint in
`datasets/raw/toxicity_finetune/` lets an interrupted run resume. CPU threading makes reruns close to, not
bit-identical with, the shipped weights.

| Model | Where the released weights were trained | What the repo holds |
|-------|------------------------------------------|---------------------|
| SER v2 | External Colab notebook (not in the repo) | Recipe that rebuilds the architecture, preprocessing, labels, export and int8 quantisation (`shield_models/ser/`, `training/train_ser.py`), dataset scripts, `calibrate_thresholds.py`; evaluation, latency, layer sweep, decisions log, exported ONNX |
| Toxicity (jigsaw) | External run (not in the repo) | Training log, test metrics, exported ONNX |
| Toxicity (spoken) | `shield_models/training/train_toxicity.py` | Script, config + log + hashes (`toxicity_spoken_meta.json`), int8 ONNX |

SER v2 rebuild check: the public `facebook/wav2vec2-base` weights (frozen, first 3 layers) plus the head, `mu`
and `sd` read from `ser_w2v_full.onnx` reproduce its logits to ≤ 1.2e-5. Not recoverable from the shipped files:
the head's training hyperparameters, the exact augmentation parameters and the original RAVDESS/TESS split
lists. A rerun of the recipe therefore produces a new model of the same architecture, not the same weights.

## Usage

```python
from shield_models.inference import ToxicityInference

tox = ToxicityInference()                  # loads toxicity_spoken_int8.onnx
old = ToxicityInference(variant="jigsaw")  # loads toxicity_model_int8.onnx
print(tox.predict("Sample transcribed speech snippet"))
```

```python
from shield_models.inference import SERInference

ser = SERInference()        # loads ser_w2v_full_int8.onnx (fp32 fallback), T = 1.0
print(ser.predict(waveform_16k_float32))   # >= 1600 samples
```

See `ser_w2v_meta.json` for the input contract.
