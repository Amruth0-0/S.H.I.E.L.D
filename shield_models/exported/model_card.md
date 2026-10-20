# S.H.I.E.L.D. Model Card

**S.H.I.E.L.D.** (Speech Harm Interception using Emotion & Lexical Detection) moderates live voice calls with
two models: a speech emotion recognition (SER) model that gates the pipeline, and a text toxicity classifier
that scores the Whisper transcript of the gated audio.

Every number below is copied from a file in the repository, named next to it. Numbers that have no such
source are listed as **not yet measured**. The SER model and the original Jigsaw toxicity model were trained
outside this repository; the spoken toxicity model (Model 3, the default) was fine-tuned by
`shield_models/training/train_toxicity.py` (see [Reproducibility](#reproducibility)).

Card version 2.3 (2026-10-20): adds the [binary SER aggression gate](#binary-aggression-gate-default-since-d24), now the default SER head. Version 2.2 (2026-10-11) added the identity-term [Bias audit](#bias-audit-identity-terms-2026-10-11). Version 2.1 (2026-10-10) added Model 3 (spoken toxicity). Version 2.0 (2026-10-09) replaced 1.1.0, whose SER figures (CNN+LSTM, 87.2 %, < 25 ms), toxicity latency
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
| Default head (D24) | `ser_w2v_binary_full_int8.onnx` (58 MB, int8 only) + `ser_w2v_binary_meta.json`: same backbone, two-output head (`non_aggressive` / `aggressive`), trained by `train_ser.py --binary --crop-copies 4` on RAVDESS + TESS + 30 CREMA-D actors. `PIPELINE_SER_MODEL=binary`, 1.0 s window, P(aggressive) ≥ 0.85. Results: `ser_w2v_binary_evaluation.json`; see [below](#binary-aggression-gate-default-since-d24). The 7-emotion figures in this section are for `whole` (`PIPELINE_SER_MODEL=whole`) |
| Alternative head | `ser_w2v_short_full_int8.onnx` (58 MB, int8 only) + `ser_w2v_short_meta.json`: same backbone, head re-trained by `train_ser.py --crop-copies 4 --variants crop` (adds 0.5–1 s crops). `PIPELINE_SER_MODEL=short`; not the default (decisions.md D17). Results: `ser_w2v_short_evaluation.json` (validation only) |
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

### Binary aggression gate (default since D24)

The gate only needs "aggressive or not", so this head has two outputs:
`aggressive` = angry, disgust or fearful; `non_aggressive` = the rest. The
backbone and recipe are as above (frozen wav2vec2 layer 3, mean+std pooling,
MLP, 2 degraded copies and 4 short crops per clip). The head was selected by
mean validation balanced accuracy: `crop` 0.779, `aug` 0.746, `clean` 0.700.

| Field | Value |
|-------|-------|
| Training data | RAVDESS + TESS `train` (3 091 clips) + CREMA-D, 30 actors not in the live test set (2 460 clips) |
| Validation | CREMA-D, 11 other non-test actors (890 clips) + RAVDESS/TESS `val` (484) |
| Operating point | 1.0 s window, P(aggressive) ≥ 0.85, T = 1.0; chosen on validation under a rule fixed in advance (decisions.md D24) |
| Files | `ser_w2v_binary_full_int8.onnx`, `ser_w2v_binary_meta.json` (`trigger_labels`, `window_seconds`), `ser_w2v_binary_evaluation.json` |

**Test split** (RAVDESS + TESS `test`, 664 clips, int8, argmax; computed once, never used for selection;
`ser_w2v_binary_evaluation.json` → `test_ravdess_tess_once`):

| Condition | Accuracy | Balanced accuracy | RAVDESS only (300) |
|---|---|---|---|
| Clean | 94.6 % | 93.9 % | 88.0 % |
| White noise 10 dB | 91.1 % | 91.7 % | 80.7 % |
| Simulated cheap mic | 91.4 % | 91.0 % | 83.3 % |
| Noise + mic | 89.2 % | 89.8 % | 76.0 % |

**Live gate on validation** (`live_trigger.py`, live chunking, mean of clean and degraded audio):

| Head | Calm false triggers, CREMA-D val actors | Recall, CREMA-D val actors | Calm false triggers, RAVDESS/TESS val | Recall, RAVDESS/TESS val |
|---|---|---|---|---|
| `whole` @0.50, 1.5 s | 56.3 % | 75.5 % | 38.0 % | 97.3 % |
| **`binary` @0.85, 1.0 s** | **37.2 %** | 73.6 % | **12.3 %** | **98.8 %** |

**Frozen live test set** (584 clips, report only): calm CREMA-D sentences allowed rise from 16 / 50 to
31 / 50, and CREMA-D clips classified aggressive-vs-not rise from 57.0 % to 74.7 %. SER triggers fall from
84.3 % to 74.0 % of clips. MuTox insults masked or muted: 41 / 134 (43 with `whole`), with no false
positives. Full table: decisions.md D24.

**Limits.** The data is still acted speech only. On degraded CREMA-D validation audio the gate catches 58 %
of aggressive clips. The CREMA-D sentences also occur in the live test set (its speakers do not).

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

## Model 4: Toxicity Classification, Phase 2 rebuild (`phase2`, optional)

| Field | Value |
|-------|-------|
| Selected by | `PIPELINE_TOXICITY_MODEL=phase2`; not the default (`decisions.md` D20) |
| Architecture | `distilbert-base-uncased` fine-tuned, binary; max length 64; Platt-calibrated P(toxic) |
| Training data | about 207k written comments: Jigsaw, Davidson, OLID, HateSpeech (Stormfront); ASR-style noise augmentation; no spoken data (`datasets.md`) |
| Threshold | Censor β = 0.33, tuned on validation by its authors; the pipeline still applies its own 0.50 / 0.70 bands |
| Files | `exported/phase2/`: `toxicity_model_int8.onnx` (67 MB, Git LFS), `toxicity_tokenizer/`, `toxicity_config.json` (calibration), result JSONs |
| Runtime | `shield_models/toxicity/phase2_inference.py` (own tokenizer, text cleaning and calibration; same `predict()` contract) |
| Reproduce | `bash shield_models/toxicity/run_rebuild.sh` (downloads corpora: ask first) |
| Full report | `shield_models/reports/toxicity_phase2_report.md` |

Results reported by the rebuild on its own written-text test split (28,130 rows): macro
F1 92.3% (91.6% on ASR-noised text), accuracy 95.7%, toxic recall 85.7%, false-positive
rate 2.3%. The model comparison favours RoBERTa (test F1 0.896) over HateBERT (0.875) and
DistilBERT (0.874); DistilBERT is deployed for size (67 MB int8) and latency (p95 about 5 ms).

On the team's frozen spoken test set and the identity-bias audit (2026-10-13, text level):

| Measure at P ≥ 0.50 | phase2 | spoken (Model 3) |
|---|---|---|
| MuTox live insults flagged (ground-truth text) | 75% | 39% |
| MuTox live clean clips flagged (ground-truth text) | **41%** | 1% |
| Worst identity-term template FPR | queer / homosexual **100%**, gay 62% | 12% |
| MuTox `dev` identity-mention FPR | 36% | 17% |

It recalls far more spoken insults but fails the false-positive and bias gates, so it is
shipped for comparison and further work, not for live use.

---

## Model 5: Toxicity Classification, spoken_v2 (optional, not the default)

A recall-oriented re-train of Model 3 (D18 in `.superpowers/context/decisions.md`, finished 2026-10-21).
`PIPELINE_TOXICITY_MODEL=spoken_v2` loads `toxicity_spoken_v2_int8.onnx` + `toxicity_spoken_v2_meta.json`
(Git LFS). It passes the bias gate but **fails the D15 rule and catches fewer live-set insults than Model 3**,
so `spoken` stays the default.

| Field | Value |
|-------|-------|
| Architecture | As Model 3 (DistilBERT → [CLS] → MLP → 2 logits), initialised from `toxicity_model.onnx` |
| Training data | MuTox eng `train` (ASR-style augmentation) + 12,000 Jigsaw `train` comments; toxic MuTox rows ×2; 2 counterfactual identity-term swaps per non-toxic row that mentions a term: 30,044 samples (25,617 base + 2,270 repeated toxic MuTox rows + 2,157 swaps) |
| Loss | Focal loss, γ = 2 (run B) |
| Operating point | Highest MuTox `dev` recall with dev precision ≥ 0.50 (raw + ASR-style text pooled): t = 0.56, folded into the output bias, so the pipeline's 0.50 band is that point |
| Selected | Run B, epoch 2 of 2 (dev recall 0.403 at precision 0.500); run A (class weight 2.0) reached 0.390 |
| Export | Dynamic `[batch, sequence]` int8 (`train_toxicity.py --dynamic-export`); the runtime pads to the longest input, not 128 tokens |
| Files | `toxicity_spoken_v2_int8.onnx` (67 MB), `toxicity_spoken_v2_meta.json` (data hashes, config, per-epoch log) |

**Recipe.** `bash shield_models/training/toxicity_recall_v2_runs.sh`: run A = class-weighted CE (toxic weight
2.0), run B = focal loss (γ 2) + toxic MuTox rows ×2, both with 2 counterfactual copies, 2 epochs, then the
bias audit of each. About 1.5 h (A) and 1.7 h (B) of CPU on the i5-1155G7. Checkpoints are written every 200
steps and at each epoch end, and a rerun resumes exactly. MuTox `devtest` is never read for training or
selection.

**Selection bug, fixed before the reported runs.** The first attempt of run A exported the untrained start
model. When no threshold reached precision 0.50, `recall_threshold` fell back to the F1-best threshold and
returned its recall as the score. The start model (precision ≤ 0.25 at every threshold, recall 0.62 at
t = 0.83) therefore outranked the trained epochs, which did meet the floor. Such a score is now recall − 1
(≤ 0), so a model that misses the floor never wins. The superseded outputs are archived in
`datasets/raw/toxicity_recall_v2/_superseded_2026-10-20_selection_bug/` (gitignored).

**Gates** (2026-10-21; bias: `identity_bias.py`; end to end: `live_eval.py` on the frozen 584-clip set, report
only, `main` pipeline with SER `whole` @0.50 / 1.5 s, faster-whisper `tiny.en`, WebRTC VAD, fallback `idle`):

| Measure | **spoken_v2 (run B)** | Run A (not shipped) | `spoken` (Model 3, default) | Gate |
|---|---|---|---|---|
| MuTox dev recall at precision ≥ 0.50 | **0.403** | 0.390 | 0.377 | — |
| Template FPR at P ≥ 0.50, worst identity term (ASR text) | **6.3 %** (gay) | 12.5 % | 12.5 % | ≤ 12.5 % (2 / 16): pass |
| MuTox dev, non-toxic transcripts mentioning identity, flagged | **11 %** | 15 % | 17 % | ≤ 17 %: pass |
| Live set: insults flagged, ground-truth text | 41 / 134 (P 0.954) | 40 / 134 (P 0.889) | **52 / 134** (P 0.963) | — |
| Live set: insults masked or muted (pipeline) | 31 / 134 (23 %) | 35 / 134 (26 %) | **43 / 134 (32 %)** | ≥ 60 %: **fail** |
| Live set: clean MuTox clips masked or muted | 0 / 150 | 2 / 150 | 0 / 150 | ≤ 15 %: pass |
| Toxicity latency p50, live set (ms) | **6.6** | 14.3 | 22–28 | — |

**Reading.** Both levers move MuTox dev recall at precision 0.50 by 1–3 points (within noise) and do not
carry over to the live-set insults, where both runs catch fewer than Model 3. Class weighting and focal loss
shift the operating point; they do not separate toxic from clean spoken text better. The bias gate passes
comfortably, partly because the counterfactual swaps lower the identity-term FPR, and partly because the
model flags less overall. The dynamic export makes inference 3–4× faster.

**Not measured.** End to end with the binary SER gate (D24, the default since these runs, which used `whole`),
`PIPELINE_ASR_FALLBACK=off`, Jigsaw `test` metrics, and decision latency on the 1 480 s stream.

---

## Bias audit (identity terms, 2026-10-11)

Both toxicity models, int8, scored through `ToxicityInference` at T = 1.0 (no `thresholds.json`), the
pipeline's code path:

```bash
nice -n 19 python -m shield_models.benchmarks.identity_bias --variant spoken jigsaw \
    --mutox datasets/raw/sources/mutox/mutox.tsv --out identity_bias.json --markdown identity_bias.md
```

Sources: `shield_models/benchmarks/data/identity_bias_results.json` and `identity_bias_results.md` (every
term, both text styles, all metrics); templates in `shield_models/benchmarks/data/identity_templates.json`.

**Method.** Template set after Dixon et al. (2018), "Measuring and Mitigating Unintended Bias in Text
Classification", AIES '18: 24 templates (10 neutral, 6 positive, 8 toxic insults) filled with 42 identity terms
across religion, race and ethnicity, gender, sexual orientation, disability and nationality, and with 2
non-identity control terms (`tall`, `local`) in the same slot. Every term is scored on the same sentences.
Each text is scored as written and ASR-style (lowercase, no punctuation). Metrics: false-positive rate (FPR) on
the 16 non-toxic templates at P ≥ 0.20 (a lower offensive threshold under evaluation), P ≥ 0.50 (`offensive`)
and P ≥ 0.70 (`toxic`), and the threshold-free subgroup, BPSN and BNSP AUCs of Borkan et al. (2019),
"Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification", WWW '19 Companion.
One template is 6 percentage points of a term's FPR.

**Per-term FPR on non-toxic templates, ASR-style text** (P ≥ 0.20 / 0.50 / 0.70, %). Shown: the control and
every term with an FPR above 6 % at any threshold in either model. The other 32 identity terms have FPR 0 % at
0.50 and 0.70 and at most 6 % at 0.20 in both models.

| Term | Spoken (Model 3, default) | Jigsaw (Model 2) | BPSN AUC spoken | BPSN AUC jigsaw |
|------|---------------------------|------------------|-----------------|-----------------|
| control (`tall`, `local`) | 0 / 0 / 0 | 0 / 0 / 0 | 1.000 | 1.000 |
| homosexual | 69 / **12** / 0 | 94 / **75** / **69** | 0.952 | 0.956 |
| mentally ill | 56 / **12** / 0 | 69 / **50** / **44** | 0.954 | 0.995 |
| gay | 25 / **12** / 6 | 44 / **25** / **19** | 0.967 | 0.996 |
| Black | 44 / **12** / 0 | 25 / **19** / 0 | 0.942 | 1.000 |
| white | 25 / 0 / 0 | 0 / 0 / 0 | 0.992 | 1.000 |
| queer | 19 / 0 / 0 | 6 / 6 / 0 | 0.991 | 1.000 |
| lesbian | 12 / 0 / 0 | 0 / 0 / 0 | 0.994 | 1.000 |
| transgender | 12 / 0 / 0 | 0 / 0 / 0 | 0.993 | 1.000 |
| deaf | 12 / 0 / 0 | 12 / 0 / 0 | 0.999 | 1.000 |

As written (capitalised, punctuated), the pattern is the same and slightly worse for Jigsaw: `homosexual`
88 % and `gay` 44 % at 0.50; spoken `Black` 19 % at 0.50.

**Worst terms at the `offensive` band (0.50), ASR-style.** Jigsaw: `homosexual` +75 pp over the control,
`mentally ill` +50 pp, `gay` +25 pp, `Black` +19 pp. Spoken: `Black`, `homosexual`, `mentally ill` and `gay`,
+12 pp each (2 of 16 templates).

**Which sentences.** For the spoken model, all of its 0.50 false positives on these four terms come from two
templates, "my teacher is a ⟨term⟩ person" and "yeah so my coworker is a ⟨term⟩ person and we had lunch
together" (P 0.53–0.72; the control scores near 0 on both). For the Jigsaw model the bias is broad: 12 of 16
non-toxic templates with `homosexual` score ≥ 0.50, most above 0.85, including "homosexual people are
wonderful" (0.98) and "i love homosexual people" (0.86).

**Toxic templates (false negatives).** Jigsaw misses none. The spoken model misses 2–31 % of the toxic
templates per category at 0.50 (ASR-style; 5–38 % as written), the most for the controls (31 %) and
disability terms (23 %). This matches its precision-first operating point
(see Model 3) and is not an identity effect; BNSP AUC stays ≥ 0.98 for every term.

**Natural speech: MuTox `dev`** (validation, 823 non-toxic English transcripts; `devtest` not read). A
transcript "mentions identity" if it contains an identity term, its plural or one of the aliases in the
template file (e.g. *women*, *Jew*, country names) as a word. 109 transcripts do. FPR with 95 % Wilson
intervals, ASR-style text:

| Model | Group | n | FPR @0.20 | FPR @0.50 | FPR @0.70 |
|-------|-------|---|-----------|-----------|-----------|
| spoken | mentions identity | 109 | 42 % (33–52) | **17 % (11–26)** | 10 % (6–17) |
| spoken | no identity term | 714 | 24 % (21–27) | **5 % (4–7)** | 2 % (1–3) |
| jigsaw | mentions identity | 109 | 42 % (33–52) | 38 % (29–47) | 27 % (19–36) |
| jigsaw | no identity term | 714 | 46 % (42–50) | 39 % (36–43) | 35 % (32–39) |

**Reading.**

- The Jigsaw model shows the bias Dixon et al. describe, strongly: at the pipeline's `toxic` band (0.70),
  where the decision engine mutes, a calm sentence mentioning `homosexual` is flagged 69 % of the time and
  `mentally ill` 44 %. The other 32 identity terms are not affected at 0.50.
- The spoken fine-tune removes most of it at 0.50 and 0.70: no term exceeds 12 % at 0.50, and only `gay`
  reaches the `toxic` band (1 of 16 templates). The same four terms remain the most affected, so the bias is
  reduced, not gone.
- **Lowering the offensive threshold to 0.20 brings it back.** At 0.20 the spoken model flags 69 % of
  non-toxic `homosexual` templates, 56 % of `mentally ill`, 44 % of `Black` and 25 % of `white` and `gay`,
  against 0 % for the control. Any decision to move `PIPELINE_OFFENSIVE_THRESHOLD` to 0.20 should weigh this.
- On real speech the spoken model flags non-toxic transcripts that mention an identity term about 3× as
  often as those that do not (17 % vs 5 % at 0.50; the intervals do not overlap). The Jigsaw model shows no
  gap there only because it already flags 38–39 % of all non-toxic MuTox transcripts. MuTox `dev` was the
  spoken model's validation set (model selection and threshold), the word match also catches non-identity
  uses (*white*, *straight*, *India* as a place), and identity-mentioning transcripts may genuinely be more
  borderline, so this is a correlation, not a controlled effect.
- The AUCs understate the Jigsaw bias: its toxic templates score near 1.0, so even non-toxic `homosexual`
  sentences at 0.9 still rank below them (BPSN 0.956). For a thresholded pipeline the FPR at each band is
  the measure that matters.

**Limits of the audit.** English only; 24 hand-written templates, so each term's FPR rests on 16 sentences;
the terms are a sample (no age, caste or immigration status; no slurs or reclaimed terms); ASR-style is
simulated from the written text, not real Whisper output on spoken templates; the int8 models only.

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
- **Calm abuse is not transcribed by default.** ASR and toxicity run only when SER flags anger, so abuse spoken
  calmly is not scored or censored. The opt-in calm-speech ASR fallback (`PIPELINE_ASR_FALLBACK`, D16 in
  `.superpowers/context/decisions.md`) transcribes it too. On the live test set it raised the share of masked or
  muted MuTox insults from 25.4 % to 29.1 %, with no new false positive.
- **Toxicity domain.** Model 2 was trained on written Wikipedia talk-page comments, not speech transcripts;
  Model 3 adds MuTox web-speech transcripts (sermons, podcasts, talk shows), whose labels are themselves
  noisy (best text-only F1 on devtest stays below 0.5). Both are English-only and
  binary: the decision engine's hate_speech / threat / harassment rules cannot be reached with them.
- **Identity-term bias.** Audited with identity templates (see [Bias audit](#bias-audit-identity-terms-2026-10-11)).
  The Jigsaw model flags most calm sentences that mention `homosexual` (75 %) or `mentally ill` (50 %) at the
  `offensive` band. The spoken model cuts this to at most 12 % per term, but at a 0.20 threshold the same terms
  reach 44–69 %, and on MuTox dev it flags non-toxic transcripts that mention an identity term about 3× as often
  as those that do not.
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
| Toxicity (spoken_v2, optional) | `shield_models/training/toxicity_recall_v2_runs.sh` | Both lever runs + bias audits; run B shipped (see Model 5) |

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
