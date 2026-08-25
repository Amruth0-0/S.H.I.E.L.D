# Model Performance Documentation

S.H.I.E.L.D. ML Models — Reference for architecture decisions, training
configuration, evaluation targets, threshold calibration, and known limitations.

---

## 1. Speech Emotion Recognition (SER)

### Supported Architectures

| Architecture | Description | Default |
|---|---|---|
| `cnn` | 2-D CNN over (freq, time) feature maps → global pool | |
| `bilstm` | Bidirectional LSTM over time axis | |
| `cnn_lstm` | CNN encoder → LSTM sequence model | ✅ |

### Input

| Property | Value |
|---|---|
| Feature type | MFCC (default), Mel spectrogram, Chroma |
| Feature shape | `(n_features, n_frames)` e.g. `(39, 94)` for MFCC |
| Sample rate | 16 000 Hz |
| Datasets | RAVDESS + TESS only |

### Emotion Taxonomy (7 classes)

| Index | Label | RAVDESS Code | TESS Code |
|---|---|---|---|
| 0 | neutral | 1, 2 (calm→neutral) | neutral |
| 1 | happy | 3 | happy |
| 2 | sad | 4 | sad |
| 3 | angry | 5 | angry |
| 4 | fearful | 6 | fear |
| 5 | disgust | 7 | disgust |
| 6 | surprised | 8 | ps (pleasant surprise) |

> RAVDESS "calm" (code 2) is merged into "neutral" to preserve 7 unified classes.

### Training Configuration (Sane Defaults)

| Parameter | Value |
|---|---|
| Architecture | `cnn_lstm` |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| LR scheduler | CosineAnnealingLR (T_max=epochs, eta_min=1e-6) |
| Batch size | 32 |
| Hidden dim | 256 |
| Dropout | 0.3 |
| Max epochs | 50 |
| Early stopping patience | 10 |
| Gradient clipping | max_norm = 1.0 |
| Loss | CrossEntropyLoss (class-weighted) |
| Splits | Speaker-independent (70/15/15) |

### Performance Targets

| Metric | Target |
|---|---|
| Accuracy | ≥ 85% |
| F1 Score (macro) | ≥ 0.80 |
| Inference latency (CPU, single sample) | < 30 ms |

> Targets apply to real RAVDESS + TESS data. Mock data smoke-tests will not hit these numbers.

### ONNX Export

| Format | File |
|---|---|
| FP32 | `shield_models/exported/ser_model.onnx` |
| INT8 | `shield_models/exported/ser_model_int8.onnx` |

Dynamic axes: `batch_size` and `n_frames` are dynamic — model accepts variable-length audio.

---

## 2. Toxicity Classification

### Model

| Property | Value |
|---|---|
| Architecture | `distilbert-base-uncased` (default) |
| Task | Binary sequence classification |
| Classes | 0 = non_toxic, 1 = toxic |
| Dataset | Jigsaw Toxic Comment Classification Challenge |

### Alternative Base Models

| Model | HuggingFace ID | Notes |
|---|---|---|
| DistilBERT | `distilbert-base-uncased` | Default — fastest, CPU-friendly |
| HateBERT | `GroNLP/hateBERT` | Pre-trained on hate speech Reddit data |
| RoBERTa | `roberta-base` | Highest accuracy, most compute |

### Jigsaw Label Mapping

The Jigsaw dataset has 6 binary toxicity columns. They are collapsed to a single label:

```
shield_label = 1 (toxic)     if ANY of [toxic, severe_toxic, obscene,
                                          threat, insult, identity_hate] == 1
shield_label = 0 (non_toxic) if ALL columns == 0
```

### Training Configuration (Sane Defaults)

| Parameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| LR scheduler | Linear warmup (6%) + cosine decay |
| Warmup ratio | 0.06 |
| Weight decay | 0.01 |
| Batch size | 32 |
| Max sequence length | 128 tokens |
| Max epochs | 5 |
| Early stopping patience | 3 |
| Gradient clipping | max_norm = 1.0 |
| Loss | CrossEntropyLoss (class-weighted for Jigsaw imbalance ~90% non-toxic) |

### Performance Targets

| Metric | Target |
|---|---|
| F1 Score (macro) | ≥ 80% |
| F1 Score (weighted) | ≥ 80% |
| Inference latency (CPU, seq_len=128) | < 80 ms |

### ONNX Export

| Format | File |
|---|---|
| FP32 | `shield_models/exported/toxicity_model.onnx` |
| INT8 | `shield_models/exported/toxicity_model_int8.onnx` |

---

## 3. Emotion Gate — Threshold Calibration

The SER model acts as a first-stage gate. Only audio segments that pass the gate
are forwarded to Whisper (ASR) and then to the Toxicity classifier.

### Gate Rule

```
forward_to_toxicity = True  if confidence > 0.7
                            OR emotion ∈ {angry, fearful, disgust}
```

### Rationale

| Condition | Reason |
|---|---|
| `confidence > 0.7` | High-confidence predictions of *any* emotion indicate clear speech worth analysing |
| `emotion ∈ {angry, fearful, disgust}` | These emotions are statistically correlated with toxic speech even at lower confidence levels |
| Threshold = 0.7 | User-specified. Higher → fewer false forwards; lower → fewer missed toxicity events |

### Calibration Guidance

To recalibrate the threshold for a specific deployment:

1. Collect SER predictions on a held-out validation set with toxicity ground truth.
2. Compute precision/recall at multiple thresholds (0.5, 0.6, 0.7, 0.8, 0.9).
3. Choose the threshold that maximises `F1(forward=True, actually_toxic=True)`.
4. Update `DEFAULT_CONFIDENCE_THRESHOLD` in `ser_inference.py`.

---

## 4. Domain Mismatch — Jigsaw vs ASR Transcripts

> [!WARNING]
> The Toxicity model is trained on **Jigsaw Wikipedia talk page comments**.
> At inference time it receives **Whisper ASR transcriptions of spoken audio**.
> These are different text domains.

### Known differences

| Aspect | Jigsaw (training) | Whisper ASR (inference) |
|---|---|---|
| Style | Written, edited | Spoken, spontaneous |
| Length | Often long paragraphs | Short utterances (< 20 words) |
| Punctuation | Standard | Minimal / absent |
| Vocabulary | Formal + slang | Colloquial, disfluencies |
| Capitalization | Mixed | Lowercase (Whisper default) |

### Mitigations applied

1. `TextPreprocessor.clean()` normalizes both training and inference text
   (lowercase, URL/mention removal, whitespace normalization).
2. The toxicity model is NOT aggressively cleaned during inference to preserve
   intent signals (e.g. speech disfluencies like "like", "um" are kept).
3. Class weighting during training reduces sensitivity to domain-specific patterns.

### Recommended future work

- Collect and annotate a small in-domain dataset of ASR transcripts.
- Fine-tune using continued training on in-domain samples.
- Consider using a model pre-trained on conversational text (e.g. Twitter/Reddit).

---

## 5. Quantization Report

Generated by `export_models.py` and saved to `shield_models/exported/quantization_report.json`.

| Model | Format | Expected size reduction | Expected latency reduction |
|---|---|---|---|
| SER | FP32 → INT8 | ~50–75% | ~20–40% |
| Toxicity | FP32 → INT8 | ~50–75% | ~20–40% |

> Exact numbers will vary by hardware. Run `benchmark_ser.py` and `benchmark_toxicity.py`
> after exporting to measure real numbers on your target machine.

---

## 6. Hyperparameter Search

Results are stored in:
- `shield_models/exported/best_hparams_ser.json`
- `shield_models/exported/best_hparams_toxicity.json`

If HPO has not been run, sane defaults (documented above) are used.
Run the search with:

```bash
python -m shield_models.training.hyperparameter_search --target both --trials 20
```

---

## 7. Reproduction

```bash
# 1. Install dependencies
pip install torch transformers scikit-learn librosa soundfile optuna onnxruntime numpy

# 2. Place datasets
#    datasets/raw/ravdess/  ← RAVDESS Audio_Speech_Actors_01-24.zip extracted
#    datasets/raw/tess/     ← TESS extracted
#    datasets/raw/jigsaw/train.csv

# 3. Run preprocessing pipeline
python -m shield_models.preprocessing.dataset_manager --generate-mock --process-all

# 4. Train SER
python -m shield_models.training.train_ser --arch cnn_lstm --epochs 50

# 5. Fine-tune Toxicity
python -m shield_models.training.train_toxicity --model distilbert-base-uncased --epochs 5

# 6. Export to ONNX + INT8
python -m shield_models.training.export_models

# 7. Benchmark
python -m shield_models.benchmarks.benchmark_ser
python -m shield_models.benchmarks.benchmark_toxicity
```
