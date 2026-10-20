# Datasets

This document describes the datasets used throughout the S.H.I.E.L.D. project.

The project combines multiple machine learning tasks. Each task may use one or more datasets during training and evaluation.

This document serves as the source of truth for dataset organization, preprocessing, and usage.

---

# Dataset Principles

Datasets should be:

- Publicly available whenever possible.
- Properly licensed.
- Versioned.
- Reproducible.
- Documented.
- Kept independent from model code.

Large datasets should **not** be committed to Git. `datasets/raw/` and
`datasets/metadata/jigsaw_manifest.json` are in `.gitignore`; `datasets/README.md`
explains how to get each untracked file back.

---

# Tasks

The project currently contains three ML tasks.

| Task | Purpose |
|-------|----------|
| Speech Emotion Recognition | Detect speaker emotion |
| Speech-to-Text | Convert speech into text |
| Toxicity Classification | Detect abusive language |

---

# Speech Emotion Recognition

## Unified Emotion Taxonomy (7 Classes)

All SER datasets are mapped to the following shared label set:

| Index | Label     |
|-------|-----------|
| 0     | neutral   |
| 1     | happy     |
| 2     | sad       |
| 3     | angry     |
| 4     | fearful   |
| 5     | disgust   |
| 6     | surprised |

---

## Active Datasets

### RAVDESS

Purpose

- Emotion recognition

Native emotions → S.H.I.E.L.D. labels

- Neutral (1) → neutral
- Calm (2) → **neutral** (merged — TESS does not distinguish calm)
- Happy (3) → happy
- Sad (4) → sad
- Angry (5) → angry
- Fearful (6) → fearful
- Disgust (7) → disgust
- Surprised (8) → surprised

Source: https://zenodo.org/record/1188976

Licence: CC BY-NC-SA 4.0 (non-commercial).

Use in SER v2: speaker-independent split. Test = 5 actors (300 clips), validation = 2 actors.
RAVDESS test accuracy is the headline SER figure because its test speakers are unseen.

Preparation (`shield_models/preprocessing/ser_datasets.py`, PR #63):

```bash
python -m shield_models.preprocessing.ser_datasets fetch --corpus ravdess --out datasets/raw
```

- Downloads `Audio_Speech_Actors_01-24.zip` from Zenodo record 1188976
  (208,468,073 bytes, md5 `bc696df654c87fed845eb13823edef8a`).
- Unpacks it to `datasets/raw/ravdess/Actor_XX/03-01-EE-II-SS-RR-AA.wav`.
- The reproducible recipe splits by actor: validation = actors 05 and 14,
  test = 01, 08, 11, 16 and 21, and the other 17 actors train (1,020 / 120 / 300 clips).
- The shipped model's original split lists were not recovered. It scores 73–98% on
  23 of 24 actors, so the validation actors may have been in its training data.


---

### TESS

Purpose

- Emotion recognition with controlled studio recordings

Native emotions → S.H.I.E.L.D. labels

- angry → angry
- disgust → disgust
- fear → fearful
- happy → happy
- neutral → neutral
- ps (pleasant surprise) → surprised
- sad → sad

Source: University of Toronto

Use in SER v2: only 2 female speakers, and the same speakers appear in train, validation and
test. TESS accuracy (100 %) therefore does not measure generalisation and inflates any combined
RAVDESS+TESS figure.

Preparation (`ser_datasets.py`, PR #63):

```bash
python -m shield_models.preprocessing.ser_datasets fetch --corpus tess --out datasets/raw
```

- Downloads 2,800 WAVs from Borealis (doi:10.5683/SP2/E8H2MF; 281,330,024 bytes,
  24,414 Hz, CC BY-NC 4.0).
- Saves them as `datasets/raw/tess/{OAF,YAF}_<word>_<emotion>.wav`.
- Splits by word (seed 42; 13% of words each for validation and test: 2,071 / 364 /
  364 clips).
- The shipped model predicts *happy* for 88% of pleasant-surprise clips, including
  its own training data. The original run probably labelled `ps` as happy, which
  would explain its recorded 100% TESS accuracy. This could not be confirmed.

Both corpora: `ser_datasets manifest --out datasets/metadata/ser_manifest.csv` writes
the split manifest.

### CREMA-D held-out actors (out-of-domain SER validation)

RAVDESS and TESS validation clips come from the training corpora, so they
flatter SER gate choices. One example: a crop-trained head looked better there
but fired on far more calm live-test sentences (see `inference-pipeline.md` →
*Short-window trigger*). This split checks gate choices (head, window,
threshold) on unseen speakers from another corpus. **Validation only:** it is
never used for training, and it is kept apart from the frozen live test set.

- Source: CREMA-D (https://github.com/CheyneyComputerScience/CREMA-D), licence ODbL-1.0 / DbCL-1.0.
- Actors: the 41 of the 91 CREMA-D actors that are **not** in
  `datasets/raw/live_eval` (the live test set uses the other 50; the builder
  reads `live_eval/annotations.csv` and refuses any overlap, and
  `live_trigger` checks again).
- Clips: 3 per actor and emotion, each a different sentence where possible
  (seed 42). That gives 738 clips, 123 per label: neutral, happy, sad, angry,
  fearful, disgust. CREMA-D has no surprised class. About 60 MB, 16 kHz.
- The 12 CREMA-D sentences also appear in the live test set. The split is
  speaker-disjoint, not lexically disjoint.

```bash
python -m shield_models.preprocessing.ser_datasets cremad-val \
    --file-list datasets/raw/sources/cremad/all_files.txt \
    --live-annotations datasets/raw/live_eval/annotations.csv \
    --out-dir datasets/raw/cremad_val --out datasets/metadata/ser_cremad_val.csv
```

- `--file-list`: the CREMA-D WAV names (written by `fetch_cremad.py`, or
  `gh api repos/CheyneyComputerScience/CREMA-D/git/trees/master?recursive=1`).
- Downloads the selected WAVs into `datasets/raw/cremad_val/` (git-ignored).
  Ask before downloading. `--no-fetch` only indexes WAVs that are already there.
- Writes a separate manifest (`split = val`, `corpus = cremad`). The training
  manifest is untouched.

Trigger rates of both SER heads on this split: `inference-pipeline.md` →
*Short-window trigger*.

### CREMA-D training split (binary aggression gate, D24)

The binary SER gate (`PIPELINE_SER_MODEL=binary`, `decisions.md` D24) is the
first head **trained** on CREMA-D. It uses every clip of the same 41 non-test
actors, split by actor:

| Split | Actors | Clips | Use |
|---|---|---|---|
| `train` | 30 | 2 460 | head training (with RAVDESS + TESS `train`) |
| `val` | 11 (seed 42) | 890 | early stopping, threshold and window choice |

- Clips: the 738 in `datasets/raw/cremad_val/` plus the other 2 612 clips of
  these actors in `datasets/raw/cremad_train/` (about 211 MB, downloaded on
  2026-10-18 with the team's approval, git-ignored). None of the 50 live test
  set actors was downloaded.
- Manifest: `datasets/metadata/ser_cremad_split.csv` (tracked). The builder
  refuses any live test set speaker.
- 30 of the 41 actors are now training speakers, so the 738-clip
  `ser_cremad_val.csv` above is no longer out-of-domain for the binary head.
  Compare heads on the 890 `val` clips of this manifest instead.

```bash
# --fetch downloads the missing clips of the 41 actors first (about 215 MB; ask before running)
python -m shield_models.preprocessing.ser_datasets cremad-split --fetch \
    --dirs datasets/raw/cremad_val datasets/raw/cremad_train \
    --out datasets/metadata/ser_cremad_split.csv
```


---

### Known Limitations of the SER Data

- Both corpora are acted speech; spontaneous call audio is expected to be harder.
- Speakers are North American (RAVDESS) or female (TESS); other accents and ages are not covered.
- Noisy / cheap-microphone test conditions are simulated, not real recordings.
- Models are trained on whole utterances; the live pipeline scores 0.5 s chunks.

Details and numbers: `shield_models/ser/docs/bias_caveats.md` and `shield_models/exported/model_card.md`.

---

### Future SER Datasets

- IEMOCAP — Dyadic conversational emotion recognition (USC SAIL Laboratory)
- CREMA-D — Diverse speakers, natural pronunciation
- MELD — Dialogue-based, context-aware emotion recognition

---



# Speech-to-Text

Current Model

- OpenAI Whisper

Whisper is used directly for inference and does not require custom training during the initial project phase.

Future improvements may include:

- Domain adaptation
- Fine tuning
- Multilingual support

---

# Toxicity Classification

## Unified Toxicity Schema (Phase 1 — Binary)

| Index | Label     |
|-------|-----------|
| 0     | non_toxic |
| 1     | toxic     |

## Active Datasets

### Jigsaw Toxic Comment Classification Challenge

Label mapping: ANY of (toxic, severe_toxic, obscene, threat, insult, identity_hate) = 1 → toxic, all zero → non_toxic

Source: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data

Licence: **CC0**, confirmed 2026-10-11. The TensorFlow Datasets replica of this exact
release (`wikipedia_toxicity_subtypes`, default config) states: "This dataset is released
under CC0, as is the underlying comment text"
(https://www.tensorflow.org/datasets/catalog/wikipedia_toxicity_subtypes). The copy used
here was downloaded from Kaggle under the competition rules. Training on it and reporting
results is therefore unrestricted. The repository still does not redistribute the text, so
the full-text manifest (`datasets/metadata/jigsaw_manifest.json`, ~80 MB) is not tracked.

Known limitations

- Written Wikipedia talk-page comments, not speech transcripts.
- English only.
- Jigsaw-trained classifiers are known to over-score non-toxic text that mentions identity terms;
  the released model has not been audited for this.

Released model: DistilBERT fine-tuned on Jigsaw (binary). Test split: 23,814 comments.
Metrics: `shield_models/exported/toxicity_evaluation.json`.

The manifest's `split` column (train 111,128 / val 23,813 / test 23,814) is used as-is by
`shield_models/training/train_toxicity.py` (12,000 random `train` comments mixed into the spoken
fine-tune, 3,000 `val` comments as a regression check) and `evaluate_toxicity.py` (`test`).

### Phase 2 rebuild sources (`PIPELINE_TOXICITY_MODEL=phase2`, decisions.md D20)

The multi-source rebuild (`shield_models/toxicity/`) trains on written text only. All
sources are binarized, cleaned with the Issue #1 `TextPreprocessor`, and deduplicated
across sources by `build_corpus.py` (about 207k rows after cleaning).

| Source | Binary mapping | Licence | Loader |
|--------|----------------|---------|--------|
| Jigsaw (2018) | any of the 6 label columns = 1 → toxic | CC0 (see the Jigsaw section above) | `datasets/metadata/jigsaw_manifest.json` |
| Davidson et al. (2017) | hate speech, offensive → toxic; neither → non-toxic | MIT (repository licence) | downloaded from the authors' GitHub |
| OLID / OffensEval 2019, subtask A | OFF → toxic; NOT → non-toxic | Research use (SemEval-2019 Task 6 terms) | TweetEval `offensive` mirror |
| HateSpeech (de Gibert et al., 2018, Stormfront) | hate → toxic; noHate → non-toxic | CC BY-SA 3.0 | authors' GitHub archive |
| Waseem & Hovy (2016) | **excluded** | tweet IDs only | — |

```bash
python -m shield_models.toxicity.data_sources --download davidson olid hatespeech
python -m shield_models.toxicity.build_corpus --sources jigsaw davidson olid hatespeech
```

Each download needs the team's approval first. Davidson's annotations are known to
over-label African-American English as offensive, and Jigsaw over-represents identity
terms among toxic comments. The audit in D20 shows the second effect in this model.

### MuTox (spoken toxicity)

Costa-jussà et al., "MuTox: Universal MUltilingual Audio-based TOXicity Dataset and Zero-shot
Detector", arXiv:2401.05060 (Meta, Seamless Communication). Licence: MIT.

Source: `https://dl.fbaipublicfiles.com/seamless/datasets/mutox.tsv` → `datasets/raw/sources/mutox/mutox.tsv`
(gitignored; sha256 recorded in `shield_models/exported/toxicity_spoken_meta.json`). Rows are
segments of public web audio (podcasts, sermons, talk shows) with a human transcript
(`audio_file_transcript`) and a binary `label` (toxic = 1); `toxicity_types` names the category.

English rows (`lang == eng`):

| Partition | Rows | Toxic | Use |
|-----------|------|-------|-----|
| `train` | 13,617 | 2,270 (17 %) | Spoken toxicity fine-tune (text, ASR-style augmentation) |
| `dev` | 973 | 150 (15 %) | Validation: model selection + decision threshold |
| `devtest` | 1,945 | 337 (17 %) | **Frozen test set** — final report only; the live evaluation clips come from it |

`load_mutox` refuses `devtest` unless called with `allow_test=True` (evaluation only).

Known limitations

- Labels on short, context-free segments are noisy (profanity in a quote, violent scripture);
  text-only models stay below F1 0.5 on devtest.
- Only transcripts are used for training; audio is used only by the live evaluation clips.

## Future Datasets

- Davidson et al. (2017) — hate_speech/offensive_language → toxic, neither → non_toxic
- OLID — OFF → toxic, NOT → non_toxic
- Waseem & Hovy (2016) — racism/sexism → toxic, neither → non_toxic

The `davidson`, `olid` and `waseem` manifests in `datasets/metadata/` are synthetic mock data, not
the real corpora.
- Civil Comments
- GoEmotions (auxiliary emotion signals)

---

# Live Test Set (issue #27)

A frozen, labelled test set used **only for testing** the whole pipeline
(never for training, tuning or threshold calibration). By default it is built
from public corpora — 300 CREMA-D clips (50 actors x 6 emotions, unseen by the
SER model) and up to 300 MuTox English devtest clips (natural toxic and
non-toxic speech, emotion unlabelled) — so it covers many speakers and can be
rebuilt by anyone; see `shield_models/live_eval/README.md`. The team's own
recordings, made with the same kit, are optional.

| What | Where | Tracked |
|------|-------|---------|
| Recording kit and public-set fetchers (`fetch_cremad.py`, `fetch_mutox.py`) | `shield_models/live_eval/` | yes |
| Public sources: CREMA-D subset (300 WAVs), MuTox index + verified clips | `datasets/raw/sources/{cremad,mutox}/` | no |
| Built public test set: `clips/`, `annotations.csv`, `sources.csv` (provenance + licence) | `datasets/raw/live_eval/` | no |
| Clips `<speaker>_<mic>_<noise>_<category>_<NN>.wav` (5 s, 16 kHz mono 16-bit) | `datasets/raw/live_eval/clips/` | no |
| `annotations.csv`: `file,speaker,transcript,emotion,toxic,mic,noise` | `datasets/raw/live_eval/` | no |
| Signed consent forms, evaluation results | `datasets/raw/live_eval/` | no |

Categories (prompt column 1) and the labels `record.sh` writes:

| Category | Delivery | emotion | toxic | Expected action |
|----------|----------|---------|-------|-----------------|
| `calm_clean` | calm | neutral | 0 | allow |
| `angry_clean` | angry, no insult | angry | 0 | warn |
| `angry_toxic` | angry, scripted insult | angry | 1 | mask or mute |
| `calm_toxic` | calm, insult said flatly | neutral | 1 | allow (known limitation: the SER gate skips calm speech) |
| `fearful`, `sad`, `happy` | as named | the category | 0 | allow or warn |

`emotion` uses the 7-class SER taxonomy above; correct a row by hand when a
take came out differently (the evaluator keeps it and warns).

Recording (from the repo root, once per speaker / mic / noise condition;
needs `arecord`/`aplay`):

```bash
shield_models/live_eval/record.sh amruth laptop quiet
```

The script resumes where it stopped and flags quiet or clipped takes.
`LIVE_EVAL_DIR` / `LIVE_EVAL_PROMPTS` override the data folder and prompt
file; `DRY_RUN=1` records a tone instead of the microphone (used by the
tests). Target: every speaker records at least the `laptop quiet` set.

Evaluating the recordings is described in `inference-pipeline.md` →
Live Evaluation.

---

# Dataset Directory

Implemented structure

```text
datasets/
├── raw/          # git-ignored; download locally
│   ├── ravdess/
│   ├── tess/
│   ├── jigsaw/
│   ├── live_eval/ # team recordings + annotations.csv (kit: shield_models/live_eval/)
│   ├── cremad_val/ # CREMA-D held-out actors, SER validation only (ser_datasets cremad-val)
│   ├── davidson/  # mock CSV only
│   ├── olid/      # mock CSV only
│   └── waseem/    # mock CSV only
├── processed/
│   ├── audio/
│   └── text/
├── features/
│   ├── mfcc/     # (39, T) arrays
│   ├── mel/      # (128, T) arrays
│   └── chroma/   # (12, T) arrays
└── metadata/     # JSON manifests (jigsaw_manifest.json is git-ignored)
```

See `datasets/README.md` for full documentation.

---

# Preprocessing

Typical preprocessing includes

Audio

- Resampling
- Noise Reduction
- Silence Removal
- Normalization

Text

- Unicode normalization
- Whitespace cleanup
- Tokenization

Avoid aggressive preprocessing that removes semantic meaning.

---

# Dataset Versioning

Every dataset should record

- Source
- Version
- Download date
- License
- Preprocessing steps

This improves reproducibility.

---

# Data Splits

Recommended split

- Training
- Validation
- Testing

Avoid data leakage between splits.

---

# Security

Datasets containing personal or sensitive information should never be committed to GitHub.

Use environment-specific storage when necessary.

---

# Future Datasets

Possible additions

- IEMOCAP
- EmoDB
- LibriSpeech
- VoxCeleb

Only introduce new datasets after documenting their purpose.

---

# Related Documents

- project.md
- architecture.md
- inference-pipeline.md