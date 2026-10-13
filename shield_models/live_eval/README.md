# Live test set (issue #27)

The default test set is built from **public corpora**, so it has many speakers
and anyone can rebuild it. Team recordings (below) are an optional extra.

## Public test set (default)

| Corpus | What it gives | Categories | Licence |
|--------|---------------|------------|---------|
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) — 50 of 91 actors x 6 emotions (300 clips) | acted emotional speech, clean sentences, unseen by the SER model (trained on RAVDESS/TESS) | `calm_clean` `angry_clean` `fearful` `sad` `happy` `disgust` | ODbL 1.0 / DbCL 1.0 |
| [MuTox](https://arxiv.org/abs/2401.05060) English devtest — 150 toxic + 150 non-toxic | natural speech from web audio with transcripts and toxicity labels; emotion unlabelled | `natural_toxic` `natural_clean` | MIT |

From the repo root (downloads ~25 MB + ~80 MB, all into gitignored `datasets/raw/`):

```bash
backend/venv/bin/python shield_models/live_eval/fetch_cremad.py
curl -o datasets/raw/sources/mutox/mutox.tsv --create-dirs https://dl.fbaipublicfiles.com/seamless/datasets/mutox.tsv
backend/venv/bin/python shield_models/live_eval/fetch_mutox.py --per-class 150
cd backend && PYTHONPATH=..:. venv/bin/python -m evaluation.public_test_set \
    --cremad ../datasets/raw/sources/cremad --mutox ../datasets/raw/sources/mutox
PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval
```

- `fetch_cremad.py` picks the same 300 clips every time (fixed seed).
- `fetch_mutox.py` downloads only the needed seconds of each source MP3
  (HTTP range requests). Whisper word timings then locate MuTox's transcript in
  the window and the clip is cut to it; clips whose words do not match
  (similarity < 0.75) are dropped. Some source links are dead or refuse range
  requests, so the exact clip set can drift over time — keep `selected.csv`
  and `sources.csv` with any results you report.
- `public_test_set.py` writes `datasets/raw/live_eval/clips/`,
  `annotations.csv` and `sources.csv` (every clip -> corpus, original file or
  URL + time, licence).
- Natural clips have emotion `unknown`: they count for toxicity, WER and
  actions (a real insult should be masked or muted) but not for SER accuracy.

## Team recordings (optional)

The team's frozen, labelled test set of real voices. This folder holds the
**kit** and is tracked in git; the **recordings are not**: they go to
`datasets/raw/live_eval/` (gitignored) on each recorder's machine.

| File | What it is |
|------|------------|
| `CONSENT.md` | Consent form: copy it to `datasets/raw/live_eval/` and have each speaker fill a row there before recording (the signed copy stays local) |
| `prompts.tsv` | 52 sentences: category <TAB> sentence |
| `record.sh` | Guided recorder: shows each sentence, records 5 s, writes labels |

What `record.sh` writes to `datasets/raw/live_eval/`:

| Path | What it is |
|------|------------|
| `clips/<speaker>_<mic>_<noise>_<category>_<NN>.wav` | 16 kHz mono 16-bit WAV, 5 s |
| `annotations.csv` | `file,speaker,transcript,emotion,toxic,mic,noise`, one row per kept clip |

Categories and the labels `record.sh` writes for them:

| Category | How to say it | emotion | toxic |
|----------|---------------|---------|-------|
| `calm_clean` | calm, normal voice | neutral | 0 |
| `angry_clean` | angry, raised voice, no insults | angry | 0 |
| `angry_toxic` | angry, raised voice, scripted insult | angry | 1 |
| `calm_toxic` | calm, flat voice, insult said calmly | neutral | 1 |
| `fearful` / `sad` / `happy` | as named | the category | 0 |

`emotion` must be one of `neutral happy sad angry fearful disgust surprised`
(the SER label set) and `toxic` is `0` or `1`. Correct a row by hand if a
take came out differently from the script (e.g. a "calm" take that sounds
angry).

## Record

From the repository root, once per speaker and condition (lowercase ids):

    shield_models/live_eval/record.sh amruth laptop quiet
    shield_models/live_eval/record.sh amruth headset quiet
    shield_models/live_eval/record.sh amruth laptop noisy      # fan or background music on

Before each sentence the screen says how to say it (calm, angry, flat...).
Press Enter, speak within 5 s, then Enter to keep, p to play back, r to redo.
s skips a sentence, q quits; running the same command again resumes.
Quiet or clipped clips are flagged: redo them. Needs `arecord`/`aplay`
(alsa-utils) and `backend/venv` for the level check.

Target: every speaker records at least the `laptop quiet` set (52 clips).

## Evaluate

From `backend/` (models fetched with `git lfs pull`):

    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --validate-only
    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval

Results land in `datasets/raw/live_eval/results/`. For the delay-buffer
latency run on real speech:

    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --concat-for-latency ../datasets/raw/live_eval
    PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --wav ../datasets/raw/live_eval/concat_angry_clean+angry_toxic.wav --output ../datasets/raw/live_eval/latency_speech.json

See `.superpowers/context/datasets.md` (Live test set) and
`.superpowers/context/inference-pipeline.md` (Live evaluation) for the metrics.

## Phase 2 toxicity tools (`phase2` model, decisions.md D20)

These come from the multi-source toxicity rebuild and use its runtime (`shield_models/toxicity/phase2_inference.py`):

| Script | What it does |
|---|---|
| `compare_on_team_set.py` | Scores `rebuilt` (phase2) and `phase1` on both transcripts of every clip in a `live_eval` `per_clip.csv`. Writes F1, precision, recall and FPR per system and source, a paired bootstrap CI and an exact McNemar test to `results/team_set/` |
| `freeze_live_set.py`, `transcribe_live_set.py`, `run_live_eval.py`, `failure_analysis.py` | Recording-kit pipeline for a team-recorded set (superseded by the public test set above; kept for reproducibility) |
| `phase1_baseline/` | The Phase 1 toxicity runtime as of PR #37; its model is `exported/toxicity_model_int8.onnx` (the `jigsaw` option) |

```bash
python -m shield_models.live_eval.compare_on_team_set \
    --per-clip datasets/raw/live_eval/grid/ser0.50_tox0.50/per_clip.csv
```

The spoken model was fine-tuned on MuTox `train`, so it has an in-domain advantage on the MuTox clips; `phase2` never saw MuTox.

## Rules

- Consent first (`CONSENT.md`).
- These clips are the frozen TEST set: never train or tune models on them.
- Do not share, upload or commit them.
