# S.H.I.E.L.D. hand-over (written 2026-10-11, updated ~22:30)

## 0. Before Amruth hands over (do these on Amruth's laptop first)

Anything not pushed to GitHub is lost to the new laptop.

1. Push `chore/batch-4` (D19 defaults + this file) and open its PR: see section 3.
2. Toxicity recall retrain (`feat/toxicity-recall-v2`): either wait for the run to finish and let its
   session commit and hand over the push commands, or tell the session to commit the code as it is
   (no new model) so the teammate can re-run training (~2–3 h CPU) on their own machine. Push it either way.
3. Share the three claude.ai pages with the teammate from each page's **Share** menu (section 9).
4. Zip `datasets/raw/live_eval/` (~190 MB: frozen test set + results) and `datasets/raw/cremad_val/`
   (~60 MB) and send them privately, so numbers stay comparable (MuTox source links drift).
5. Optionally copy Claude's memory folder (section 8).

From Amruth to his teammate. Read this, then `AGENTS.md`, then `.superpowers/context/decisions.md`
(D1–D19 explain why every default is what it is) and `.superpowers/context/results-and-limitations.md`.

First prompt for Claude on the new laptop:

> Read AGENTS.md and handover/HANDOVER.md, then continue from "What to do next".

---

## 1. Working rules (the team's, not optional)

- **Claude never runs `git push` or `gh pr create`.** The human pushes and opens PRs. Claude stops at local commits and lists the push/PR commands.
- Nothing goes to `main` directly. Everything lands through a PR into `main`. No `dev` branch.
- **At most 2 commits per branch** (e.g. code+tests, then docs). More: squash with `git fetch origin && git reset --soft origin/main`, then recommit.
- Major work (feature, model change, subsystem) = its own branch and PR. Minor fixes = batched 4–5 per PR (`fix:` + `docs:` commits; PR body lists every item).
- Never resolve conflicts in the GitHub web editor. Rebase locally, run tests, push.
- Merge with merge commit or rebase-and-merge, never squash.
- **Ask before any download** (dataset, model, file): say filename, source and size, wait for a clear yes. Scripts that fetch data count.
- The live test set (CREMA-D 300 clips + MuTox 284 clips) is frozen: **never train or tune on it.** Pick settings from validation data, and fix any selection rule before looking at results.
- Keep CPU light when other jobs run; latency numbers measured under load are inflated, so don't quote them.

## 2. Where the project stands

Merged on `main` (head `d72ec33`): PRs #41–#72. Recent ones:

| PR | What |
|----|------|
| #63 | SER reproducible training recipe |
| #64 / #65 | faster-whisper `tiny.en` and spoken-style DistilBERT toxicity as defaults |
| #67 | SER scored on the last 1.5 s window |
| #68 | identity-term bias audit of both toxicity models |
| #69 | SER operating point 0.50 (D15), Jigsaw licence note |
| #70 | crop-trained SER head, selectable via `PIPELINE_SER_MODEL`; not the default (D17) |
| #71 | opt-in calm-speech ASR fallback and toxicity-first mask (D16) |
| #72 | CREMA-D out-of-domain validation split for SER gate choices |

**The main problem:** the pre-registered rule (set 2026-10-11 14:56, before any result) asks for a setting that masks/mutes
≥ 60 % of MuTox toxic clips and ≤ 15 % of MuTox clean clips. **No tested setting meets it.** Best measured: 29.1 % toxic
caught with 0 false positives (D16, D19). The ceiling is the toxicity model: recall 38.8 % on ground-truth text.
Lowering the offensive threshold to 0.2 was rejected because of bias: it flags 44–69 % of neutral sentences that
mention "homosexual", "mentally ill" or "Black" (12 % at 0.5).

Other measured facts (single-corpus, preliminary): SER does not generalise beyond RAVDESS/TESS (CREMA-D clip accuracy
21 %, chance 17 %); Whisper WER ~9–12 %; decision latency p50 ~0.8–1.0 s, p95 ~1.0–1.4 s, so 99 %+ of decisions arrive in time.

### Current defaults (see `backend/app/config.py` for the truth)
`PIPELINE_MODE=real`, `ASR_ENGINE=faster` (`tiny.en`, int8), `PIPELINE_TOXICITY_MODEL=spoken`, SER window 1.5 s,
SER threshold 0.50, offensive threshold 0.50, toxicity 0.70, fusion mute 0.70 / mask 0.55.
**D19 (decided by Amruth on 2026-10-11, branch `chore/batch-4`, merge it):** `PIPELINE_ASR_FALLBACK=idle`
(calm utterances are transcribed when the CPU is free: insults caught 25.4% → 29.1%, 0 new false positives,
compute savings 90.6% → 86.5%) and a **3.0 s** delay buffer (share of a flagged phrase still muteable 46% → 73%).

## 3. Work that exists only on Amruth's laptop (NOT on GitHub). Get it pushed first.

| Where | What | State |
|-------|------|-------|
| branch `chore/batch-4`, worktree `.claude/worktrees/nervous-kilby-5da47a` | D19: fallback `idle` default, 3 s buffer default, tests/docs. 2 commits (`1d32256`, `c7796ea`) | committed, **not pushed** |
| worktree `.claude/worktrees/hopeful-carson-e14d76`, branch `feat/toxicity-recall-v2` | D18 in progress: recall-oriented toxicity retrain (`spoken_v2` model option, counterfactual identity-term augmentation, class weight / focal loss, `recall_at_precision` threshold rule). Changes in `backend/app/config.py`, `train_toxicity.py`, `identity_bias.py`, `toxicity_inference.py` and tests | **uncommitted**; a training run (`datasets/raw/toxicity_recall_v2/train_runs.sh`, cell `A_weighted`) was running at 21:30 |
| `datasets/metadata/ser_cremad_val.csv` in the main checkout | untracked file that goes with PR #72 | check `git status` |
| `datasets/raw/`, `models_cache/`, `backend/.env` | git-ignored data | see section 5 |

Also in the main checkout: `frontend/package-lock.json` has an uncommitted change (not mine to judge; review it before committing). There are two old stashes in the repo; ignore them.

## 4. What to do next (in order)

1. Get the `feat/toxicity-recall-v2` branch from GitHub (Amruth pushes it, section 0). If it has no trained
   `spoken_v2` model yet, re-run training with `datasets/raw/toxicity_recall_v2/train_runs.sh` (needs the MuTox
   TSV and Jigsaw data on your machine; ask before downloading), keep at most 2 commits, and write D18.
2. Evaluate the new model through the frozen 584-clip live set and the identity-bias benchmark. It must improve recall **without** raising the identity-term false-positive rates. Report honestly if the rule still isn't met.
3. Push `chore/batch-4` (D19), open the PR. Add more minor items before opening if you can (batch 4–5).
4. Already decided, do not reopen: the selection rule (D15, fixed before results), the 3 s buffer and
   `idle` fallback (D19), offensive threshold stays 0.50 for bias reasons (D15). Still open: whether to
   switch the default to `spoken_v2` (only if it passes the bias gate and improves the D15 rule numbers),
   and SER retraining on natural speech (future work).
5. **Manual testing** with the Manual Test Checklist (section 9): sections 1, 3, 4 and 6 first; collect every
   failure, fix minor ones in a batch PR (4–5 items), major ones in their own PR.
6. Demo rehearsal and a backup video (`docs/demo-script.md`).
7. Final docs: README status, release notes, update `results-and-limitations.md` with any new run; then tag `v1.0`.

Target: done by **Wednesday 2026-10-14**. Rough state on 2026-10-11: ~82% (code ~95%, models ~88%,
evaluation ~92%, demo readiness ~40%, docs ~85%). Demo readiness (manual testing, a real call through the
virtual audio routing, the backup video) is what's left.

## 5. Setting up on the new laptop

Run the commands in the repo's command reference (README "Getting Started"). In short, from the repo root:

```bash
git lfs install && git clone https://github.com/Amruth0-0/S.H.I.E.L.D.git && cd S.H.I.E.L.D
git lfs pull
python3.12 -m venv backend/venv
backend/venv/bin/pip install -r backend/requirements.txt -r backend/requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
scripts/fetch_models.sh
cp backend/.env.example backend/.env      # then fill JWT_SECRET_KEY and AUTH_SECRET_TOKEN (python3 -c "import secrets; print(secrets.token_urlsafe(48))")
cp frontend/.env.example frontend/.env && (cd frontend && npm ci)
```

Run it: `cd backend && HF_HUB_OFFLINE=1 venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`, then `cd frontend && npm run tauri:dev`.
Tests: `cd backend && PYTHONPATH=..:. venv/bin/python -m pytest -q` and `PYTHONPATH=. backend/venv/bin/python -m pytest shield_models/tests -q`.

Data (git-ignored; re-fetchable, and each fetch needs approval from whoever is paying for bandwidth):
- Live test set: `fetch_cremad.py`, `fetch_mutox.py`, `evaluation.public_test_set` (see `shield_models/live_eval/README.md`). It's built from public corpora and is deterministic enough to rebuild, but MuTox links drift over time, so ask Amruth for a copy of `datasets/raw/live_eval/` (clips, `annotations.csv`, `sources.csv`) if you want identical numbers. The team's own voice recordings were discarded.
- SER training data: RAVDESS and TESS via `ser_datasets fetch` (~490 MB); the CREMA-D validation clips are in `datasets/raw/cremad_val/` (738 WAVs, ~60 MB; 41 actors disjoint from the live set's 50).
- Results of earlier runs are in `datasets/raw/live_eval/results*/`, `grid/`, `recall_d16/`, `latency_*`. Ask Amruth to zip these if you need the raw numbers; the conclusions are already in `decisions.md` D13–D19.

## 6. Things Claude memory holds that you should know

- The audit of 2026-10-08 found the live path was all mocks, index bugs, IDOR and fake training metrics. All fixed and merged (PRs #41–#45) except that the **older training scripts wrote placeholder metrics**; trust only evaluation done through `shield_models/benchmarks/` and `backend/evaluation/`.
- `SHIELD_Codebase_Reference.md` (if you have it) lists files that never existed; verify against git.
- `pgrep -f evaluation.decision_latency` also matches shell wait-loops; use `pgrep -f "python -m evaluation.decision_latency"`.
- Decision numbering: D15 is the operating point on `main`; the crop-head branch also used "D15" internally and was renumbered D17.

## 7. Open sessions on Amruth's side (for context only)

These are idle or finished, and their work is in the PRs above: evaluate-ser-crop-augmen (PR #70), crema-d-held-out-validat (PR #72),
recall-fixes (PR #71), error-triage (idle), toxicity-recall (the D18 work in section 3).

## 9. Shared pages on claude.ai (private until Amruth shares them)

| Page | What it is |
|------|-----------|
| S.H.I.E.L.D. Completion Plan | Phase plan, status, "Decisions for the team" |
| S.H.I.E.L.D. Manual Test Checklist | ~90 tick-boxes for testing the app by hand, with an issues table |
| SHIELD Test Clips | Playable CREMA-D and MuTox clips with expected results, for testing through the mic from a phone |

Amruth shares each from its Share menu (the Test Clips page contains offensive language from real web
audio: share with the teammate only). Public CREMA-D clips can also be played directly, for example
https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioMP3/1001_DFA_ANG_XX.mp3
(file names: `actor_sentence_EMOTION_level.mp3`, emotions ANG/NEU/HAP/SAD/FEA/DIS).

## 8. Optional: carry Claude's memory over

Amruth can copy `~/.claude/projects/-home-amruth-b-DevSpace-Major-proj-S-H-I-E-L-D/memory/*.md` to you. On your laptop the folder is
`~/.claude/projects/<your-repo-path-with-dashes>/memory/`. Without it, this file plus `AGENTS.md` and `decisions.md` carry the same rules and results.
