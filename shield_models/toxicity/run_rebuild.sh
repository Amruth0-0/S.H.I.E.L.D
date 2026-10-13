#!/usr/bin/env bash
# Run the toxicity classifier rebuild end to end, from the repository root.
#
#   bash shield_models/toxicity/run_rebuild.sh            # every stage
#   STAGES="train_distilbert export" bash shield_models/toxicity/run_rebuild.sh
#
# Knobs (environment variables):
#   PYTHON        interpreter (default: backend/.venv/bin/python if present, else python3)
#   THREADS       torch / ONNX Runtime threads (default: all cores)
#   TRAIN_LIMIT   training rows per model for the comparison runs (default 40000)
#   VAL_LIMIT     validation rows per comparison run (default: all); the final run always uses
#                 the full validation split because calibration is fitted on it
#   FINAL_LIMIT   training rows for the final DistilBERT run (default: all)
#   EPOCHS        epochs per comparison run (default 2); FINAL_EPOCHS for the final run (default 3)
#   HPO_TRIALS    Optuna trials (default 8)
#
# Stages that need the recorded live-style set (live_*, e2e, profile) skip themselves until
# shield_models/live_eval/FROZEN_MANIFEST.json exists.
set -euo pipefail

PYTHON="${PYTHON:-$( [ -x backend/.venv/bin/python ] && echo backend/.venv/bin/python || echo python3 )}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
TRAIN_LIMIT="${TRAIN_LIMIT:-40000}"
VAL_LIMIT="${VAL_LIMIT:-}"
FINAL_LIMIT="${FINAL_LIMIT:-}"
EPOCHS="${EPOCHS:-2}"
FINAL_EPOCHS="${FINAL_EPOCHS:-3}"
HPO_TRIALS="${HPO_TRIALS:-8}"
RUNS=shield_models/runs
STAGES="${STAGES:-data hpo compare final export calibrate evaluate benchmark mismatch bias live e2e profile report}"
LIVE_FROZEN=shield_models/live_eval/FROZEN_MANIFEST.json

run() { echo -e "\n=== $* ===" >&2; "$PYTHON" -m "$@"; }
train() { run shield_models.toxicity.train_toxicity_v2 --threads "$THREADS" "$@"; }
has_live() { [ -f "$LIVE_FROZEN" ] || { echo "skip: live-style set not frozen yet" >&2; return 1; }; }

for stage in $STAGES; do
  case "$stage" in
    data)
      run shield_models.toxicity.data_sources --download davidson olid hatespeech
      run shield_models.toxicity.build_corpus --sources jigsaw davidson olid hatespeech ;;
    hpo)
      run shield_models.training.hyperparameter_search --model distilbert --trials "$HPO_TRIALS" --threads "$THREADS" ;;
    compare)
      for model in distilbert hatebert roberta; do
        train --model "$model" --epochs "$EPOCHS" --train-limit "$TRAIN_LIMIT" \
          ${VAL_LIMIT:+--val-limit "$VAL_LIMIT"} --output-dir "$RUNS/compare_$model"
      done
      run shield_models.toxicity.compare_models --threads 4 \
        --runs "$RUNS/compare_distilbert" "$RUNS/compare_hatebert" "$RUNS/compare_roberta" ;;
    final)
      # train_toxicity.py applies best_hparams_toxicity.json; flags below override it.
      run shield_models.training.train_toxicity --model distilbert --epochs "$FINAL_EPOCHS" --threads "$THREADS" \
        ${FINAL_LIMIT:+--train-limit "$FINAL_LIMIT"} --output-dir "$RUNS/final" ;;
    export)    run shield_models.toxicity.export_onnx --run-dir "$RUNS/final" ;;
    calibrate) run shield_models.pipeline.calibrate_thresholds --run-dir "$RUNS/final" ;;
    evaluate)  run shield_models.toxicity.evaluate_toxicity --run-dir "$RUNS/final" ;;
    benchmark) run shield_models.toxicity.phase2_benchmark --runs 500 --threads 4 ;;
    mismatch)  run shield_models.toxicity.eval_domain_mismatch --systems phase1 rebuilt --max-rows 3000 ;;
    bias)      run shield_models.toxicity.bias_probe --systems phase1 rebuilt ;;
    live)
      if has_live; then
        run shield_models.live_eval.transcribe_live_set --model tiny
        run shield_models.live_eval.run_live_eval --system phase1 --asr tiny
        run shield_models.live_eval.run_live_eval --system rebuilt --asr tiny
        run shield_models.live_eval.failure_analysis --systems phase1 rebuilt --asr tiny
        run shield_models.toxicity.eval_domain_mismatch --systems phase1 rebuilt --max-rows 3000
      fi ;;
    e2e)     if has_live; then run shield_models.pipeline.benchmark_e2e --concurrency 1 2 4; fi ;;
    profile) if has_live; then run shield_models.pipeline.profile_pipeline; else run shield_models.pipeline.profile_pipeline --no-asr; fi ;;
    report)  run shield_models.reports.build_report ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
