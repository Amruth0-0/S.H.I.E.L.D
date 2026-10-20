#!/usr/bin/env bash
# spoken_v2 (D18): the two recall-lever runs, then the bias audit of each export (results: model_card.md Model 5).
# Selection uses MuTox dev only; MuTox devtest is never read here. Run from the repository root:
#   bash shield_models/training/toxicity_recall_v2_runs.sh
# Override paths with env vars (PY, MUTOX, JIGSAW, OUT). An interrupted run resumes from
# $OUT/<run>/work/checkpoint.pt when started again; the checkpoint is deleted after a successful export.
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-backend/venv/bin/python}"
MUTOX="${MUTOX:-datasets/raw/sources/mutox/mutox.tsv}"
JIGSAW="${JIGSAW:-datasets/metadata/jigsaw_manifest.json}"
OUT="${OUT:-datasets/raw/toxicity_recall_v2}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" SHIELD_MODELS_CACHE_DIR="${SHIELD_MODELS_CACHE_DIR:-$PWD/models_cache}" PYTHONPATH=.

run() {  # name, extra trainer args
  name=$1; shift
  d="$OUT/$name"; mkdir -p "$d"
  echo "== $name start $(date)"
  nice -n 10 "$PY" -m shield_models.training.train_toxicity \
    --mutox "$MUTOX" --jigsaw-manifest "$JIGSAW" \
    --init-onnx shield_models/exported/toxicity_model.onnx --out-dir "$d" --work-dir "$d/work" \
    --threshold-rule recall_at_precision --min-precision 0.5 --counterfactual-copies 2 \
    --output-stem toxicity_spoken_v2 --dynamic-export "$@" >> "$d/train.log" 2>&1
  rc=$?
  echo "== $name exit $rc $(date)"
  [ $rc -eq 0 ] && rm -f "$d/work/checkpoint.pt" "$d/toxicity_spoken_v2.onnx"  # keep int8 + meta only
  df -h . | tail -1
}

run A_weighted --toxic-class-weight 2.0
run B_focal_oversample --focal-gamma 2.0 --mutox-toxic-oversample 2

base="spoken"  # audit the current default once, next to the first candidate
for r in A_weighted B_focal_oversample; do
  f="$OUT/$r/toxicity_spoken_v2_int8.onnx"; [ -f "$f" ] || continue
  echo "== bias $r $(date)"
  nice -n 10 "$PY" -m shield_models.benchmarks.identity_bias --variant $base --model "$f" \
    --mutox "$MUTOX" --out "$OUT/$r/bias.json" --markdown "$OUT/$r/bias.md" > "$OUT/$r/bias.log" 2>&1
  echo "== bias $r exit $? $(date)"; base=""
done
echo ALLDONE
