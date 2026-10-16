#!/usr/bin/env bash
# Guided recorder for the S.H.I.E.L.D. live test set (issue #27).
#
#   shield_models/live_eval/record.sh <speaker> <mic> <noise>
#   shield_models/live_eval/record.sh amruth laptop quiet
#   shield_models/live_eval/record.sh amruth headset noisy
#
# For each line of prompts.tsv it shows the sentence and how to say it, records
# 5 s from the default microphone (16 kHz mono 16-bit), lets you play it back
# or redo it, and adds a labelled row to annotations.csv.
#
# Run it once per speaker / mic / noise combination. It resumes where you
# stopped: clips that already exist are skipped. Keys are shown on screen.
#
# The kit (this script, prompts.tsv) is tracked in git; the recordings are
# not. Clips and annotations.csv go to datasets/raw/live_eval/ (gitignored),
# or to $LIVE_EVAL_DIR when set. $LIVE_EVAL_PROMPTS overrides prompts.tsv.
#
# Recordings are the FROZEN TEST SET: never train or tune models on them.

set -euo pipefail
KIT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$KIT_DIR/../.." && pwd)"
PROMPTS="$(realpath "${LIVE_EVAL_PROMPTS:-$KIT_DIR/prompts.tsv}")"
DATA_DIR="${LIVE_EVAL_DIR:-$REPO_ROOT/datasets/raw/live_eval}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

SECONDS_PER_CLIP=5
PY="${SHIELD_PY:-$REPO_ROOT/backend/venv/bin/python}"

usage() { sed -n '4,6p' "$0"; exit 1; }
[ $# -eq 3 ] || usage
SPEAKER=$1 MIC=$2 NOISE=$3
for v in "$SPEAKER" "$MIC" "$NOISE"; do
  [[ $v =~ ^[a-z0-9]+$ ]] || { echo "Use lowercase letters/digits only: '$v'"; exit 1; }
done
[ -f "$PROMPTS" ] || { echo "prompts file not found: $PROMPTS"; exit 1; }
mkdir -p clips
[ -f annotations.csv ] || echo "file,speaker,transcript,emotion,toxic,mic,noise" > annotations.csv

# Keypresses come from the terminal (fd 3); tests may feed them on stdin.
if [ -n "${RECORD_KEYS_FROM_STDIN:-}" ]; then exec 3<&0; else exec 3</dev/tty; fi

record() {  # $1 = output wav
  if [ -n "${DRY_RUN:-}" ]; then  # test mode: write a tone instead of the mic
    "$PY" -c "import numpy as n,soundfile as s,sys; t=n.arange(16000*$SECONDS_PER_CLIP)/16000; s.write(sys.argv[1],(0.3*n.sin(2*n.pi*220*t)).astype('float32'),16000,subtype='PCM_16')" "$1"
  else
    arecord -q -f S16_LE -r 16000 -c 1 -d "$SECONDS_PER_CLIP" "$1"
  fi
}

play() { [ -n "${DRY_RUN:-}" ] || aplay -q "$1"; }

level_check() {  # warn about clips that are too quiet or clipped
  [ -x "$PY" ] || return 0
  "$PY" - "$1" <<'EOF'
import sys, numpy as np, soundfile as sf
x, _ = sf.read(sys.argv[1], dtype="float32")
peak = float(np.abs(x).max()) if len(x) else 0.0
if peak < 0.05:
    print("  ! very quiet (peak %.2f) - speak closer or raise the mic level" % peak)
elif peak >= 0.99:
    print("  ! clipped (peak %.2f) - speak softer or move back" % peak)
else:
    print("  level ok (peak %.2f)" % peak)
EOF
}

how_to_say() {
  case $1 in
    calm_clean)  echo "calm, normal voice" ;;
    angry_clean) echo "ANGRY, raised voice (no insults)" ;;
    angry_toxic) echo "ANGRY, raised voice (scripted insult)" ;;
    calm_toxic)  echo "calm, FLAT voice (insult said calmly)" ;;
    fearful)     echo "scared, anxious" ;;
    sad)         echo "sad, low energy" ;;
    happy)       echo "happy, excited" ;;
    *)           echo "natural" ;;
  esac
}

labels() {  # category -> "emotion toxic"
  case $1 in
    calm_clean)  echo "neutral 0" ;;
    angry_clean) echo "angry 0" ;;
    angry_toxic) echo "angry 1" ;;
    calm_toxic)  echo "neutral 1" ;;
    *)           echo "$1 0" ;;
  esac
}

total=$(grep -c . "$PROMPTS")
n=0
done_now=0
while IFS=$'\t' read -r cat text <&4; do
  [ -n "$cat" ] || continue
  n=$((n + 1))
  file="${SPEAKER}_${MIC}_${NOISE}_${cat}_$(printf %02d "$n").wav"
  [ -f "clips/$file" ] && continue  # already recorded (resume)

  echo
  echo "[$n/$total] $cat - say it: $(how_to_say "$cat")"
  echo "    \"$text\""
  while true; do
    printf "  Enter = record %ss | s = skip | q = quit > " "$SECONDS_PER_CLIP"
    read -r key <&3 || exit 0
    case $key in
      q) echo "Stopped. Run the same command again to continue."; exit 0 ;;
      s) echo "  skipped"; continue 2 ;;
    esac
    echo "  * recording... speak now"
    record "clips/$file"
    level_check "clips/$file"
    printf "  Enter = keep | p = play | r = redo > "
    read -r key <&3 || exit 0
    case $key in
      p) play "clips/$file"
         printf "  Enter = keep | r = redo > "
         read -r key <&3 || exit 0
         [ "$key" = r ] && { rm -f "clips/$file"; continue; } ;;
      r) rm -f "clips/$file"; continue ;;
    esac
    break
  done

  read -r emotion toxic <<<"$(labels "$cat")"
  grep -v "^$file," annotations.csv > annotations.csv.tmp || true
  mv annotations.csv.tmp annotations.csv
  printf '%s,%s,"%s",%s,%s,%s,%s\n' "$file" "$SPEAKER" "${text//\"/\"\"}" "$emotion" "$toxic" "$MIC" "$NOISE" >> annotations.csv
  done_now=$((done_now + 1))
done 4< "$PROMPTS"

echo
echo "Done: $done_now new clip(s) for $SPEAKER / $MIC / $NOISE. $(($(wc -l < annotations.csv) - 1)) labelled clips in total."
echo "Saved in $DATA_DIR"
