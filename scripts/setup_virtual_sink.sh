#!/usr/bin/env bash
# S.H.I.E.L.D. live-demo audio routing for Linux (PipeWire / PulseAudio).
#
# The native shell holds audio in its delay buffer and plays a censored copy.
# For that copy to be what someone hears, the original must not reach them
# directly. This script creates three virtual devices and moves S.H.I.E.L.D.'s
# own streams onto them. It never changes your default speakers or microphone.
#
#   shield_in   null sink    apps play into it; S.H.I.E.L.D. captures its monitor
#   shield_out  null sink    S.H.I.E.L.D. plays the censored audio into it
#   shield_mic  virtual mic  = shield_out's monitor; pick it as the call app's mic
#
# The native shell can capture shield_in directly in System Audio mode and
# play into shield_out through Settings → Intercepted Audio Output. The
# listen/speak commands can also move an existing stream with pactl (used
# by the launcher and by older app builds).
#
# Usage:
#   scripts/setup_virtual_sink.sh up       create the virtual devices
#   scripts/setup_virtual_sink.sh listen   censor what YOU hear: capture shield_in,
#                                          play to your speakers (route the call
#                                          app's output to shield_in first)
#   scripts/setup_virtual_sink.sh speak    censor what the OTHER SIDE hears: capture
#                                          your mic, play into shield_out (select
#                                          shield_mic as the call app's microphone)
#   scripts/setup_virtual_sink.sh status   show the devices and S.H.I.E.L.D.'s streams
#   scripts/setup_virtual_sink.sh down     remove the virtual devices
#
# listen/speak need S.H.I.E.L.D. capturing (press Start in the app) first.
# Set SHIELD_APP_MATCH to override how the app's streams are recognised
# (case-insensitive substring of application.name / process binary;
# default "shield").

set -euo pipefail

# Absolute path of this script, so help and hints work from any directory.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SINK_IN="shield_in"
SINK_OUT="shield_out"
MIC="shield_mic"
APP_MATCH="${SHIELD_APP_MATCH:-shield}"

die() { echo "error: $*" >&2; exit 1; }

command -v pactl >/dev/null 2>&1 || die "pactl not found (install pulseaudio-utils or pipewire-pulse)."
pactl info >/dev/null 2>&1 || die "no PulseAudio/PipeWire server reachable."

have_sink()   { pactl list short sinks   | awk '{print $2}' | grep -qx "$1"; }
have_source() { pactl list short sources | awk '{print $2}' | grep -qx "$1"; }

up() {
  if have_sink "$SINK_IN"; then echo "$SINK_IN exists"; else
    pactl load-module module-null-sink sink_name="$SINK_IN" \
      sink_properties=device.description="SHIELD_in" >/dev/null
    echo "created sink $SINK_IN"
  fi
  if have_sink "$SINK_OUT"; then echo "$SINK_OUT exists"; else
    pactl load-module module-null-sink sink_name="$SINK_OUT" \
      sink_properties=device.description="SHIELD_out" >/dev/null
    echo "created sink $SINK_OUT"
  fi
  if have_source "$MIC"; then echo "$MIC exists"; else
    pactl load-module module-remap-source source_name="$MIC" master="$SINK_OUT.monitor" \
      source_properties=device.description="SHIELD_mic" >/dev/null
    echo "created virtual microphone $MIC"
  fi
}

down() {
  # Unload every module whose arguments name one of our devices.
  local ids
  ids=$(pactl list short modules | grep -E "(sink_name|source_name)=($SINK_IN|$SINK_OUT|$MIC)\b" | awk '{print $1}' || true)
  if [ -z "$ids" ]; then echo "nothing to remove"; return; fi
  for id in $ids; do pactl unload-module "$id" && echo "removed module $id"; done
}

# Print the ids of S.H.I.E.L.D.'s sink-inputs or source-outputs.
#   $1 = "sink-inputs" | "source-outputs"
app_streams() {
  pactl list "$1" | awk -v match_re="$APP_MATCH" '
    BEGIN { m = tolower(match_re) }
    /^(Sink Input|Source Output) #/ { id = substr($NF, 2); next }
    /application\.name = |application\.process\.binary = / {
      if (index(tolower($0), m) && id != "" && !(id in seen)) { seen[id] = 1; print id }
    }'
}

move_streams() {
  # $1 = sink-inputs|source-outputs, $2 = target device, $3 = pactl move verb
  local ids moved=0
  ids=$(app_streams "$1")
  [ -n "$ids" ] || die "no S.H.I.E.L.D. $1 found — start capture in the app first (or set SHIELD_APP_MATCH; see 'status')."
  for id in $ids; do pactl "$3" "$id" "$2" && moved=$((moved + 1)); done
  echo "moved $moved stream(s) to $2"
}

listen() {
  have_sink "$SINK_IN" || die "run '$SELF up' first"
  move_streams source-outputs "$SINK_IN.monitor" move-source-output
  echo "S.H.I.E.L.D. now captures $SINK_IN. Route the call app's OUTPUT to $SINK_IN"
  echo "(app settings, or: pactl move-sink-input <id> $SINK_IN). You hear the censored copy."
}

speak() {
  have_sink "$SINK_OUT" || die "run '$SELF up' first"
  move_streams sink-inputs "$SINK_OUT" move-sink-input
  echo "S.H.I.E.L.D. now plays into $SINK_OUT. Select '$MIC' (SHIELD_mic) as the call app's"
  echo "MICROPHONE; the other side hears the censored copy of your voice."
}

status() {
  echo "== virtual devices"
  for s in "$SINK_IN" "$SINK_OUT"; do have_sink "$s" && echo "  sink   $s" || echo "  sink   $s (missing)"; done
  have_source "$MIC" && echo "  mic    $MIC" || echo "  mic    $MIC (missing)"
  echo "== S.H.I.E.L.D. streams (match: '$APP_MATCH')"
  echo "  playback: $(app_streams sink-inputs | tr '\n' ' ')"
  echo "  capture:  $(app_streams source-outputs | tr '\n' ' ')"
}

case "${1:-}" in
  up) up ;;
  down) down ;;
  listen) listen ;;
  speak) speak ;;
  status) status ;;
  *) sed -n '2,33p' "$SELF"; exit 1 ;;
esac
