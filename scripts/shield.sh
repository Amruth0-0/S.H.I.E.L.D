#!/usr/bin/env bash
# S.H.I.E.L.D. one-command launcher (Linux, PipeWire / PulseAudio).
#
# Replaces the manual sequence: start the backend, wait for its models, start the
# desktop app, set the mic gain, create the virtual devices, move the app's
# playback stream, add an earphone loopback, and undo all of it afterwards.
#
# Usage:
#   scripts/shield.sh solo   [options]   backend + desktop app (moderate yourself)
#   scripts/shield.sh call   [options]   solo + routing for a live call: the call
#                                        app's microphone is SHIELD_mic
#   scripts/shield.sh stop               stop what shield.sh started, undo routing
#   scripts/shield.sh status             backend health, models, routing, loopback
#
# Options:
#   --gain <percent>   set the default microphone's volume (190 for the AB13X
#                      headset); the old value is restored on stop
#   --port <n>         backend port (default 8000)
#   --monitor <sink>   call: sink to hear the censored audio on (default: the
#                      default output, e.g. your earphones)
#   --no-app           backend (and routing) only; start the app yourself
#   --dry-run          print the commands instead of running them
#   -h, --help         show this help
#
# solo/call stay in the foreground; Ctrl+C (or closing the app) runs the same
# cleanup as 'stop'. Only processes and devices this script created are removed.
# It never changes which speakers or microphone are your defaults (--gain only
# changes the mic volume, and puts it back).
# Environment: SHIELD_READY_TIMEOUT (s, default 180) for the models to load,
# SHIELD_STREAM_TIMEOUT (s, default 600) for you to press Start in the app,
# SHIELD_STATE_DIR (default <repo>/.shield-run) for PIDs and logs.
# Windows/macOS: follow the VB-Cable / BlackHole steps in the README.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROUTING="$SCRIPT_DIR/setup_virtual_sink.sh"
STATE_DIR="${SHIELD_STATE_DIR:-$REPO_ROOT/.shield-run}"
READY_TIMEOUT="${SHIELD_READY_TIMEOUT:-180}"
STREAM_TIMEOUT="${SHIELD_STREAM_TIMEOUT:-600}"
SINK_OUT="shield_out"

# Built-in defaults the backend refuses (backend/app/config.py).
DEFAULT_JWT="shield_jwt_secret_key_change_in_production"
DEFAULT_AUTH="shield_secret"

CMD=""
PORT=8000
GAIN=""
MONITOR=""
NO_APP=0
DRY_RUN=0
STOPPED_LAUNCHER=0

die()  { echo "error: $*" >&2; exit 1; }
warn() { echo "warning: $*" >&2; }
info() { echo "==> $*"; }
usage() { sed -n '2,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
usage_error() { echo "error: $*" >&2; echo "Run 'scripts/shield.sh --help' for usage." >&2; exit 2; }

# Run a command, or print it in dry-run mode.
run() {
  if (( DRY_RUN )); then printf '+'; printf ' %q' "$@"; printf '\n'; return 0; fi
  "$@"
}

# ─── arguments ────────────────────────────────────────────────────────────────

parse_args() {
  while (( $# )); do
    case "$1" in
      solo|call|stop|status)
        [[ -z "$CMD" ]] || usage_error "only one command allowed (got '$CMD' and '$1')"
        CMD="$1" ;;
      --gain)
        [[ $# -ge 2 ]] || usage_error "--gain needs a percentage"
        [[ "$2" =~ ^[0-9]+$ ]] && (( 10#$2 >= 1 && 10#$2 <= 400 )) \
          || usage_error "--gain must be a whole percentage from 1 to 400 (got '$2')"
        GAIN=$((10#$2)); shift ;;
      --port)
        [[ $# -ge 2 ]] || usage_error "--port needs a number"
        [[ "$2" =~ ^[0-9]+$ ]] && (( 10#$2 >= 1 && 10#$2 <= 65535 )) \
          || usage_error "--port must be 1-65535 (got '$2')"
        PORT=$((10#$2)); shift ;;
      --monitor)
        [[ $# -ge 2 && -n "$2" ]] || usage_error "--monitor needs a sink name (see: pactl list short sinks)"
        MONITOR="$2"; shift ;;
      --no-app)  NO_APP=1 ;;
      --dry-run) DRY_RUN=1 ;;
      -h|--help) usage; exit 0 ;;
      *) usage_error "unknown argument '$1'" ;;
    esac
    shift
  done
  [[ -n "$CMD" ]] || usage_error "missing command: solo, call, stop or status"
  if [[ -n "$MONITOR" && "$CMD" != "call" ]]; then usage_error "--monitor only applies to 'call'"; fi
  if [[ -n "$GAIN" || "$NO_APP" == 1 ]] && [[ "$CMD" == "stop" || "$CMD" == "status" ]]; then
    usage_error "--gain/--no-app only apply to 'solo' and 'call'"
  fi
}

# ─── state: <STATE_DIR>/<key> files ───────────────────────────────────────────

state_get() { cat "$STATE_DIR/$1" 2>/dev/null || true; }
state_set() { (( DRY_RUN )) && return 0; mkdir -p "$STATE_DIR"; printf '%s\n' "$2" > "$STATE_DIR/$1"; }
state_del() { (( DRY_RUN )) && return 0; rm -f "$STATE_DIR/$1"; }

# Kernel start time of a PID (field 22 of /proc/<pid>/stat); empty if gone.
proc_start() {
  local s
  s=$(cat "/proc/$1/stat" 2>/dev/null) || return 0
  s=${s##*) }
  # shellcheck disable=SC2086
  set -- $s
  echo "${20}"
}

# A PID recorded as "<pid> <starttime>" is ours only if that exact process lives.
owned_pid() {
  local rec pid start
  rec=$(state_get "$1")
  [[ -n "$rec" ]] || return 1
  read -r pid start <<<"$rec"
  [[ -n "$pid" && -n "$start" && "$(proc_start "$pid")" == "$start" ]] || return 1
  echo "$pid"
}

record_pid() { state_set "$1" "$2 $(proc_start "$2")"; }

# ─── preflight ────────────────────────────────────────────────────────────────

env_value() {  # $1 = file, $2 = key → value with surrounding quotes stripped
  local v
  v=$(grep -E "^[[:space:]]*$2[[:space:]]*=" "$1" | tail -n1 | cut -d= -f2- || true)
  v="${v#"${v%%[![:space:]]*}"}"; v="${v%"${v##*[![:space:]]}"}"
  v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"
  printf '%s' "$v"
}

preflight() {
  local problems=0 f pointers=() n=0
  info "Preflight checks"

  if [[ ! -x "$REPO_ROOT/backend/venv/bin/uvicorn" ]]; then
    echo "  [x] backend/venv missing (no backend/venv/bin/uvicorn)."
    echo "      Fix: README → Getting Started step 2 (python3.12 -m venv venv; pip install -r requirements.txt)."
    problems=1
  else
    echo "  [ok] backend/venv"
  fi

  while IFS= read -r -d '' f; do
    n=$((n + 1))
    if head -c 64 "$f" | grep -q '^version https://git-lfs'; then pointers+=("${f#"$REPO_ROOT/"}"); fi
  done < <(find "$REPO_ROOT/shield_models/exported" -name '*.onnx' -print0 2>/dev/null)
  if (( n == 0 )); then
    echo "  [x] no ONNX models in shield_models/exported/."
    echo "      Fix: scripts/fetch_models.sh (runs git lfs pull)."
    problems=1
  elif (( ${#pointers[@]} )); then
    echo "  [x] ${#pointers[@]} model file(s) are Git LFS pointers, not weights, e.g. ${pointers[0]}"
    echo "      Fix: git lfs install && git lfs pull   (or scripts/fetch_models.sh)"
    problems=1
  else
    echo "  [ok] $n model file(s) in shield_models/exported/"
  fi

  local benv="$REPO_ROOT/backend/.env" jwt auth
  if [[ ! -f "$benv" ]]; then
    echo "  [x] backend/.env missing."
    echo "      Fix: cp backend/.env.example backend/.env, then set JWT_SECRET_KEY and AUTH_SECRET_TOKEN"
    echo "           (python3 -c \"import secrets; print(secrets.token_urlsafe(48))\")."
    problems=1
  else
    # Secret values are compared, never printed.
    jwt=$(env_value "$benv" JWT_SECRET_KEY)
    auth=$(env_value "$benv" AUTH_SECRET_TOKEN)
    if [[ -z "$jwt" || "$jwt" == "$DEFAULT_JWT" || ${#jwt} -lt 32 ]]; then
      echo "  [x] backend/.env: JWT_SECRET_KEY is empty, the built-in default or shorter than 32 characters."
      echo "      Fix: set it to the output of: python3 -c \"import secrets; print(secrets.token_urlsafe(48))\""
      problems=1
    elif [[ -z "$auth" || "$auth" == "$DEFAULT_AUTH" ]]; then
      echo "  [x] backend/.env: AUTH_SECRET_TOKEN is empty or the built-in default."
      echo "      Fix: set it to the output of: python3 -c \"import secrets; print(secrets.token_urlsafe(48))\""
      problems=1
    else
      echo "  [ok] backend/.env secrets set (not shown)"
    fi
  fi

  if [[ ! -d "${SHIELD_MODELS_CACHE_DIR:-$REPO_ROOT/models_cache}" ]]; then
    echo "  [!] models_cache/ missing: with HF_HUB_OFFLINE=1 Whisper and the tokenizer cannot load."
    echo "      Fix: scripts/fetch_models.sh --skip-lfs (needs internet once)."
  fi

  if (( ! NO_APP )); then
    if [[ ! -f "$REPO_ROOT/frontend/.env" ]]; then
      if [[ -f "$REPO_ROOT/frontend/.env.example" ]]; then
        echo "  [ok] frontend/.env missing: creating it from .env.example"
        run cp "$REPO_ROOT/frontend/.env.example" "$REPO_ROOT/frontend/.env"
      else
        echo "  [x] frontend/.env and frontend/.env.example missing."
        problems=1
      fi
    else
      echo "  [ok] frontend/.env"
    fi
    if [[ ! -d "$REPO_ROOT/frontend/node_modules" ]]; then
      echo "  [x] frontend/node_modules missing."
      echo "      Fix: (cd frontend && npm ci)"
      problems=1
    else
      echo "  [ok] frontend/node_modules"
    fi
  fi

  if [[ "$CMD" == "call" || -n "$GAIN" ]]; then
    if ! command -v pactl >/dev/null 2>&1; then
      echo "  [x] pactl not found. Fix: sudo apt install pulseaudio-utils (works with PipeWire too)."
      problems=1
    elif ! pactl info >/dev/null 2>&1; then
      echo "  [x] no PulseAudio/PipeWire server reachable (pactl info failed)."
      problems=1
    else
      echo "  [ok] pactl"
    fi
  fi
  command -v curl >/dev/null 2>&1 || { echo "  [x] curl not found. Fix: sudo apt install curl"; problems=1; }

  (( problems == 0 )) || die "preflight failed; fix the items marked [x] above."
}

# ─── backend ──────────────────────────────────────────────────────────────────

health_url() { echo "http://127.0.0.1:$PORT/health"; }

# HTTP code of /health ("000" = nothing answering).
health_code() { curl -s -m 3 -o /dev/null -w '%{http_code}' "$(health_url)" 2>/dev/null || true; }

is_shield_backend() { curl -s -m 3 "$(health_url)" 2>/dev/null | grep -q '"pipeline"'; }

backend_ready() { curl -s -m 3 "$(health_url)/ready" 2>/dev/null | grep -q '"ready": *true'; }

start_backend() {
  local pid code
  if pid=$(owned_pid backend.pid); then
    info "Backend already started by shield.sh (pid $pid); reusing it."
  else
    state_del backend.pid
    code=$(health_code)
    if [[ "$code" != "000" && -n "$code" ]]; then
      if is_shield_backend; then
        info "A S.H.I.E.L.D. backend not started by shield.sh is already on port $PORT; reusing it (it will not be stopped)."
      else
        die "port $PORT is in use by something that is not the S.H.I.E.L.D. backend (HTTP $code on /health). Stop it or pass --port <n>."
      fi
    else
      local log="$STATE_DIR/backend.log"
      info "Starting backend on 127.0.0.1:$PORT (log: ${log#"$REPO_ROOT/"})"
      if (( DRY_RUN )); then
        run cd "$REPO_ROOT/backend"
        run env HF_HUB_OFFLINE=1 setsid venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
      else
        mkdir -p "$STATE_DIR"
        ( cd "$REPO_ROOT/backend" && exec env HF_HUB_OFFLINE=1 setsid venv/bin/uvicorn app.main:app \
            --host 127.0.0.1 --port "$PORT" >>"$log" 2>&1 </dev/null ) &
        record_pid backend.pid "$!"
        state_set backend.port "$PORT"
      fi
    fi
  fi
  wait_backend_ready
}

wait_backend_ready() {
  if (( DRY_RUN )); then echo "+ wait until $(health_url)/ready reports \"ready\": true (timeout ${READY_TIMEOUT}s)"; return; fi
  info "Waiting for the models to load (up to ${READY_TIMEOUT}s)…"
  local waited=0 pid
  while ! backend_ready; do
    if [[ -s "$STATE_DIR/backend.pid" ]] && ! pid=$(owned_pid backend.pid); then
      tail -n 20 "$STATE_DIR/backend.log" >&2 || true
      die "the backend exited during startup; last log lines above (full log: $STATE_DIR/backend.log)."
    fi
    if (( waited >= READY_TIMEOUT )); then
      curl -s -m 3 "$(health_url)/ready" >&2 || true; echo >&2
      die "backend not ready after ${READY_TIMEOUT}s (see the stage errors above and $STATE_DIR/backend.log). Raise SHIELD_READY_TIMEOUT if the models are just slow."
    fi
    sleep 2; waited=$((waited + 2))
  done
  info "Backend ready: $(health_url)"
}

# ─── desktop app ──────────────────────────────────────────────────────────────

start_app() {
  local pid log="$STATE_DIR/app.log"
  if pid=$(owned_pid app.pid); then info "Desktop app already started by shield.sh (pid $pid)."; return; fi
  state_del app.pid
  if [[ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://localhost:5173/ 2>/dev/null || true)" != "000" ]]; then
    die "port 5173 (Vite) is already in use: is the app already running? Close it, or use --no-app."
  fi
  info "Launching the desktop app (log: ${log#"$REPO_ROOT/"}; the first build can take minutes)"
  # Variables already in the environment win over frontend/.env (Vite), so the
  # app always talks to the backend this script manages.
  if (( DRY_RUN )); then
    run cd "$REPO_ROOT/frontend"
    run env VITE_API_BASE_URL="http://localhost:$PORT" VITE_WS_URL="ws://localhost:$PORT/ws" setsid npm run tauri:dev
    return
  fi
  ( cd "$REPO_ROOT/frontend" && exec env VITE_API_BASE_URL="http://localhost:$PORT" \
      VITE_WS_URL="ws://localhost:$PORT/ws" setsid npm run tauri:dev >>"$log" 2>&1 </dev/null ) &
  record_pid app.pid "$!"
}

# ─── audio ────────────────────────────────────────────────────────────────────

set_gain() {
  [[ -n "$GAIN" ]] || return 0
  local src old
  src=$(pactl get-default-source)
  old=$(pactl get-source-volume "$src" | grep -oE '[0-9]+%' | head -n1 | tr -d %)
  # Keep the value from before the first --gain, so repeated runs restore it.
  if [[ -z "$(state_get gain.old)" ]]; then
    state_set gain.source "$src"; state_set gain.old "$old"
  fi
  info "Microphone $src: volume ${old:-?}% → ${GAIN}% (restored on stop)"
  run pactl set-source-volume "$src" "${GAIN}%"
  if [[ "$(pactl get-source-mute "$src" 2>/dev/null || true)" == *yes* ]]; then
    warn "$src is muted in the OS; unmute it (pactl set-source-mute $src 0)."
  fi
}

gain_hint() {
  [[ -z "$GAIN" ]] && command -v pactl >/dev/null 2>&1 || return 0
  local src vol
  src=$(pactl get-default-source 2>/dev/null || true)
  grep -qi 'ab13x' <<<"$src" || return 0
  vol=$(pactl get-source-volume "$src" 2>/dev/null | grep -oE '[0-9]+%' | head -n1 | tr -d % || true)
  if (( ${vol:-0} < 150 )); then
    warn "the AB13X headset mic is quiet (${vol:-?}%): use --gain 190 and check its inline mute switch."
  fi
}

routing_status_line() { bash "$ROUTING" status 2>/dev/null | grep "$1" || true; }

have_devices() {
  local s; s=$(bash "$ROUTING" status 2>/dev/null) || return 1
  ! grep -q missing <<<"$s"
}

setup_call_routing() {
  if pactl get-default-source | grep -q '^shield_'; then
    die "your default microphone is $(pactl get-default-source); pick your real mic as the default first."
  fi
  if have_devices; then
    info "Virtual devices already exist (created elsewhere; left in place on stop)."
  else
    run bash "$ROUTING" up
    state_set routing.created 1
  fi

  if (( DRY_RUN )); then
    echo "+ wait until the app's playback stream exists (press Start in the Live Console; timeout ${STREAM_TIMEOUT}s)"
  else
    info "Sign in, open the Live Console and press Start. Waiting for the app's playback stream (up to ${STREAM_TIMEOUT}s)…"
    local waited=0
    while [[ -z "$(routing_status_line 'playback:' | sed 's/.*playback://' | tr -d '[:space:]')" ]]; do
      (( waited < STREAM_TIMEOUT )) || die "no S.H.I.E.L.D. playback stream after ${STREAM_TIMEOUT}s; press Start in the app, then run: scripts/setup_virtual_sink.sh speak"
      sleep 2; waited=$((waited + 2))
    done
  fi
  run bash "$ROUTING" speak
  add_loopback
}

add_loopback() {
  local id sink
  id=$(state_get loopback.id)
  if [[ -n "$id" ]] && pactl list short modules | awk '{print $1}' | grep -qx "$id"; then
    info "Earphone loopback already loaded (module $id)."; return
  fi
  sink="${MONITOR:-$(pactl get-default-sink)}"
  [[ "$sink" != shield_* ]] || die "the monitor sink is $sink; pass --monitor <your earphones> (see: pactl list short sinks)."
  pactl list short sinks | awk '{print $2}' | grep -qx "$sink" \
    || die "sink '$sink' not found; choose one from: pactl list short sinks"
  info "Monitor loopback: $SINK_OUT → $sink (you hear the censored copy)"
  if (( DRY_RUN )); then
    run pactl load-module module-loopback source="$SINK_OUT.monitor" sink="$sink" latency_msec=100
    return
  fi
  id=$(pactl load-module module-loopback source="$SINK_OUT.monitor" sink="$sink" latency_msec=100)
  state_set loopback.id "$id"
}

# ─── cleanup ──────────────────────────────────────────────────────────────────

stop_pid() {  # $1 = state key, $2 = label. TERM the process group, KILL after 10 s.
  local pid i
  if pid=$(owned_pid "$1"); then
    info "Stopping $2 (pid $pid)"
    if (( DRY_RUN )); then run kill -TERM -- "-$pid"; return; fi
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 20); do [[ -n "$(proc_start "$pid")" ]] || break; sleep 0.5; done
    if [[ -n "$(proc_start "$pid")" ]]; then
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  elif [[ -n "$(state_get "$1")" ]]; then
    info "$2 already stopped"
  fi
  state_del "$1"
}

cleanup() {
  trap - EXIT
  trap '' INT TERM   # a second Ctrl+C must not interrupt the cleanup
  local id src old did=$STOPPED_LAUNCHER
  echo
  info "Cleaning up"
  id=$(state_get loopback.id)
  if [[ -n "$id" ]]; then
    if pactl list short modules 2>/dev/null | awk '{print $1}' | grep -qx "$id"; then
      run pactl unload-module "$id" && info "Removed earphone loopback (module $id)"
    fi
    state_del loopback.id; did=1
  fi
  [[ -z "$(state_get app.pid)" ]] || did=1
  stop_pid app.pid "desktop app"
  if [[ -n "$(state_get routing.created)" ]]; then
    run bash "$ROUTING" down || warn "could not remove the virtual devices; run: scripts/setup_virtual_sink.sh down"
    state_del routing.created; did=1
  fi
  [[ -z "$(state_get backend.pid)" ]] || did=1
  stop_pid backend.pid "backend"
  state_del backend.port
  src=$(state_get gain.source); old=$(state_get gain.old)
  if [[ -n "$src" && -n "$old" ]]; then
    run pactl set-source-volume "$src" "${old}%" && info "Restored $src volume to ${old}%"
    state_del gain.source; state_del gain.old; did=1
  fi
  state_del launcher.pid
  (( did )) || info "Nothing to stop: shield.sh has nothing running."
}

cmd_stop() {
  local pid i
  if pid=$(owned_pid launcher.pid) && [[ "$pid" != "$$" ]]; then
    # A foreground solo/call is running: let it clean up in its own order.
    info "Asking the running launcher (pid $pid) to stop"
    if (( DRY_RUN )); then run kill -TERM "$pid"; else
      kill -TERM "$pid" 2>/dev/null || true
      for i in $(seq 1 60); do [[ -n "$(proc_start "$pid")" ]] || break; sleep 0.5; done
      info "The launcher stopped and undid its own changes."
    fi
    STOPPED_LAUNCHER=1
  fi
  cleanup
}

# ─── status ───────────────────────────────────────────────────────────────────

cmd_status() {
  local pid code port
  port=$(state_get backend.port); [[ -n "$port" ]] && PORT="$port"
  echo "== backend (port $PORT)"
  code=$(health_code)
  if [[ "$code" == "000" || -z "$code" ]]; then
    echo "  not running"
  else
    if pid=$(owned_pid backend.pid); then echo "  started by shield.sh (pid $pid)"; else echo "  not started by shield.sh"; fi
    curl -s -m 3 "$(health_url)" | python3 -c '
import json, sys
try:
    h = json.load(sys.stdin)
except ValueError:
    print("  /health did not return JSON (not the S.H.I.E.L.D. backend?)")
    sys.exit()
p = h.get("pipeline", {})
print("  status %s, mode %s, ready %s" % (h.get("status"), p.get("mode"), p.get("ready")))
for name, m in p.get("models", {}).items():
    line = "  %-10s %s: %s" % (name, "loaded" if m.get("loaded") else "NOT loaded", m.get("implementation"))
    if m.get("mock"):
        line += " (mock)"
    if m.get("error"):
        line += " - " + str(m["error"])
    print(line)
' 2>/dev/null || echo "  HTTP $code (python3 needed to show models)"
  fi
  echo "== desktop app"
  if pid=$(owned_pid app.pid); then echo "  started by shield.sh (pid $pid)"; else echo "  not started by shield.sh"; fi
  if ! command -v pactl >/dev/null 2>&1 || ! pactl info >/dev/null 2>&1; then
    echo "== routing: pactl / audio server unavailable"; return 0
  fi
  bash "$ROUTING" status | sed 's/^==/== routing:/'
  echo "== earphone loopback"
  local loops
  loops=$(pactl list short modules | grep -E "module-loopback.*source=$SINK_OUT\.monitor" || true)
  if [[ -n "$loops" ]]; then
    while read -r id _ args; do echo "  module $id: $args"; done <<<"$loops"
  else
    echo "  none"
  fi
  if [[ -n "$(state_get gain.old)" ]]; then
    echo "== mic gain: $(state_get gain.source) set by shield.sh; restores to $(state_get gain.old)% on stop"
  fi
}

# ─── solo / call ──────────────────────────────────────────────────────────────

wait_foreground() {
  (( DRY_RUN )) && return 0
  echo "Press Ctrl+C here (or close the app) to stop and undo everything."
  local backend_warned=0
  while true; do
    if (( ! NO_APP )) && ! owned_pid app.pid >/dev/null; then info "The desktop app exited."; break; fi
    if [[ -n "$(state_get backend.pid)" ]] && ! owned_pid backend.pid >/dev/null && (( ! backend_warned )); then
      warn "the backend stopped; see $STATE_DIR/backend.log"; backend_warned=1
      (( NO_APP )) && break
    fi
    sleep 2 & wait $! || true
  done
}

next_steps() {
  echo
  echo "────────────────────────────────────────────────────────────────"
  if (( NO_APP )); then
    echo " Backend: $(health_url). Start the app yourself: cd frontend && npm run tauri:dev"
  else
    echo " In the app: sign in (Register the first time), open Live Console, press Start."
  fi
  if [[ "$CMD" == "call" ]]; then
    echo " In Meet/Discord choose **SHIELD_mic** as the microphone."
    echo " You hear the censored copy on ${MONITOR:-your default output}, about 3 s late."
    echo " If you press Stop/Start in the app, re-route it: scripts/setup_virtual_sink.sh speak"
  else
    echo " Speak: the Live Console shows each decision; the censored copy plays on your default output."
  fi
  echo " No decisions? Watch Input level: the bar must pass the amber mark (raise --gain)."
  echo " Status: scripts/shield.sh status    Stop: Ctrl+C here or scripts/shield.sh stop"
  echo "────────────────────────────────────────────────────────────────"
}

cmd_run() {
  local pid
  if pid=$(owned_pid launcher.pid); then
    die "shield.sh is already running (pid $pid). See 'scripts/shield.sh status', or stop it with 'scripts/shield.sh stop'."
  fi
  (( DRY_RUN )) && info "Dry run: commands are printed, nothing is started or changed."
  preflight
  gain_hint

  if (( ! DRY_RUN )); then
    mkdir -p "$STATE_DIR"
    record_pid launcher.pid "$$"
    trap cleanup EXIT
    trap 'exit 130' INT TERM
  fi

  if [[ -n "$GAIN" ]]; then set_gain; fi
  start_backend
  (( NO_APP )) || start_app
  if [[ "$CMD" == "call" ]]; then setup_call_routing; fi
  next_steps
  wait_foreground
}

main() {
  parse_args "$@"
  case "$CMD" in
    solo|call) cmd_run ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
  esac
}

main "$@"
