#!/usr/bin/env bash
# Tests for scripts/shield.sh: argument parsing, preflight and --dry-run output.
# No audio devices, backend or app are needed: the scripts are copied into a fake
# repository tree and pactl / curl are stubs on PATH.
#
#   bash scripts/tests/test_shield.sh

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
SECRET_JWT="jwt-test-secret-0123456789-abcdefghijklmnop"
SECRET_AUTH="auth-test-secret-zyxwvu"

# ─── fixtures ─────────────────────────────────────────────────────────────────

make_tree() {  # fresh fake repository at $ROOT that passes every preflight check
  ROOT="$TMP/repo-$RANDOM$RANDOM"
  mkdir -p "$ROOT/scripts" "$ROOT/backend/venv/bin" "$ROOT/shield_models/exported/phase2" \
    "$ROOT/frontend/node_modules" "$ROOT/models_cache"
  cp "$REPO/scripts/shield.sh" "$REPO/scripts/setup_virtual_sink.sh" "$ROOT/scripts/"
  printf '#!/bin/sh\n' > "$ROOT/backend/venv/bin/uvicorn"; chmod +x "$ROOT/backend/venv/bin/uvicorn"
  printf 'ONNX\0weights' > "$ROOT/shield_models/exported/ser_model_int8.onnx"
  printf 'ONNX\0weights' > "$ROOT/shield_models/exported/phase2/toxicity_model_int8.onnx"
  printf 'DEBUG=false\nJWT_SECRET_KEY=%s\nAUTH_SECRET_TOKEN="%s"\n' "$SECRET_JWT" "$SECRET_AUTH" > "$ROOT/backend/.env"
  printf 'VITE_API_BASE_URL=http://localhost:8000\n' > "$ROOT/frontend/.env.example"
  cp "$ROOT/frontend/.env.example" "$ROOT/frontend/.env"
  export SHIELD_STATE_DIR="$ROOT/.shield-run"
}

STUBS="$TMP/bin"
mkdir -p "$STUBS"
# pactl: answers read-only queries; any other call is logged as a "write".
cat > "$STUBS/pactl" <<'EOF'
#!/usr/bin/env bash
echo "pactl $*" >> "${PACTL_LOG:-/dev/null}"
case "$*" in
  info) echo "Server Name: PulseAudio (on PipeWire 1.0.5)" ;;
  get-default-source) echo "${FAKE_SOURCE:-alsa_input.usb-AB13X_USB_Audio-00.mono-fallback}" ;;
  get-default-sink) echo "alsa_output.pci-0000_00_1f.3.analog-stereo" ;;
  get-source-volume*) echo "Volume: mono: 65536 / 100% / 0.00 dB" ;;
  get-source-mute*) echo "Mute: no" ;;
  "list short sinks") printf '1\talsa_output.pci-0000_00_1f.3.analog-stereo\tPipeWire\n2\tearbuds\tPipeWire\n' ;;
  "list short sources") printf '1\talsa_input.usb-AB13X_USB_Audio-00.mono-fallback\tPipeWire\n' ;;
  "list short modules"|"list sink-inputs"|"list source-outputs") ;;
  *) echo "WRITE pactl $*" >> "${PACTL_LOG:-/dev/null}" ;;
esac
EOF
# curl: nothing listens anywhere unless FAKE_HEALTH is set (body for :<port>/health).
cat > "$STUBS/curl" <<'EOF'
#!/usr/bin/env bash
url="${*: -1}"
want_code=0; for a in "$@"; do [[ "$a" == "%{http_code}" ]] && want_code=1; done
if [[ -n "${FAKE_HEALTH:-}" && "$url" == */health* ]]; then
  if (( want_code )); then echo "${FAKE_CODE:-200}"; else echo "$FAKE_HEALTH"; fi
  exit 0
fi
(( want_code )) && echo 000
exit 7
EOF
chmod +x "$STUBS/pactl" "$STUBS/curl"
export PATH="$STUBS:$PATH"
export PACTL_LOG="$TMP/pactl.log"

# ─── helpers ──────────────────────────────────────────────────────────────────

# shield <args…>: run the fixture's shield.sh; sets OUT (stdout+stderr) and CODE.
shield() { OUT=$(bash "$ROOT/scripts/shield.sh" "$@" 2>&1); CODE=$?; }

check() {  # check <name> <condition…>
  local name="$1"; shift
  if "$@"; then PASS=$((PASS + 1)); else
    FAIL=$((FAIL + 1)); echo "FAIL: $name"; echo "$OUT" | sed 's/^/    | /'
  fi
}
has()    { grep -qF -- "$1" <<<"$OUT"; }
hasnt()  { ! grep -qF -- "$1" <<<"$OUT"; }
code()   { [[ "$CODE" == "$1" ]]; }
no_secret() { hasnt "$SECRET_JWT" && hasnt "$SECRET_AUTH"; }
no_writes() { ! grep -q WRITE "$PACTL_LOG" 2>/dev/null; }

# ─── argument parsing ─────────────────────────────────────────────────────────

make_tree
shield --help;                       check "help exits 0"            code 0
check "help lists commands"          has "scripts/shield.sh call"
shield;                              check "no command → 2"          code 2
check "no command says so"           has "missing command"
shield launch;                       check "unknown arg → 2"         code 2
shield solo call;                    check "two commands → 2"        code 2
shield solo --port;                  check "--port without value"    code 2
shield solo --port abc;              check "--port abc → 2"          code 2
shield solo --port 70000;            check "--port 70000 → 2"        code 2
shield solo --gain 0;                check "--gain 0 → 2"            code 2
shield solo --gain loud;             check "--gain loud → 2"         code 2
shield solo --monitor earbuds;       check "--monitor needs call"    code 2
shield stop --gain 190;              check "--gain with stop → 2"    code 2

# ─── solo --dry-run ───────────────────────────────────────────────────────────

: > "$PACTL_LOG"
shield solo --dry-run
check "solo dry-run exits 0"         code 0
check "solo: preflight passes"       has "[ok] backend/.env secrets set (not shown)"
check "solo: backend offline"        has "HF_HUB_OFFLINE=1 setsid venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000"
check "solo: waits for ready"        has "127.0.0.1:8000/health/ready"
check "solo: launches app"           has "npm run tauri:dev"
check "solo: app uses backend port"  has "VITE_API_BASE_URL=http://localhost:8000"
check "solo: no routing"             hasnt "setup_virtual_sink.sh up"
check "solo: AB13X gain hint"        has "--gain 190"
check "solo: secrets never printed"  no_secret
check "solo: nothing started"        test ! -e "$SHIELD_STATE_DIR"

shield solo --dry-run --port 8123 --no-app
check "--port/--no-app exits 0"      code 0
check "--port reaches uvicorn"       has "--port 8123"
check "--no-app skips the app"       hasnt "setsid npm run tauri:dev"

shield solo --dry-run --gain 190
check "--gain sets volume"           has "+ pactl set-source-volume alsa_input.usb-AB13X_USB_Audio-00.mono-fallback 190%"
check "--gain reports old value"     has "volume 100% → 190%"
check "--gain: no hint"              hasnt "use --gain 190"
check "dry-run changes no audio"     no_writes

# ─── call --dry-run ───────────────────────────────────────────────────────────

shield call --dry-run
check "call dry-run exits 0"         code 0
check "call: starts backend"         has "uvicorn app.main:app"
check "call: creates devices"        has "setup_virtual_sink.sh up"
check "call: waits for stream"       has "wait until the app's playback stream exists"
check "call: speak"                  has "setup_virtual_sink.sh speak"
check "call: loopback to default"    has "module-loopback source=shield_out.monitor sink=alsa_output.pci-0000_00_1f.3.analog-stereo"
check "call: SHIELD_mic hint"        has "choose **SHIELD_mic** as the microphone"
check "call: dry-run changes nothing" no_writes

shield call --dry-run --monitor earbuds --no-app
check "--monitor exits 0"            code 0
check "--monitor picks the sink"     has "sink=earbuds"
shield call --dry-run --monitor nosuchsink
check "unknown --monitor sink → 1"   code 1
check "unknown sink explained"       has "sink 'nosuchsink' not found"
FAKE_SOURCE=shield_mic shield call --dry-run
check "default mic shield_mic → 1"   code 1

# ─── preflight failures ───────────────────────────────────────────────────────

make_tree; rm -rf "$ROOT/backend/venv"
shield solo --dry-run
check "no venv → 1"                  code 1
check "no venv hint"                 has "backend/venv missing"

make_tree; printf 'version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n' \
  > "$ROOT/shield_models/exported/phase2/toxicity_model_int8.onnx"
shield solo --dry-run
check "LFS pointer → 1"              code 1
check "LFS pointer named"            has "phase2/toxicity_model_int8.onnx"
check "LFS hint"                     has "git lfs pull"

make_tree; rm -f "$ROOT"/shield_models/exported/*.onnx "$ROOT"/shield_models/exported/phase2/*.onnx
shield solo --dry-run
check "no models → 1"                code 1

make_tree; rm "$ROOT/backend/.env"
shield solo --dry-run
check "no backend/.env → 1"          code 1
check "no backend/.env hint"         has "cp backend/.env.example backend/.env"

make_tree; printf 'JWT_SECRET_KEY=shield_jwt_secret_key_change_in_production\nAUTH_SECRET_TOKEN=%s\n' "$SECRET_AUTH" > "$ROOT/backend/.env"
shield solo --dry-run
check "default JWT → 1"              code 1
check "default JWT named"            has "JWT_SECRET_KEY is empty, the built-in default"
check "default JWT: secrets hidden"  no_secret
check "default JWT: default hidden"  hasnt "shield_jwt_secret_key_change_in_production"

make_tree; printf 'JWT_SECRET_KEY=short\nAUTH_SECRET_TOKEN=%s\n' "$SECRET_AUTH" > "$ROOT/backend/.env"
shield solo --dry-run
check "short JWT → 1"                code 1

make_tree; printf 'JWT_SECRET_KEY=%s\nAUTH_SECRET_TOKEN=shield_secret\n' "$SECRET_JWT" > "$ROOT/backend/.env"
shield solo --dry-run
check "default AUTH → 1"             code 1
check "default AUTH: secrets hidden" no_secret

make_tree; rm "$ROOT/frontend/.env"
shield solo --dry-run
check "no frontend/.env still ok"    code 0
check "frontend/.env from example"   has "+ cp $ROOT/frontend/.env.example $ROOT/frontend/.env"
check "dry-run creates no .env"      test ! -e "$ROOT/frontend/.env"

make_tree; rm -rf "$ROOT/frontend/node_modules"
shield solo --dry-run
check "no node_modules → 1"          code 1
check "node_modules hint"            has "npm ci"
shield solo --dry-run --no-app
check "--no-app ignores frontend"    code 0

# ─── backend already on the port ──────────────────────────────────────────────

make_tree
FAKE_HEALTH='{"status":"ok","pipeline":{"mode":"real","ready":true,"models":{"ser":{"loaded":true,"implementation":"onnx","mock":false}}}}' \
  shield solo --dry-run --no-app
check "foreign shield backend reused" code 0
check "reuse is explained"           has "not started by shield.sh is already on port 8000"
check "reuse starts no uvicorn"      hasnt "uvicorn app.main:app"

FAKE_HEALTH='<html>hello</html>' FAKE_CODE=404 shield solo --dry-run --no-app
check "other service on port → 1"    code 1
check "other service explained"      has "not the S.H.I.E.L.D. backend"

# ─── stop / status ────────────────────────────────────────────────────────────

make_tree
shield stop --dry-run
check "stop with nothing → 0"        code 0
check "stop says nothing to stop"    has "Nothing to stop"

# A recorded PID whose start time does not match must never be killed.
mkdir -p "$SHIELD_STATE_DIR"; echo "$$ 1" > "$SHIELD_STATE_DIR/backend.pid"
shield stop --dry-run
check "stale PID not killed"         hasnt "kill"

make_tree
shield status
check "status exits 0"               code 0
check "status: backend down"         has "not running"
check "status: routing shown"        has "shield_mic (missing)"
check "status: loopback shown"       has "== earphone loopback"
FAKE_HEALTH='{"status":"ok","pipeline":{"mode":"real","ready":true,"models":{"ser":{"loaded":true,"implementation":"onnx-int8","mock":false},"toxicity":{"loaded":false,"implementation":"unavailable","error":"missing weights"}}}}' \
  shield status
check "status: models listed"        has "ser        loaded: onnx-int8"
check "status: model error shown"    has "toxicity   NOT loaded: unavailable - missing weights"

# ─── routing script ───────────────────────────────────────────────────────────

check "setup_virtual_sink.sh executable" test -x "$REPO/scripts/setup_virtual_sink.sh"
check "shield.sh executable"         test -x "$REPO/scripts/shield.sh"
OUT=$(cd "$ROOT/backend" && ../scripts/setup_virtual_sink.sh status 2>&1); CODE=$?
check "routing via relative path"    code 0

echo "shield.sh tests: $PASS passed, $FAIL failed"
(( FAIL == 0 ))
