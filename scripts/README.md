# scripts/

| Script | Use it to |
|--------|-----------|
| `shield.sh` | Start and stop S.H.I.E.L.D. for live moderation with one command (Linux) |
| `shield.ps1` | The same for Windows (PowerShell 5.1 or 7, VB-Cable) |
| `setup_virtual_sink.sh` | Create or remove the virtual audio devices and move the app's streams by hand (Linux) |
| `fetch_models.sh` | One-time download of the model weights and caches for offline use |
| `tests/test_shield.sh` | Tests for `shield.sh` (no audio devices needed; run in CI) |
| `tests/test_shield.ps1` | Tests for `shield.ps1` (no audio devices needed; Windows PowerShell or `pwsh`) |

All scripts work from any directory: they find the repository from their own location.

## shield.sh: one-command launcher

```bash
scripts/shield.sh solo --gain 190   # moderate yourself: backend + desktop app
scripts/shield.sh call --gain 190   # a live call: Meet/Discord microphone = SHIELD_mic
scripts/shield.sh status            # backend health, loaded models, devices, loopback
scripts/shield.sh stop              # undo everything shield.sh did
```

**`solo`**
1. Runs preflight checks and prints a fix for each problem:
   - `backend/venv` exists.
   - The ONNX files are real weights, not Git LFS pointers.
   - `backend/.env` has non-default secrets. They are never printed.
   - `frontend/.env` exists. It is created from `.env.example` if missing.
   - `frontend/node_modules` exists.
2. Starts the backend with `HF_HUB_OFFLINE=1`, with logs in `.shield-run/backend.log`.
3. Waits until `/health/ready` reports `ready: true`.
4. Starts the desktop app (`npm run tauri:dev`, log in `.shield-run/app.log`).

**`call`** does everything `solo` does, then sets up routing:
1. Runs `setup_virtual_sink.sh up`.
2. Waits until you press **Start** in the app.
3. Moves the app's playback into `shield_out` (`speak`).
4. Loads a loopback from `shield_out` to your earphones so you hear the censored copy too.

In Meet/Discord, choose **SHIELD_mic** as the microphone.

| Option | Effect |
|--------|--------|
| `--gain <percent>` | Sets the default microphone's volume, e.g. `190` for the AB13X headset (also check its inline mute switch). The old value is restored on stop |
| `--port <n>` | Backend port (default 8000). The app is pointed at it as well |
| `--monitor <sink>` | `call` only: the sink you hear the censored audio on (default: your default output). List sinks with `pactl list short sinks` |
| `--no-app` | Backend (and routing) only |
| `--dry-run` | Print the commands instead of running them |

`solo` and `call` stay in the foreground. **Ctrl+C**, closing the app, or `shield.sh stop`
from another terminal run the same cleanup:
- removes the loopback;
- stops the app;
- removes the virtual devices, but only if shield.sh created them;
- stops the backend;
- restores the mic volume.

Safety rules:
- Only processes that shield.sh started are stopped. It records each PID together with the process start time.
- If a S.H.I.E.L.D. backend is already on the port, it is reused and not stopped. Anything else on the port is refused.
- A second `solo`/`call` while one is running is refused.
- Your default speakers and microphone are never changed.

Timeouts are set by environment variables:
- `SHIELD_READY_TIMEOUT`: seconds to wait for the models to load (default 180).
- `SHIELD_STREAM_TIMEOUT`: seconds to wait for you to press Start (default 600).

If you press Stop and then Start in the app during a call, run
`scripts/setup_virtual_sink.sh speak` again.

**Windows** users run `shield.ps1` (next section).

## shield.ps1: Windows launcher

```powershell
.\scripts\shield.ps1 solo     # backend + desktop app
.\scripts\shield.ps1 call     # solo + VB-Cable check + the routing to select
.\scripts\shield.ps1 status   # backend health, loaded models, VB-Cable present?
.\scripts\shield.ps1 stop     # stop what shield.ps1 started
```

If scripts are blocked: `powershell -ExecutionPolicy Bypass -File scripts\shield.ps1 solo`.

It behaves like `shield.sh`, with these differences:
- Preflight checks `backend\venv\Scripts\python.exe` (and `uvicorn.exe`) and that `npm` is on PATH.
  `call` also checks for VB-Cable: first the audio endpoints (`Get-PnpDevice`), then the registry.
  If VB-Cable is missing, it prints <https://vb-audio.com/Cable/> and stops. It never downloads anything.
- Routing is guided, not scripted, because Windows has no `pactl`. `call` prints what to select:
  - in the app, Settings → *Intercepted Audio Output* → **CABLE Input**;
  - in Meet/Discord, microphone = **CABLE Output**;
  - optionally, *Listen to this device* on CABLE Output to hear the censored copy.
- There is no `--gain` or `--monitor`. For the mic level, use Windows Settings → System → Sound → Input,
  then Settings → Audio Capture → **Calibrate microphone** in the app.
- Logs are in `.shield-run\backend.log` / `backend.err.log` and `app.log` / `app.err.log`.
- **Ctrl+C** runs the cleanup (try/finally). `shield.ps1 stop` from another window asks a running
  launcher to stop through a `stop.request` file, because Windows has no SIGTERM. Process trees are
  ended with `taskkill /T`, and only for PIDs this script recorded (PID plus start time).
- The children share the launcher's console, so closing that window also ends them. Afterwards,
  `shield.ps1 stop` clears the leftover state.

| Option | Effect |
|--------|--------|
| `-Port <n>` | Backend port (default 8000). The app is pointed at it as well |
| `-NoApp` | Backend only |
| `-DryRun` | Print the commands instead of running them |
| `-Help` | Show usage |

A S.H.I.E.L.D. backend already on the port is reused and not stopped, as with
`shield.sh`. `SHIELD_READY_TIMEOUT` and `SHIELD_STATE_DIR` work the same way.

## Manual fallback (what shield.sh runs)

```bash
cd backend && HF_HUB_OFFLINE=1 venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
cd frontend && npm run tauri:dev
pactl set-source-volume "$(pactl get-default-source)" 190%
scripts/setup_virtual_sink.sh up
scripts/setup_virtual_sink.sh speak          # after pressing Start in the app
pactl load-module module-loopback source=shield_out.monitor sink="$(pactl get-default-sink)"
# afterwards
pactl unload-module <loopback module id>
scripts/setup_virtual_sink.sh down
```

## Tests

```bash
bash scripts/tests/test_shield.sh
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\tests\test_shield.ps1   # or: pwsh scripts/tests/test_shield.ps1
```

The PowerShell tests do the same for `shield.ps1`. A stub `PnpDevice` module answers
the VB-Cable check, and a local fake server answers `/health`. They also check that
the script is pure ASCII, which Windows PowerShell 5.1 needs.

The bash tests copy the scripts into a temporary fake repository and replace `pactl`
and `curl` with stubs. They check argument parsing, each preflight failure, and the
`--dry-run` output of every mode. The tests never print secrets and change no audio settings.
