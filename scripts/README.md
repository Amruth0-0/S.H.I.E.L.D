# scripts/

| Script | Use it to |
|--------|-----------|
| `shield.sh` | Start and stop S.H.I.E.L.D. for live moderation with one command (Linux) |
| `setup_virtual_sink.sh` | Create or remove the virtual audio devices and move the app's streams by hand (Linux) |
| `fetch_models.sh` | One-time download of the model weights and caches for offline use |
| `tests/test_shield.sh` | Tests for `shield.sh` (no audio devices needed; run in CI) |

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

**Windows** users follow the VB-Cable steps in the root README → *Live Demo Audio
Routing*. A `shield.ps1` launcher is future work.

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

The tests copy the scripts into a temporary fake repository and replace `pactl`
and `curl` with stubs. They check argument parsing, each preflight failure, and the
`--dry-run` output of every mode. The tests never print secrets and change no audio settings.
