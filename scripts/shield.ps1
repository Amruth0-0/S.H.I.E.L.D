# S.H.I.E.L.D. one-command launcher (Windows, VB-Cable). Windows PowerShell 5.1+ and PowerShell 7.
# Windows counterpart of scripts/shield.sh. Run with -Help for usage.
# Keep this file pure ASCII: Windows PowerShell 5.1 reads BOM-less files as ANSI.

[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0)][string]$Command,
    [string]$Port = '8000',
    [switch]$NoApp,
    [switch]$DryRun,
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)

$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$StateDir = if ($env:SHIELD_STATE_DIR) { $env:SHIELD_STATE_DIR } else { Join-Path $RepoRoot '.shield-run' }
$ReadyTimeout = if ($env:SHIELD_READY_TIMEOUT) { [int]$env:SHIELD_READY_TIMEOUT } else { 180 }
$OnWindows = ($PSVersionTable.PSEdition -eq 'Desktop') -or $IsWindows
$VbCablePage = 'https://vb-audio.com/Cable/'

# Built-in defaults the backend refuses (backend/config/settings.py).
$DefaultJwt = 'shield_jwt_secret_key_change_in_production'
$DefaultAuth = 'shield_secret'

# Repository path from a backslash-separated relative path (works on any OS).
function Get-RepoPath([string]$Rel) { [System.IO.Path]::Combine([string[]](@($RepoRoot) + ($Rel -split '\\'))) }

function Show-Usage {
    @'
S.H.I.E.L.D. one-command launcher (Windows, VB-Cable)

Usage:
  .\scripts\shield.ps1 solo   [options]   backend + desktop app (moderate yourself)
  .\scripts\shield.ps1 call   [options]   solo + VB-Cable check and routing steps for a
                                          live call (call app microphone = CABLE Output)
  .\scripts\shield.ps1 stop               stop what shield.ps1 started
  .\scripts\shield.ps1 status             backend health, models, VB-Cable presence

Options:
  -Port <n>    backend port (default 8000); the app is pointed at it as well
  -NoApp       backend only; start the app yourself
  -DryRun      print the commands instead of running them
  -Help        show this help

solo/call stay in the foreground; Ctrl+C (or closing the app) stops only the
processes this script started. Routing on Windows is guided, not scripted: the
launcher prints exactly what to select. Mic gain: Windows Settings > System > Sound
> Input, then the app's Settings > Audio Capture > Calibrate microphone.
Environment: SHIELD_READY_TIMEOUT (s, default 180), SHIELD_STATE_DIR (default
<repo>\.shield-run) for PIDs and logs.
If scripts are blocked: powershell -ExecutionPolicy Bypass -File scripts\shield.ps1 solo
'@
}

function Write-Info([string]$Msg) { Write-Host "==> $Msg" }
function Write-Warn([string]$Msg) { [Console]::Error.WriteLine("warning: $Msg") }
function Stop-WithError([string]$Msg) { [Console]::Error.WriteLine("error: $Msg"); exit 1 }
function Stop-Usage([string]$Msg) {
    [Console]::Error.WriteLine("error: $Msg")
    [Console]::Error.WriteLine("Run '.\scripts\shield.ps1 -Help' for usage.")
    exit 2
}
function Write-Step([string]$Line) { Write-Host "+ $Line" }

# --- arguments ----------------------------------------------------------------

if ($Help) { Show-Usage; exit 0 }
if ($Rest -and $Rest.Count -gt 0) {
    if ($Command -and ($Rest[0] -in @('solo', 'call', 'stop', 'status'))) {
        Stop-Usage "only one command allowed (got '$Command' and '$($Rest[0])')"
    }
    Stop-Usage "unknown argument '$($Rest[0])'"
}
if (-not $Command) { Stop-Usage 'missing command: solo, call, stop or status' }
if ($Command -notin @('solo', 'call', 'stop', 'status')) { Stop-Usage "unknown argument '$Command'" }
$PortNum = 0
if (-not [int]::TryParse($Port, [ref]$PortNum) -or $PortNum -lt 1 -or $PortNum -gt 65535) {
    Stop-Usage "-Port must be 1-65535 (got '$Port')"
}
if ($NoApp -and ($Command -in @('stop', 'status'))) { Stop-Usage "-NoApp only applies to 'solo' and 'call'" }

# --- state: <StateDir>\<key> files --------------------------------------------

function Get-State([string]$Key) {
    $f = Join-Path $StateDir $Key
    if (Test-Path -LiteralPath $f) { return ((Get-Content -LiteralPath $f -Raw) -as [string]).Trim() }
    return ''
}
function Set-State([string]$Key, [string]$Value) {
    if ($DryRun) { return }
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
    Set-Content -LiteralPath (Join-Path $StateDir $Key) -Value $Value
}
function Remove-State([string]$Key) {
    if ($DryRun) { return }
    Remove-Item -LiteralPath (Join-Path $StateDir $Key) -Force -ErrorAction SilentlyContinue
}

# Start time (UTC ticks) of a PID; empty if the process is gone.
function Get-ProcStart([int]$ProcId) {
    try { return [string](Get-Process -Id $ProcId -ErrorAction Stop).StartTime.ToUniversalTime().Ticks }
    catch { return '' }
}

# A PID recorded as "<pid> <start>" is ours only if that exact process still runs.
# Start times are compared to within 1 s: off Windows, .NET derives them from an
# estimated boot time that differs slightly between processes.
function Get-OwnedPid([string]$Key) {
    $parts = (Get-State $Key) -split '\s+'
    if ($parts.Count -lt 2) { return $null }
    $procId = 0; $recorded = [long]0; $now = [long]0
    if (-not [int]::TryParse($parts[0], [ref]$procId) -or -not [long]::TryParse($parts[1], [ref]$recorded)) { return $null }
    if (-not [long]::TryParse((Get-ProcStart $procId), [ref]$now)) { return $null }
    if ([Math]::Abs($now - $recorded) -lt 10000000) { return $procId }
    return $null
}
function Save-Pid([string]$Key, [int]$ProcId) { Set-State $Key "$ProcId $(Get-ProcStart $ProcId)" }

# --- HTTP ---------------------------------------------------------------------

function Get-HealthUrl { "http://127.0.0.1:$PortNum/health" }

# @{ Code = HTTP status (0 = nothing answering); Body = response text }
function Invoke-Http([string]$Url) {
    try {
        $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
        # PowerShell 7 returns bytes when the response has no text Content-Type.
        $body = if ($r.Content -is [byte[]]) { [System.Text.Encoding]::UTF8.GetString($r.Content) } else { [string]$r.Content }
        return @{ Code = [int]$r.StatusCode; Body = $body }
    } catch {
        $resp = $_.Exception.Response
        if ($null -ne $resp) {
            $body = ''
            if ($_.ErrorDetails) { $body = [string]$_.ErrorDetails.Message }
            return @{ Code = [int]$resp.StatusCode; Body = $body }
        }
        return @{ Code = 0; Body = '' }
    }
}

function Test-BackendReady {
    $r = Invoke-Http "$(Get-HealthUrl)/ready"
    return ($r.Code -eq 200 -and $r.Body -match '"ready"\s*:\s*true')
}

function Test-PortOpen([int]$P) {
    foreach ($h in @('127.0.0.1', '::1')) {
        $family = if ($h -eq '::1') { [System.Net.Sockets.AddressFamily]::InterNetworkV6 } else { [System.Net.Sockets.AddressFamily]::InterNetwork }
        $c = New-Object System.Net.Sockets.TcpClient($family)
        try { if ($c.ConnectAsync($h, $P).Wait(500) -and $c.Connected) { return $true } } catch { }
        finally { $c.Close() }
    }
    return $false
}

# --- VB-Cable -----------------------------------------------------------------

# Returns @{ State = 'installed' | 'missing' | 'unknown'; Names = endpoint names found }
function Get-VbCable {
    if (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue) {
        try {
            $names = @(Get-PnpDevice -Class AudioEndpoint -PresentOnly -ErrorAction SilentlyContinue |
                Where-Object { $_.FriendlyName -like '*VB-Audio*' -or $_.FriendlyName -like 'CABLE*' } |
                ForEach-Object { $_.FriendlyName } | Sort-Object -Unique)
            if ($names.Count) { return @{ State = 'installed'; Names = $names } }
            return @{ State = 'missing'; Names = @() }
        } catch { }
    }
    # Fallback: audio endpoint names in the registry (readable without admin).
    $root = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio'
    if ($OnWindows -and (Test-Path $root)) {
        $nameKey = '{a45c254e-df1c-4efd-8020-67d146a850e0},2'
        $names = @(foreach ($flow in 'Render', 'Capture') {
            Get-ChildItem "$root\$flow" -ErrorAction SilentlyContinue | ForEach-Object {
                $p = Get-ItemProperty -LiteralPath "$($_.PSPath)\Properties" -ErrorAction SilentlyContinue
                if ($p -and $p.$nameKey -and ($p.$nameKey -like 'CABLE*')) { "$($p.$nameKey) (VB-Audio Virtual Cable)" }
            }
        }) | Sort-Object -Unique
        if ($names) { return @{ State = 'installed'; Names = @($names) } }
        return @{ State = 'missing'; Names = @() }
    }
    return @{ State = 'unknown'; Names = @() }
}

# --- preflight ----------------------------------------------------------------

function Get-EnvValue([string]$File, [string]$Key) {
    $v = ''
    foreach ($line in Get-Content -LiteralPath $File) {
        if ($line -match "^\s*$Key\s*=(.*)$") { $v = $Matches[1] }
    }
    $v = $v.Trim()
    if ($v.Length -ge 2 -and (($v[0] -eq '"' -and $v[-1] -eq '"') -or ($v[0] -eq "'" -and $v[-1] -eq "'"))) {
        $v = $v.Substring(1, $v.Length - 2)
    }
    return $v
}

function Test-LfsPointer([string]$File) {
    $fs = [System.IO.File]::OpenRead($File)
    try {
        $buf = New-Object byte[] 64
        $n = $fs.Read($buf, 0, 64)
        return ([System.Text.Encoding]::ASCII.GetString($buf, 0, $n)).StartsWith('version https://git-lfs')
    } finally { $fs.Close() }
}

function Invoke-Preflight {
    $problems = 0
    Write-Info 'Preflight checks'
    $venv = (Get-RepoPath 'backend\venv\Scripts')
    $secretHint = 'backend\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"'

    if (-not (Test-Path -LiteralPath (Join-Path $venv 'python.exe'))) {
        Write-Host '  [x] backend\venv missing (no backend\venv\Scripts\python.exe).'
        Write-Host '      Fix: README -> Getting Started step 2 (py -3.12 -m venv venv; venv\Scripts\pip install -r requirements.txt).'
        $problems++
    } elseif (-not (Test-Path -LiteralPath (Join-Path $venv 'uvicorn.exe'))) {
        Write-Host '  [x] backend\venv has no uvicorn: the requirements are not installed.'
        Write-Host '      Fix: cd backend; venv\Scripts\pip install -r requirements.txt'
        $problems++
    } else {
        Write-Host '  [ok] backend\venv'
    }

    $models = @(Get-ChildItem -LiteralPath ((Get-RepoPath 'shield_models\exported')) -Recurse -Filter '*.onnx' -File -ErrorAction SilentlyContinue)
    $pointers = @($models | Where-Object { Test-LfsPointer $_.FullName })
    if ($models.Count -eq 0) {
        Write-Host '  [x] no ONNX models in shield_models\exported\.'
        Write-Host '      Fix: git lfs install; git lfs pull'
        $problems++
    } elseif ($pointers.Count) {
        $example = $pointers[0].FullName.Substring($RepoRoot.Length + 1)
        Write-Host "  [x] $($pointers.Count) model file(s) are Git LFS pointers, not weights, e.g. $example"
        Write-Host '      Fix: git lfs install; git lfs pull'
        $problems++
    } else {
        Write-Host "  [ok] $($models.Count) model file(s) in shield_models\exported\"
    }

    $benv = (Get-RepoPath 'backend\.env')
    if (-not (Test-Path -LiteralPath $benv)) {
        Write-Host '  [x] backend\.env missing.'
        Write-Host '      Fix: copy backend\.env.example backend\.env, then set JWT_SECRET_KEY and AUTH_SECRET_TOKEN'
        Write-Host "           ($secretHint)."
        $problems++
    } else {
        # Secret values are compared, never printed.
        $jwt = Get-EnvValue $benv 'JWT_SECRET_KEY'
        $auth = Get-EnvValue $benv 'AUTH_SECRET_TOKEN'
        if (-not $jwt -or $jwt -eq $DefaultJwt -or $jwt.Length -lt 32) {
            Write-Host '  [x] backend\.env: JWT_SECRET_KEY is empty, the built-in default or shorter than 32 characters.'
            Write-Host "      Fix: set it to the output of: $secretHint"
            $problems++
        } elseif (-not $auth -or $auth -eq $DefaultAuth) {
            Write-Host '  [x] backend\.env: AUTH_SECRET_TOKEN is empty or the built-in default.'
            Write-Host "      Fix: set it to the output of: $secretHint"
            $problems++
        } else {
            Write-Host '  [ok] backend\.env secrets set (not shown)'
        }
    }

    $cache = if ($env:SHIELD_MODELS_CACHE_DIR) { $env:SHIELD_MODELS_CACHE_DIR } else { (Get-RepoPath 'models_cache') }
    $asrModel = if ($env:FASTER_WHISPER_MODEL) { $env:FASTER_WHISPER_MODEL } else { 'base.en' }
    if (-not (Test-Path -LiteralPath $cache)) {
        Write-Host '  [!] models_cache\ missing: with HF_HUB_OFFLINE=1 Whisper and the tokenizer cannot load.'
        Write-Host '      Fix (Git Bash, needs internet once): scripts/fetch_models.sh --skip-lfs'
    } elseif (-not (Test-Path -LiteralPath ([System.IO.Path]::Combine($cache, 'faster-whisper', $asrModel, 'model.bin')))) {
        Write-Host "  [!] faster-whisper $asrModel not cached: with HF_HUB_OFFLINE=1 ASR cannot load."
        Write-Host '      Fix (Git Bash, needs internet once): scripts/fetch_models.sh --skip-lfs,'
        Write-Host "      or set `$env:FASTER_WHISPER_MODEL='tiny.en' if only tiny.en is cached (D26)."
    }

    if (-not $NoApp) {
        $fenv = (Get-RepoPath 'frontend\.env')
        $fexample = (Get-RepoPath 'frontend\.env.example')
        if (Test-Path -LiteralPath $fenv) {
            Write-Host '  [ok] frontend\.env'
        } elseif (Test-Path -LiteralPath $fexample) {
            Write-Host '  [ok] frontend\.env missing: creating it from .env.example'
            if ($DryRun) { Write-Step "Copy-Item '$fexample' '$fenv'" } else { Copy-Item -LiteralPath $fexample -Destination $fenv }
        } else {
            Write-Host '  [x] frontend\.env and frontend\.env.example missing.'
            $problems++
        }
        if (-not (Test-Path -LiteralPath ((Get-RepoPath 'frontend\node_modules')))) {
            Write-Host '  [x] frontend\node_modules missing.'
            Write-Host '      Fix: cd frontend; npm ci'
            $problems++
        } else {
            Write-Host '  [ok] frontend\node_modules'
        }
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            Write-Host '  [x] npm not found. Fix: install Node.js 20 (README -> Prerequisites).'
            $problems++
        }
    }

    if ($Command -eq 'call') {
        $vb = Get-VbCable
        switch ($vb.State) {
            'installed' { Write-Host "  [ok] VB-Cable: $($vb.Names -join ', ')" }
            'missing' {
                Write-Host '  [x] VB-Cable not found (no "CABLE Input" / "CABLE Output" audio device).'
                Write-Host "      Fix: install it from $VbCablePage (run the setup as administrator, then reboot)."
                $problems++
            }
            default { Write-Host '  [!] could not check for VB-Cable (not Windows?).' }
        }
    }

    if ($problems) { Stop-WithError 'preflight failed; fix the items marked [x] above.' }
}

# --- processes ----------------------------------------------------------------

# Start a background process with extra environment variables; returns it.
function Start-Background([string]$File, [string[]]$ArgList, [string]$Dir, [hashtable]$EnvVars, [string]$LogBase) {
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
    $saved = @{}
    foreach ($k in $EnvVars.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $EnvVars[$k]) }
    try {
        $opts = @{
            FilePath = $File; ArgumentList = $ArgList; WorkingDirectory = $Dir; PassThru = $true
            RedirectStandardOutput = "$LogBase.log"; RedirectStandardError = "$LogBase.err.log"
        }
        # Same console as the launcher: Ctrl+C reaches the children too (uvicorn then shuts
        # down cleanly) and closing the window ends them; output still goes to the log files.
        $opts.NoNewWindow = $true
        return Start-Process @opts
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
}

# Stop a process tree recorded under $Key, but only if it is still the process we started.
function Stop-Owned([string]$Key, [string]$Label) {
    $procId = Get-OwnedPid $Key
    if ($procId) {
        Write-Info "Stopping $Label (pid $procId)"
        if ($DryRun) { Write-Step "taskkill /PID $procId /T /F"; return }
        if ($OnWindows) {
            & taskkill.exe /PID $procId /T 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0) {
                for ($i = 0; $i -lt 20 -and (Get-ProcStart $procId); $i++) { Start-Sleep -Milliseconds 500 }
            }
            if (Get-ProcStart $procId) { & taskkill.exe /PID $procId /T /F 2>&1 | Out-Null }
        } else {
            try { (Get-Process -Id $procId).Kill($true) } catch { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue }
        }
    } elseif (Get-State $Key) {
        Write-Info "$Label already stopped"
    }
    Remove-State $Key
}

# --- backend ------------------------------------------------------------------

function Start-Backend {
    $procId = Get-OwnedPid 'backend.pid'
    if ($procId) {
        Write-Info "Backend already started by shield.ps1 (pid $procId); reusing it."
    } else {
        Remove-State 'backend.pid'
        $h = Invoke-Http (Get-HealthUrl)
        if ($h.Code -ne 0) {
            if ($h.Body -match '"pipeline"') {
                Write-Info "A S.H.I.E.L.D. backend not started by shield.ps1 is already on port $PortNum; reusing it (it will not be stopped)."
            } else {
                Stop-WithError "port $PortNum is in use by something that is not the S.H.I.E.L.D. backend (HTTP $($h.Code) on /health). Stop it or pass -Port <n>."
            }
        } else {
            $backend = (Get-RepoPath 'backend')
            $python = Get-RepoPath 'backend\venv\Scripts\python.exe'
            $uvArgs = @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', "$PortNum")
            Write-Info "Starting backend on 127.0.0.1:$PortNum (log: $(Join-Path $StateDir 'backend.err.log'))"
            if ($DryRun) {
                Write-Step "cd $backend"
                Write-Step "`$env:HF_HUB_OFFLINE='1'; venv\Scripts\python.exe $($uvArgs -join ' ')"
            } else {
                $p = Start-Background $python $uvArgs $backend @{ HF_HUB_OFFLINE = '1' } (Join-Path $StateDir 'backend')
                Save-Pid 'backend.pid' $p.Id
                Set-State 'backend.port' "$PortNum"
            }
        }
    }
    Wait-BackendReady
}

function Wait-BackendReady {
    if ($DryRun) { Write-Step "wait until $(Get-HealthUrl)/ready reports `"ready`": true (timeout ${ReadyTimeout}s)"; return }
    Write-Info "Waiting for the models to load (up to ${ReadyTimeout}s)..."
    $waited = 0
    while (-not (Test-BackendReady)) {
        if ((Get-State 'backend.pid') -and -not (Get-OwnedPid 'backend.pid')) {
            $log = Join-Path $StateDir 'backend.err.log'
            if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 20 | ForEach-Object { [Console]::Error.WriteLine($_) } }
            Stop-WithError "the backend exited during startup; last log lines above (full log: $log)."
        }
        if ($waited -ge $ReadyTimeout) {
            [Console]::Error.WriteLine((Invoke-Http "$(Get-HealthUrl)/ready").Body)
            Stop-WithError "backend not ready after ${ReadyTimeout}s (see the stage errors above and $StateDir\backend.err.log). Raise SHIELD_READY_TIMEOUT if the models are just slow."
        }
        Start-Sleep -Seconds 2; $waited += 2
    }
    Write-Info "Backend ready: $(Get-HealthUrl)"
}

# --- desktop app --------------------------------------------------------------

function Start-App {
    $procId = Get-OwnedPid 'app.pid'
    if ($procId) { Write-Info "Desktop app already started by shield.ps1 (pid $procId)."; return }
    Remove-State 'app.pid'
    if (Test-PortOpen 5173) {
        $msg = 'port 5173 (Vite) is already in use: is the app already running? Close it, or use -NoApp.'
        if ($DryRun) { Write-Warn $msg } else { Stop-WithError $msg }
    }
    $frontend = (Get-RepoPath 'frontend')
    Write-Info "Launching the desktop app (log: $(Join-Path $StateDir 'app.log'); the first build can take minutes)"
    # Variables already in the environment win over frontend\.env (Vite), so the
    # app always talks to the backend this script manages.
    $vite = @{ VITE_API_BASE_URL = "http://localhost:$PortNum"; VITE_WS_URL = "ws://localhost:$PortNum/ws" }
    if ($DryRun) {
        Write-Step "cd $frontend"
        Write-Step "`$env:VITE_API_BASE_URL='$($vite.VITE_API_BASE_URL)'; `$env:VITE_WS_URL='$($vite.VITE_WS_URL)'; npm run tauri:dev"
        return
    }
    if ($OnWindows) { $file = 'cmd.exe'; $argList = @('/c', 'npm', 'run', 'tauri:dev') }
    else { $file = 'npm'; $argList = @('run', 'tauri:dev') }
    $p = Start-Background $file $argList $frontend $vite (Join-Path $StateDir 'app')
    Save-Pid 'app.pid' $p.Id
}

# --- cleanup / stop -----------------------------------------------------------

function Invoke-Cleanup([bool]$StoppedLauncher = $false) {
    Write-Host ''
    Write-Info 'Cleaning up'
    $did = $StoppedLauncher -or [bool](Get-State 'app.pid') -or [bool](Get-State 'backend.pid')
    Stop-Owned 'app.pid' 'desktop app'
    Stop-Owned 'backend.pid' 'backend'
    Remove-State 'backend.port'
    Remove-State 'stop.request'
    Remove-State 'launcher.pid'
    if (-not $did) { Write-Info 'Nothing to stop: shield.ps1 has nothing running.' }
}

function Invoke-Stop {
    $stopped = $false
    $procId = Get-OwnedPid 'launcher.pid'
    if ($procId -and $procId -ne $PID) {
        # A foreground solo/call is running: ask it to clean up itself (Windows has no SIGTERM).
        Write-Info "Asking the running launcher (pid $procId) to stop"
        if ($DryRun) { Write-Step "create $(Join-Path $StateDir 'stop.request')" } else {
            Set-State 'stop.request' '1'
            for ($i = 0; $i -lt 60 -and (Get-ProcStart $procId); $i++) { Start-Sleep -Milliseconds 500 }
            Write-Info 'The launcher stopped and undid its own changes.'
        }
        $stopped = $true
    }
    Invoke-Cleanup $stopped
}

# --- status -------------------------------------------------------------------

function Show-VbCable {
    $vb = Get-VbCable
    switch ($vb.State) {
        'installed' { Write-Host "== VB-Cable: installed ($($vb.Names -join ', '))" }
        'missing' { Write-Host "== VB-Cable: NOT installed (download page: $VbCablePage)" }
        default { Write-Host '== VB-Cable: cannot check on this system' }
    }
}

function Invoke-Status {
    $saved = Get-State 'backend.port'
    if ($saved) { $script:PortNum = [int]$saved }
    Write-Host "== backend (port $PortNum)"
    $h = Invoke-Http (Get-HealthUrl)
    if ($h.Code -eq 0) {
        Write-Host '  not running'
    } else {
        $procId = Get-OwnedPid 'backend.pid'
        if ($procId) { Write-Host "  started by shield.ps1 (pid $procId)" } else { Write-Host '  not started by shield.ps1' }
        try { $j = $h.Body | ConvertFrom-Json } catch { $j = $null }
        if ($null -eq $j -or $null -eq $j.pipeline) {
            Write-Host "  HTTP $($h.Code): /health did not return S.H.I.E.L.D. JSON (not the S.H.I.E.L.D. backend?)"
        } else {
            $p = $j.pipeline
            Write-Host "  status $($j.status), mode $($p.mode), ready $($p.ready)"
            if ($p.models) {
                foreach ($m in $p.models.PSObject.Properties) {
                    $v = $m.Value
                    $state = if ($v.loaded) { 'loaded' } else { 'NOT loaded' }
                    $line = '  {0,-10} {1}: {2}' -f $m.Name, $state, $v.implementation
                    if ($v.mock) { $line += ' (mock)' }
                    if ($v.error) { $line += " - $($v.error)" }
                    Write-Host $line
                }
            }
        }
    }
    Write-Host '== desktop app'
    $procId = Get-OwnedPid 'app.pid'
    if ($procId) { Write-Host "  started by shield.ps1 (pid $procId)" } else { Write-Host '  not started by shield.ps1' }
    Show-VbCable
}

# --- solo / call --------------------------------------------------------------

function Show-NextSteps {
    $bar = '-' * 72
    Write-Host ''
    Write-Host $bar
    if ($NoApp) {
        Write-Host " Backend: $(Get-HealthUrl). Start the app yourself: cd frontend; npm run tauri:dev"
    } else {
        Write-Host ' In the app: sign in (Register the first time), open Live Console, press Start.'
    }
    if ($Command -eq 'call') {
        Write-Host ' Routing (Windows has no pactl, so select these by hand):'
        Write-Host '  1. App: Settings > Intercepted Audio Output > "CABLE Input (VB-Audio Virtual Cable)".'
        Write-Host '     Keep Audio Capture on your real microphone.'
        Write-Host '  2. Meet/Discord: microphone = "CABLE Output (VB-Audio Virtual Cable)".'
        Write-Host '  3. Optional, to hear the censored copy (about 3 s late): run  control mmsys.cpl,,1'
        Write-Host '     Recording > CABLE Output > Properties > Listen > tick "Listen to this device",'
        Write-Host '     Playback through: your earphones. Untick it after the call.'
        Write-Host ' Do not make CABLE Input/Output your Windows default devices.'
    } else {
        Write-Host ' Speak: the Live Console shows each decision; the censored copy plays on your default output.'
    }
    Write-Host ' No decisions? Watch Input level: the bar must pass the amber mark. Raise the mic in'
    Write-Host ' Windows Settings > System > Sound > Input (start ms-settings:sound), then'
    Write-Host ' the app''s Settings > Audio Capture > Calibrate microphone.'
    Write-Host ' Status: .\scripts\shield.ps1 status    Stop: Ctrl+C here or .\scripts\shield.ps1 stop'
    Write-Host $bar
}

function Wait-Foreground {
    if ($DryRun) { return }
    Write-Host 'Press Ctrl+C here (or close the app) to stop everything shield.ps1 started.'
    $backendWarned = $false
    while ($true) {
        if (Get-State 'stop.request') { Write-Info "Stop requested by 'shield.ps1 stop'."; break }
        if (-not $NoApp -and -not (Get-OwnedPid 'app.pid')) { Write-Info 'The desktop app exited.'; break }
        if ((Get-State 'backend.pid') -and -not (Get-OwnedPid 'backend.pid') -and -not $backendWarned) {
            Write-Warn "the backend stopped; see $StateDir\backend.err.log"
            $backendWarned = $true
            if ($NoApp) { break }
        }
        Start-Sleep -Seconds 1
    }
}

function Invoke-Run {
    $procId = Get-OwnedPid 'launcher.pid'
    if ($procId) {
        Stop-WithError "shield.ps1 is already running (pid $procId). See '.\scripts\shield.ps1 status', or stop it with '.\scripts\shield.ps1 stop'."
    }
    if ($DryRun) { Write-Info 'Dry run: commands are printed, nothing is started or changed.' }
    Invoke-Preflight
    if ($DryRun) {
        Start-Backend
        if (-not $NoApp) { Start-App }
        Show-NextSteps
        return
    }
    Remove-State 'stop.request'
    Save-Pid 'launcher.pid' $PID
    # finally runs on Ctrl+C, on errors and on exit.
    try {
        Start-Backend
        if (-not $NoApp) { Start-App }
        Show-NextSteps
        Wait-Foreground
    } finally {
        Invoke-Cleanup
    }
}

switch ($Command) {
    'solo' { Invoke-Run }
    'call' { Invoke-Run }
    'stop' { Invoke-Stop }
    'status' { Invoke-Status }
}
