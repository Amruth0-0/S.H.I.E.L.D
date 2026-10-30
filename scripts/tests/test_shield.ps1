# Tests for scripts/shield.ps1: argument parsing, preflight, -DryRun output, stop and status.
# No backend, app or audio devices are needed: the script is copied into a fake repository,
# VB-Cable detection is answered by a stub PnpDevice module, and /health by a local fake server.
# Runs on Windows PowerShell 5.1 and PowerShell 7 (Windows or Linux).
#
#   powershell -ExecutionPolicy Bypass -File scripts\tests\test_shield.ps1
#   pwsh scripts/tests/test_shield.ps1

$ErrorActionPreference = 'Stop'

$Repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("shield-ps1-test-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $Tmp | Out-Null
$PsExe = (Get-Process -Id $PID).Path
$OnWindows = ($PSVersionTable.PSEdition -eq 'Desktop') -or $IsWindows

$script:Pass = 0
$script:Fail = 0
$SecretJwt = 'jwt-test-secret-0123456789-abcdefghijklmnop'
$SecretAuth = 'auth-test-secret-zyxwvu'

# --- stubs --------------------------------------------------------------------

# PnpDevice stub: FAKE_VBCABLE=installed lists the two VB-Cable endpoints, anything else none.
$StubModules = Join-Path $Tmp 'modules'
New-Item -ItemType Directory -Force -Path (Join-Path $StubModules 'PnpDevice') | Out-Null
Set-Content -LiteralPath (Join-Path (Join-Path $StubModules 'PnpDevice') 'PnpDevice.psm1') -Value @'
function Get-PnpDevice {
    param([string]$Class, [switch]$PresentOnly)
    if ($env:FAKE_VBCABLE -eq 'installed') {
        [pscustomobject]@{ FriendlyName = 'CABLE Input (VB-Audio Virtual Cable)' }
        [pscustomobject]@{ FriendlyName = 'CABLE Output (VB-Audio Virtual Cable)' }
    }
}
Export-ModuleMember -Function Get-PnpDevice
'@

# npm stub on PATH (preflight only checks that npm exists; dry runs never call it).
$StubBin = Join-Path $Tmp 'bin'
New-Item -ItemType Directory -Force -Path $StubBin | Out-Null
if ($OnWindows) {
    Set-Content -LiteralPath (Join-Path $StubBin 'npm.cmd') -Value '@echo off'
} else {
    Set-Content -LiteralPath (Join-Path $StubBin 'npm') -Value "#!/bin/sh`nexit 0"
    & chmod +x (Join-Path $StubBin 'npm')
}

function Get-FreePort {
    $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $l.Start(); $p = $l.LocalEndpoint.Port; $l.Stop()
    return $p
}

# Minimal HTTP server on 127.0.0.1:<port> answering every request with $Code / $Body.
function Start-FakeServer([int]$Port, [int]$Code, [string]$Body) {
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $Port)
    $listener.Start()
    $ps = [powershell]::Create()
    [void]$ps.AddScript({
        param($listener, $code, $body)
        while ($true) {
            try { $c = $listener.AcceptTcpClient() } catch { break }
            try {
                $s = $c.GetStream()
                $buf = New-Object byte[] 4096
                $req = ''
                while ($req -notmatch "`r`n`r`n") {
                    $n = $s.Read($buf, 0, $buf.Length)
                    if ($n -le 0) { break }
                    $req += [System.Text.Encoding]::ASCII.GetString($buf, 0, $n)
                }
                $b = [System.Text.Encoding]::UTF8.GetBytes($body)
                $head = "HTTP/1.1 $code X`r`nContent-Type: application/json`r`nContent-Length: $($b.Length)`r`nConnection: close`r`n`r`n"
                $h = [System.Text.Encoding]::ASCII.GetBytes($head)
                $s.Write($h, 0, $h.Length); $s.Write($b, 0, $b.Length); $s.Flush()
            } catch { } finally { $c.Close() }
        }
    }).AddArgument($listener).AddArgument($Code).AddArgument($Body)
    $handle = $ps.BeginInvoke()
    return @{ Listener = $listener; PS = $ps; Handle = $handle }
}

function Stop-FakeServer($Server) {
    $Server.Listener.Stop()
    try { [void]$Server.PS.EndInvoke($Server.Handle) } catch { }
    $Server.PS.Dispose()
}

# --- fixtures -----------------------------------------------------------------

# Path from a base and a backslash-separated relative path (backslash is not a separator on Linux).
function Get-SubPath([string]$Base, [string]$Rel) { [System.IO.Path]::Combine([string[]](@($Base) + ($Rel -split '\\'))) }
function RootPath([string]$Rel) { Get-SubPath $script:Root $Rel }

# Fresh fake repository at $script:Root that passes every preflight check.
function New-Tree {
    $script:Root = Join-Path $Tmp ("repo-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
    foreach ($d in 'scripts', 'backend\venv\Scripts', 'shield_models\exported\phase2', 'frontend\node_modules', 'models_cache\faster-whisper\base.en') {
        New-Item -ItemType Directory -Force -Path (RootPath $d) | Out-Null
    }
    Copy-Item -LiteralPath (Get-SubPath $Repo 'scripts\shield.ps1') -Destination (RootPath 'scripts')
    Set-Content -LiteralPath (RootPath 'models_cache\faster-whisper\base.en\model.bin') -Value 'ct2'
    Set-Content -LiteralPath (RootPath 'backend\venv\Scripts\python.exe') -Value 'stub'
    Set-Content -LiteralPath (RootPath 'backend\venv\Scripts\uvicorn.exe') -Value 'stub'
    Set-Content -LiteralPath (RootPath 'shield_models\exported\ser_model_int8.onnx') -Value 'ONNX weights'
    Set-Content -LiteralPath (RootPath 'shield_models\exported\phase2\toxicity_model_int8.onnx') -Value 'ONNX weights'
    Set-Content -LiteralPath (RootPath 'backend\.env') -Value @("DEBUG=false", "JWT_SECRET_KEY=$SecretJwt", "AUTH_SECRET_TOKEN=`"$SecretAuth`"")
    Set-Content -LiteralPath (RootPath 'frontend\.env.example') -Value 'VITE_API_BASE_URL=http://localhost:8000'
    Copy-Item -LiteralPath (RootPath 'frontend\.env.example') -Destination (RootPath 'frontend\.env')
    $script:StateDir = RootPath '.shield-run'
}

function Set-File([string]$Rel, [string[]]$Lines) { Set-Content -LiteralPath (RootPath $Rel) -Value $Lines }

# Run the fixture's shield.ps1 in a child process; sets $script:Out (stdout+stderr) and $script:Code.
function Invoke-Shield([string[]]$ArgList, [hashtable]$Env = @{}) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PsExe
    $all = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', (RootPath 'scripts\shield.ps1')) + $ArgList
    $psi.Arguments = ($all | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.EnvironmentVariables['SHIELD_STATE_DIR'] = $script:StateDir
    $psi.EnvironmentVariables['PSModulePath'] = $StubModules + [System.IO.Path]::PathSeparator + $env:PSModulePath
    $psi.EnvironmentVariables['PATH'] = $StubBin + [System.IO.Path]::PathSeparator + $env:PATH
    $psi.EnvironmentVariables['FAKE_VBCABLE'] = 'installed'
    foreach ($k in $Env.Keys) { $psi.EnvironmentVariables[$k] = $Env[$k] }
    $p = [System.Diagnostics.Process]::Start($psi)
    $errTask = $p.StandardError.ReadToEndAsync()
    $stdout = $p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    $script:Out = $stdout + $errTask.Result
    $script:Code = $p.ExitCode
}

function Check([string]$Name, [bool]$Ok) {
    if ($Ok) { $script:Pass++ } else {
        $script:Fail++
        Write-Host "FAIL: $Name"
        ($script:Out -split "`n") | ForEach-Object { Write-Host "    | $_" }
    }
}
function Has([string]$s) { return $script:Out.Contains($s) }
function NoSecret { return -not (Has $SecretJwt) -and -not (Has $SecretAuth) }

try {
    # Ports with nothing listening, so a backend already running on 8000 cannot interfere.
    $P1 = Get-FreePort
    $P2 = Get-FreePort

    # --- argument parsing ---------------------------------------------------------

    New-Tree
    Invoke-Shield @('-Help');                       Check 'help exits 0' ($Code -eq 0)
    Check 'help lists commands'                     (Has 'shield.ps1 call')
    Invoke-Shield @();                              Check 'no command -> 2' ($Code -eq 2)
    Check 'no command says so'                      (Has 'missing command')
    Invoke-Shield @('launch');                      Check 'unknown command -> 2' ($Code -eq 2)
    Invoke-Shield @('solo', 'call');                Check 'two commands -> 2' ($Code -eq 2)
    Check 'two commands explained'                  (Has 'only one command allowed')
    Invoke-Shield @('solo', '-Port', 'abc');        Check '-Port abc -> 2' ($Code -eq 2)
    Invoke-Shield @('solo', '-Port', '70000');      Check '-Port 70000 -> 2' ($Code -eq 2)
    Invoke-Shield @('stop', '-NoApp');              Check '-NoApp with stop -> 2' ($Code -eq 2)

    # --- solo -DryRun -------------------------------------------------------------

    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'solo dry-run exits 0'                    ($Code -eq 0)
    Check 'solo: preflight passes'                  (Has '[ok] backend\.env secrets set (not shown)')
    Check 'solo: backend offline'                   (Has "`$env:HF_HUB_OFFLINE='1'")
    Check 'solo: uvicorn command'                   (Has "venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port $P1")
    Check 'solo: waits for ready'                   (Has "127.0.0.1:$P1/health/ready")
    Check 'solo: launches app'                      (Has 'npm run tauri:dev')
    Check 'solo: app uses backend port'             (Has "VITE_API_BASE_URL='http://localhost:$P1'")
    Check 'solo: no VB-Cable check'                 (-not (Has 'VB-Cable'))
    Check 'solo: calibrate hint'                    (Has 'Calibrate microphone')
    Check 'solo: secrets never printed'             (NoSecret)
    Check 'solo: nothing started'                   (-not (Test-Path -LiteralPath $StateDir))

    Invoke-Shield @('solo', '-DryRun', '-Port', "$P2", '-NoApp')
    Check '-NoApp exits 0'                          ($Code -eq 0)
    Check '-Port reaches uvicorn'                   (Has "--port $P2")
    Check '-NoApp skips the app'                    (-not (Has 'VITE_API_BASE_URL='))

    # --- call -DryRun -------------------------------------------------------------

    Invoke-Shield @('call', '-DryRun', '-Port', "$P1")
    Check 'call dry-run exits 0'                    ($Code -eq 0)
    Check 'call: VB-Cable found'                    (Has '[ok] VB-Cable: CABLE Input (VB-Audio Virtual Cable)')
    Check 'call: starts backend'                    (Has 'uvicorn app.main:app')
    Check 'call: output = CABLE Input'              (Has 'Intercepted Audio Output > "CABLE Input')
    Check 'call: mic = CABLE Output'                (Has 'microphone = "CABLE Output')
    Check 'call: listen hint'                       (Has 'Listen to this device')

    Invoke-Shield @('call', '-DryRun', '-Port', "$P1") @{ FAKE_VBCABLE = 'none' }
    Check 'call without VB-Cable -> 1'              ($Code -eq 1)
    Check 'VB-Cable download page shown'            (Has 'https://vb-audio.com/Cable/')
    Check 'missing VB-Cable starts nothing'         (-not (Has 'uvicorn'))

    # --- preflight failures -------------------------------------------------------

    New-Tree; Remove-Item -Recurse -Force (RootPath 'backend\venv')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no venv -> 1'                            ($Code -eq 1)
    Check 'no venv hint'                            (Has 'backend\venv missing')

    New-Tree; Remove-Item -Force (RootPath 'backend\venv\Scripts\uvicorn.exe')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no uvicorn -> 1'                         ($Code -eq 1)
    Check 'no uvicorn hint'                         (Has 'pip install -r requirements.txt')

    New-Tree; Set-File 'shield_models\exported\phase2\toxicity_model_int8.onnx' @('version https://git-lfs.github.com/spec/v1', 'oid sha256:abc', 'size 1')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'LFS pointer -> 1'                        ($Code -eq 1)
    Check 'LFS pointer named'                       (Has 'toxicity_model_int8.onnx')
    Check 'LFS hint'                                (Has 'git lfs pull')

    New-Tree; Get-ChildItem -Recurse -Filter '*.onnx' (RootPath 'shield_models') | Remove-Item -Force
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no models -> 1'                          ($Code -eq 1)

    New-Tree
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'base.en cached: no ASR warning'          (-not (Has 'not cached'))
    Remove-Item -Recurse -Force (RootPath 'models_cache\faster-whisper\base.en')
    New-Item -ItemType Directory -Force -Path (RootPath 'models_cache\faster-whisper\tiny.en') | Out-Null
    Set-File 'models_cache\faster-whisper\tiny.en\model.bin' @('ct2')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'base.en missing: still starts'           ($Code -eq 0)
    Check 'base.en missing: warned'                 (Has 'faster-whisper base.en not cached')
    Check 'base.en missing: tiny.en hint'           (Has "FASTER_WHISPER_MODEL='tiny.en'")
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1") @{ FASTER_WHISPER_MODEL = 'tiny.en' }
    Check 'tiny.en override: no warning'            (-not (Has 'not cached'))

    New-Tree; Remove-Item -Force (RootPath 'backend\.env')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no backend\.env -> 1'                    ($Code -eq 1)
    Check 'no backend\.env hint'                    (Has 'copy backend\.env.example backend\.env')

    New-Tree; Set-File 'backend\.env' @('JWT_SECRET_KEY=shield_jwt_secret_key_change_in_production', "AUTH_SECRET_TOKEN=$SecretAuth")
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'default JWT -> 1'                        ($Code -eq 1)
    Check 'default JWT named'                       (Has 'JWT_SECRET_KEY is empty, the built-in default')
    Check 'default JWT: secrets hidden'             (NoSecret)
    Check 'default JWT: default hidden'             (-not (Has 'shield_jwt_secret_key_change_in_production'))

    New-Tree; Set-File 'backend\.env' @('JWT_SECRET_KEY=short', "AUTH_SECRET_TOKEN=$SecretAuth")
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'short JWT -> 1'                          ($Code -eq 1)

    New-Tree; Set-File 'backend\.env' @("JWT_SECRET_KEY='$SecretJwt'", 'AUTH_SECRET_TOKEN=shield_secret')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'default AUTH -> 1'                       ($Code -eq 1)
    Check 'default AUTH: secrets hidden'            (NoSecret)

    New-Tree; Remove-Item -Force (RootPath 'frontend\.env')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no frontend\.env still ok'               ($Code -eq 0)
    Check 'frontend\.env from example'              (Has '+ Copy-Item')
    Check 'dry-run creates no .env'                 (-not (Test-Path -LiteralPath (RootPath 'frontend\.env')))

    New-Tree; Remove-Item -Recurse -Force (RootPath 'frontend\node_modules')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1")
    Check 'no node_modules -> 1'                    ($Code -eq 1)
    Check 'node_modules hint'                       (Has 'npm ci')
    Invoke-Shield @('solo', '-DryRun', '-Port', "$P1", '-NoApp')
    Check '-NoApp ignores frontend'                 ($Code -eq 0)

    # --- backend already on the port ------------------------------------------------

    New-Tree
    $health = '{"status":"ok","pipeline":{"mode":"real","ready":true,"models":{"ser":{"loaded":true,"implementation":"onnx-int8","mock":false},"toxicity":{"loaded":false,"implementation":"unavailable","error":"missing weights"}}}}'
    $srv = Start-FakeServer $P1 200 $health
    try {
        Invoke-Shield @('solo', '-DryRun', '-NoApp', '-Port', "$P1")
        Check 'foreign shield backend reused'       ($Code -eq 0)
        Check 'reuse is explained'                  (Has "not started by shield.ps1 is already on port $P1")
        Check 'reuse starts no uvicorn'             (-not (Has 'uvicorn app.main:app'))

        Invoke-Shield @('status', '-Port', "$P1")
        Check 'status with backend exits 0'         ($Code -eq 0)
        Check 'status: models listed'               (Has 'ser        loaded: onnx-int8')
        Check 'status: model error shown'           (Has 'toxicity   NOT loaded: unavailable - missing weights')
    } finally { Stop-FakeServer $srv }

    $srv = Start-FakeServer $P2 404 '<html>hello</html>'
    try {
        Invoke-Shield @('solo', '-DryRun', '-NoApp', '-Port', "$P2")
        Check 'other service on port -> 1'          ($Code -eq 1)
        Check 'other service explained'             (Has 'not the S.H.I.E.L.D. backend')
    } finally { Stop-FakeServer $srv }

    # --- stop / status ------------------------------------------------------------

    New-Tree
    Invoke-Shield @('stop', '-DryRun')
    Check 'stop with nothing -> 0'                  ($Code -eq 0)
    Check 'stop says nothing to stop'               (Has 'Nothing to stop')

    # A recorded PID whose start time does not match must never be killed.
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
    Set-Content -LiteralPath (Join-Path $StateDir 'backend.pid') -Value "$PID 1"
    Invoke-Shield @('stop', '-DryRun')
    Check 'stale PID not killed'                    (-not (Has 'taskkill'))

    New-Tree
    Invoke-Shield @('status', '-Port', "$P1")
    Check 'status exits 0'                          ($Code -eq 0)
    Check 'status: backend down'                    (Has 'not running')
    Check 'status: VB-Cable shown'                  (Has '== VB-Cable: installed')
    Invoke-Shield @('status', '-Port', "$P1") @{ FAKE_VBCABLE = 'none' }
    Check 'status: VB-Cable missing'                (Has '== VB-Cable: NOT installed')

    # --- file hygiene -------------------------------------------------------------

    $bytes = [System.IO.File]::ReadAllBytes((Get-SubPath $Repo 'scripts\shield.ps1'))
    Check 'shield.ps1 is pure ASCII (5.1 reads BOM-less files as ANSI)' (-not ($bytes | Where-Object { $_ -gt 127 }))
} finally {
    Remove-Item -Recurse -Force -LiteralPath $Tmp -ErrorAction SilentlyContinue
}

Write-Host "shield.ps1 tests: $script:Pass passed, $script:Fail failed"
if ($script:Fail) { exit 1 }
exit 0
