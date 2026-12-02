# The client program (the computer with the camera; no GPU needed). It checks what it needs and installs what is
# missing, then starts. The first run downloads a few hundred MB (needs internet); later runs start at once.
#
#   .\run_client.ps1 -Server 192.168.0.10 -Token abc123      (address and token are remembered afterwards)
#   .\run_client.ps1                                         (the program asks, or uses the remembered ones)
#   .\run_client.ps1 -Server 192.168.0.10 -Token abc123 -Check   (only test the connection to the server)
#   .\run_client.ps1 -SetupOnly                              (install / check, do not start)
#   .\run_client.ps1 -Reinstall                              (install the packages again)
#
# What is checked: Python 3.10-3.12 (installed with winget if there is none), a private environment .venv_client
# with the packages of requirements-client.txt and MediaPipe (the hand guide, required), ffmpeg and ffprobe
# (downloaded into .tools\ffmpeg when they are not on the PATH) and the MediaMTX receiver for the phone.
# Nothing is installed system-wide except Python itself, and no administrator rights are needed.
param([string]$Server = "", [string]$Token = "", [switch]$Check, [switch]$SetupOnly, [switch]$Reinstall)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # (Invoke-WebRequest is very slow with its progress bar in Windows PowerShell)
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch { }

$root = $PSScriptRoot
$repo = Split-Path $root -Parent
$venv = Join-Path $root ".venv_client"
$python = Join-Path $venv "Scripts\python.exe"
$requirements = Join-Path $root "requirements-client.txt"
$tools = Join-Path $root ".tools"

function Say([string]$text) { Write-Host "[client] $text" -ForegroundColor Cyan }
function Warn([string]$text) { Write-Host "[client] $text" -ForegroundColor Yellow }
function Stop-With([string]$text) { Write-Host "[client] ERROR: $text" -ForegroundColor Red; exit 1 }

# ---- the repository: the capture page uses streaming_test\pc (receiver, phone link) -----------------------------
if (-not (Test-Path (Join-Path $repo "streaming_test\pc\recorder_control.py"))) {
    Stop-With "The folder streaming_test\pc next to CalibFreeHands is missing. Copy the whole repository, not only CalibFreeHands."
}

# ---- Python 3.10 - 3.12 (3.13 is too new for the packages) -------------------------------------------------------
function Find-Python {
    foreach ($version in "3.12", "3.11", "3.10") {
        try {
            $exe = (& py "-$version" -c "import sys; print(sys.executable)" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $exe) { return ([string]$exe).Trim() }
        } catch { }
    }
    $candidates = @()
    foreach ($name in "python", "python3") {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) { $candidates += $command.Source }
    }
    foreach ($version in "312", "311", "310") {
        $candidates += (Join-Path $env:LOCALAPPDATA "Programs\Python\Python$version\python.exe")
        $candidates += (Join-Path $env:ProgramFiles "Python$version\python.exe")
    }
    foreach ($candidate in $candidates) {
        if (-not (Test-Path $candidate)) { continue }
        try {
            $version = (& $candidate -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null)
            if ($version -in "3.10", "3.11", "3.12") { return $candidate }
        } catch { }
    }
    return $null
}

if (-not (Test-Path $python) -or $Reinstall) {
    $found = Find-Python
    if (-not $found) {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if (-not $winget) {
            Stop-With "Python 3.10-3.12 was not found and winget is not available. Install Python 3.11 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this script again."
        }
        Say "Python 3.11 was not found: installing it with winget (for this user only) ..."
        & winget install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements
        $found = Find-Python
        if (-not $found) { Stop-With "Python was installed, but this window does not see it yet. Close this window and run the script again." }
    }
    if (-not (Test-Path $python)) {
        Say "Creating the private environment .venv_client with $found ..."
        & $found -m venv $venv
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $python)) { Stop-With "The environment could not be created." }
    }
}

# ---- packages -----------------------------------------------------------------------------------------------------
$stamp = Join-Path $venv ".requirements.sha256"
# (a change in either list installs again)
$wanted = (Get-FileHash $requirements -Algorithm SHA256).Hash + (Get-FileHash (Join-Path $root "requirements-client-guide.txt") -Algorithm SHA256).Hash
$have = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { "" }
# The hand guide (MediaPipe) is a requirement like the others: without it the capture page cannot guide the hand.
function Install-Guide {
    & $python -m pip install --disable-pip-version-check --quiet -r (Join-Path $root "requirements-client-guide.txt")
    if ($LASTEXITCODE -ne 0) { return $false }
    & $python -m pip install --disable-pip-version-check --quiet --no-deps "mediapipe==0.10.21"   # (see the .txt)
    return ($LASTEXITCODE -eq 0)
}
function Test-Python([string]$code) {   # (a failing import writes to stderr, which would stop the script as an error)
    $before = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $python -c $code 2>$null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $before
    return $ok
}
# (really creates the hand tracker, as the program does: an import alone does not show a missing runtime or model)
$guideProbe = "import mediapipe as mp; mp.solutions.hands.Hands(model_complexity=1).close()"
function Test-Guide { return (Test-Python $guideProbe) }
function Get-GuideError {   # the reason, as Python prints it (the last lines)
    $before = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $text = (& $python -c $guideProbe 2>&1 | Out-String).Trim()
    $ErrorActionPreference = $before
    return (($text -split "`r?`n" | Select-Object -Last 6) -join "`n")
}
$packageProbe = "import PySide6.QtWidgets, pyqtgraph, OpenGL, yaml, segno, cv2, numpy"
function Repair-Conflicts {
    # A plain "pip install mediapipe" (not --no-deps) adds opencv-contrib-python next to opencv-python and can pull a
    # numpy 2 that OpenCV 4.10 and MediaPipe 0.10 cannot use: two cv2 packages break each other. Put it right again.
    $freeze = @(& $python -m pip list --disable-pip-version-check --format=freeze)
    $extra = @($freeze | ForEach-Object { ($_ -split "==")[0] } |
              Where-Object { $_ -match "^opencv-(contrib-python|python-headless|contrib-python-headless)$" })
    $newNumpy = [bool]($freeze | Where-Object { $_ -match "^numpy==([2-9]|\d\d)\." })
    if (-not $extra.Count -and -not $newNumpy) { return $false }
    Say "Conflicting packages found ($((@($extra) + $(if ($newNumpy) { 'numpy 2' })) -join ', ')): putting the pinned versions back ..."
    if ($extra.Count) { & $python -m pip uninstall -y --disable-pip-version-check @extra | Out-Null }
    $pins = @(Get-Content $requirements | Where-Object { $_ -match "^(numpy|opencv-python)==" })
    & $python -m pip install --disable-pip-version-check --quiet --force-reinstall --no-deps @pins
    [void](Install-Guide)   # (the guide's own pins, e.g. protobuf)
    return $true
}
if ($Reinstall -or $have -ne $wanted) {
    Say "Installing the packages (a few hundred MB, only the first time) ..."
    # (an old pip/no wheel package builds some packages from source with a deprecated method, e.g. PyOpenGL: update first)
    & $python -m pip install --disable-pip-version-check --quiet --upgrade pip setuptools wheel
    & $python -m pip install --disable-pip-version-check --quiet -r $requirements
    if ($LASTEXITCODE -ne 0) { Stop-With "pip could not install the packages. Is there an internet connection? Run again to retry." }
    Say "Installing MediaPipe for the hand guide ..."
    if (-not (Install-Guide)) { Stop-With "MediaPipe (the hand guide) could not be installed. Is there an internet connection? Run again to retry." }
    Set-Content -Path $stamp -Value $wanted   # (only when everything was installed, so a failure is retried)
}
[void](Repair-Conflicts)   # (at every start: two cv2 packages may still import today, and break after the next update)
if (-not (Test-Python $packageProbe)) { Stop-With "A package is missing or broken. Run: .\run_client.ps1 -Reinstall" }
if (-not (Test-Guide)) {   # checked at every start: a missing or broken MediaPipe is repaired, never skipped
    $reason = Get-GuideError
    if ($reason -match "DLL load failed|VCRUNTIME|MSVCP|msvcp140|vcruntime140") {
        # the usual one on a computer that never had a program using the Microsoft Visual C++ runtime
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            Say "MediaPipe needs the Microsoft Visual C++ runtime: installing it with winget (Windows may ask for permission) ..."
            & winget install -e --id Microsoft.VCRedist.2015+.x64 --silent --accept-package-agreements --accept-source-agreements
        }
    } else {
        Say "MediaPipe (the hand guide) is missing or broken: installing it again ..."
        if (Install-Guide) { & $python -m pip install --disable-pip-version-check --quiet --force-reinstall --no-deps "mediapipe==0.10.21" }   # (a damaged copy counts as installed for pip)
    }
    if (-not (Test-Guide)) {
        Write-Host "[client] MediaPipe says:`n$(Get-GuideError)" -ForegroundColor Yellow
        Stop-With "MediaPipe (the hand guide) does not work on this computer. Send the lines above (or install https://aka.ms/vs/17/release/vc_redist.x64.exe and run again)."
    }
}

# ---- OpenGL: the 3D result viewer needs it (capture, guide and processing do not) ---------------------------------
# Only checked and explained: a graphics driver is installed system-wide (administrator, restart), so not behind your back.
$glProbe = "from PySide6.QtGui import QGuiApplication,QOpenGLContext,QOffscreenSurface; a=QGuiApplication([]); c=QOpenGLContext(); ok=c.create(); s=QOffscreenSurface(); s.create(); cur=bool(ok and c.makeCurrent(s)); v=tuple(c.format().version()) if ok else (0,0); print('%d.%d' % v); raise SystemExit(0 if cur and v>=(2,1) else 1)"
function Test-OpenGL {
    $before = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $version = (& $python -c $glProbe 2>$null | Select-Object -Last 1)
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $before
    return @{ Ok = $ok; Version = $version }
}
$gl = Test-OpenGL
$adapters = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
if ($gl.Ok) {
    Say "OpenGL $($gl.Version): the 3D result viewer can run."
} else {
    Warn "OpenGL does not work on this computer (version found: $($gl.Version)): the 3D result viewer will not open."
    Warn "Capture, the hand guide and the processing on the server do not need it; the results (.cfh) can be viewed on another computer."
    foreach ($adapter in $adapters) {
        $date = if ($adapter.DriverDate) { $adapter.DriverDate.ToString("yyyy-MM-dd") } else { "?" }
        Warn "  graphics: $($adapter.Name) | driver $($adapter.DriverVersion) | dated $date"
    }
    if ($env:SESSIONNAME -like "RDP*") { Warn "  This is a Remote Desktop session: OpenGL is not available there. Work at the computer itself." }
    if ($adapters | Where-Object { $_.Name -match "Basic Display|Basic Render|Remote Display" }) {
        Warn "  Only the basic Windows display driver is installed: install the maker's graphics driver."
    }
    $names = ($adapters | ForEach-Object { $_.Name }) -join " "
    if ($names -match "NVIDIA") { Warn "  Driver: https://www.nvidia.com/Download/index.aspx" }
    if ($names -match "Intel")  { Warn "  Driver: https://www.intel.com/content/www/us/en/support/detect.html" }
    if ($names -match "AMD|Radeon") { Warn "  Driver: https://www.amd.com/en/support" }
    Warn "  (Installing a driver needs administrator rights and a restart; on a school computer ask the administrator.)"
}

# ---- ffmpeg and ffprobe (live picture, PC camera, checking the recordings) ----------------------------------------
$ffmpegBin = Join-Path $tools "ffmpeg\bin"
if (Test-Path $ffmpegBin) { $env:PATH = "$ffmpegBin;$env:PATH" }
if (-not ((Get-Command ffmpeg -ErrorAction SilentlyContinue) -and (Get-Command ffprobe -ErrorAction SilentlyContinue))) {
    Say "ffmpeg was not found: downloading it into .tools\ffmpeg (about 120 MB) ..."
    $zip = Join-Path $env:TEMP "cfh-ffmpeg.zip"
    try {
        $url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue   # (Windows 10 1803+; shows a progress bar and speed)
        if ($curl) {
            # gives up when the speed stays under 1 KB/s for 30 s, so a blocked network does not hang for ever
            & $curl.Source -L --fail --progress-bar --connect-timeout 20 --speed-limit 1024 --speed-time 30 -o $zip $url
            if ($LASTEXITCODE -ne 0) { throw "download failed (curl exit code $LASTEXITCODE): is gyan.dev blocked on this network?" }
        } else {
            Say "(no progress is shown with this download method; it can take several minutes)"
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        }
        Say "Unpacking ffmpeg and ffprobe ..."
        # Only the two programs are taken out of the archive (Expand-Archive unpacks all ~250 MB and is very slow).
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        if (Test-Path (Join-Path $tools "ffmpeg")) { Remove-Item (Join-Path $tools "ffmpeg") -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $ffmpegBin | Out-Null
        $archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
        try {
            foreach ($entry in $archive.Entries) {
                if ($entry.FullName -match "/bin/(ffmpeg|ffprobe)\.exe$") {
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $ffmpegBin $entry.Name), $true)
                }
            }
        } finally { $archive.Dispose() }
        if (-not ((Test-Path (Join-Path $ffmpegBin "ffmpeg.exe")) -and (Test-Path (Join-Path $ffmpegBin "ffprobe.exe")))) { throw "ffmpeg.exe / ffprobe.exe are not in the download" }
        $env:PATH = "$ffmpegBin;$env:PATH"
        Say "ffmpeg is ready."
    } catch {
        Warn "ffmpeg could not be downloaded ($($_.Exception.Message)). Install it (winget install Gyan.FFmpeg) and run again. Without it the live picture and the recording do not work."
    } finally {
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
    }
}

# ---- the phone receiver (MediaMTX): downloaded once, the program would do it on its first start otherwise -----------
$mediamtx = Join-Path $repo "streaming_test\pc\mediamtx.exe"
if (-not (Test-Path $mediamtx)) {
    Say "Downloading the phone receiver (MediaMTX) ..."
    & $python -c "import sys, pathlib; pc = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(pc)); import run_pc; run_pc.ensure_mediamtx(run_pc.load_config(pc / 'run_config.yaml'))" (Join-Path $repo "streaming_test\pc")
    if ($LASTEXITCODE -ne 0) { Warn "The phone receiver could not be downloaded. The PC camera works without it; the phone needs it (internet once)." }
}

if ($SetupOnly) { Say "Everything is ready."; exit 0 }

# ---- start --------------------------------------------------------------------------------------------------------
$env:PYTHONPATH = Join-Path $root "src"
$arguments = @("-m", "calibfreehands.client")
if ($Server) { $arguments += @("--server", $Server) }
if ($Token) { $arguments += @("--token", $Token) }
if ($Check) { $arguments += "--check" }
& $python @arguments
exit $LASTEXITCODE
