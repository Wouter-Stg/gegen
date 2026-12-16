# Sets Gegen up exactly as its test matches were run: pinned Python packages, the web app, the football detector,
# and the automatic pitch mapper (PnLCalib + Gegen's amateur pitch model). Safe to run again; it skips what's done.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Torch = @("torch==2.14.1", "torchvision==0.29.1")
$PnlCommit = "42088864170f75ea02e76d20e9a9a1db59edb3e3"   # github.com/mguti97/PnLCalib, checked against the copy we use
$PnlRelease = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0"
$Weights = @{ "SV_kp" = "7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113";
              "SV_lines" = "d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455" }

function Say($m) { Write-Host "`n==> $m" -ForegroundColor White }
function Die($m) { Write-Host "Error: $m" -ForegroundColor Red; exit 1 }
function Have($c) { [bool](Get-Command $c -ErrorAction SilentlyContinue) }
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE) { Die "$($args -join ' ') failed" } }

Say "Checking tools"
if (-not (Have git)) { Die "git is missing (https://git-scm.com)" }
if (-not (Have npm)) { Die "Node.js 20+ is missing (https://nodejs.org)" }
$Py = ".venv\Scripts\python.exe"
if (Have uv) { $MakeVenv = { Run uv venv --python 3.12 .venv }; $Pip = { Run uv pip install --python $Py @args } }
elseif (Have py) { $MakeVenv = { Run py -3.12 -m venv .venv }; $Pip = { Run $Py -m pip install @args } }
else { Die "Python 3.12 is missing (https://www.python.org, or uv: https://docs.astral.sh/uv/)" }

Say "Python environment"
if (-not (Test-Path $Py)) { & $MakeVenv }
if ((Have nvidia-smi) -and (& { nvidia-smi *> $null; $LASTEXITCODE -eq 0 })) {
  # RTX 50-series (Blackwell, compute capability 10+) has no kernels in the CUDA 12.6 build the test matches ran on,
  # so it gets the CUDA 13.0 build of the same PyTorch. Older cards keep CUDA 12.6.
  $Cap = 0.0; $Driver = 0.0
  try {
    nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader 2>$null | ForEach-Object {
      $f = $_ -split ","; $Cap = [Math]::Max($Cap, [double]$f[0].Trim()); $Driver = [double](($f[1].Trim() -split "\.")[0])
    }
  } catch {}   # drivers too old to report compute_cap are also too old for a Blackwell card
  if ($Cap -ge 10) {
    Write-Host "NVIDIA GPU found (compute capability $Cap): installing PyTorch with CUDA 13.0"; $Index = "https://download.pytorch.org/whl/cu130"
    if ($Driver -lt 580) { Write-Host "Warning: CUDA 13.0 needs NVIDIA driver 580 or newer (you have $Driver). Update it from nvidia.com/drivers." -ForegroundColor Yellow }
  } else {
    Write-Host "NVIDIA GPU found: installing PyTorch with CUDA 12.6"; $Index = "https://download.pytorch.org/whl/cu126"
  }
} else {
  Write-Host "No NVIDIA GPU: installing CPU PyTorch (a full match will take hours)"; $Index = "https://download.pytorch.org/whl/cpu"
}
& $Pip @Torch --index-url $Index
& $Pip -r requirements.lock

Say "Web app"
Push-Location web; Run npm.cmd ci; Run npm.cmd run build; Pop-Location   # npm.ps1 breaks on passed-through args

Say "Football detector (137 MB)"
if (-not (Test-Path models\football\gegen-detector.pth)) {
  Run .venv\Scripts\hf.exe download fattymango/gegen-detector gegen-detector.pth --local-dir models/football }

Say "Pitch mapper: PnLCalib and its weights (800 MB)"
if (-not (Test-Path PnLCalib\.git)) { Run git init -q PnLCalib; Run git -C PnLCalib remote add origin https://github.com/mguti97/PnLCalib }
Run git -C PnLCalib fetch -q --depth 1 origin $PnlCommit
Run git -C PnLCalib checkout -q FETCH_HEAD
foreach ($name in $Weights.Keys) {
  $file = "PnLCalib\$name"; $sha = $Weights[$name]
  $ok = { (Test-Path $file) -and ((Get-FileHash $file -Algorithm SHA256).Hash.ToLower() -eq $sha) }
  if (-not (& $ok)) { Run curl.exe -fL --retry 3 -o $file "$PnlRelease/$name" }
  if (-not (& $ok)) { Die "$file doesn't match its checksum" }
}
if (-not (Test-Path models\pitch\gegen-pitch.pth)) {
  Run .venv\Scripts\hf.exe download fattymango/gegen-pitch gegen-pitch.pth --local-dir models/pitch }

Say "Checking the install"
$env:PYTHONPATH = "."; $env:PYTHONUTF8 = "1"
Run $Py -c "import gegen.run, gegen.api, gegen.process, gegen.autocalib as a; assert a.available(), 'PnLCalib not found'"
foreach ($t in Get-ChildItem tests\*.py) { & $Py $t.FullName | Out-Null; if ($LASTEXITCODE) { Die "self-check $($t.Name) failed" } }
Run $Py -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only; automatic pitch mapping needs a CUDA GPU)')"

Say "Done. Start Gegen with:  .venv\Scripts\python -m gegen.api   then open http://127.0.0.1:8000"
