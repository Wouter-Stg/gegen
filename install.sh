#!/usr/bin/env bash
# Sets Gegen up exactly as its test matches were run: pinned Python packages, the web app, the football detector,
# and the automatic pitch mapper (PnLCalib + Gegen's amateur pitch model). Safe to run again; it skips what's done.
# Usage: ./install.sh        (Windows: install.ps1)
set -euo pipefail
cd "$(dirname "$0")"

TORCH="torch==2.14.1 torchvision==0.29.1"
PNL_COMMIT=42088864170f75ea02e76d20e9a9a1db59edb3e3   # github.com/mguti97/PnLCalib, checked against the copy we use
PNL_RELEASE=https://github.com/mguti97/PnLCalib/releases/download/v1.0.0
SV_KP_SHA=7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113
SV_LINES_SHA=d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31mError: %s\033[0m\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
sha_ok() { [ -f "$1" ] && [ "$( (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d" " -f1)" = "$2" ]; }

say "Checking tools"
have git || die "git is missing"
have npm || die "Node.js 20+ is missing (https://nodejs.org)"
have curl || die "curl is missing"
if have uv; then PY=(uv venv --python 3.12 .venv); PIP=(uv pip install --python .venv/bin/python)
elif have python3.12; then PY=(python3.12 -m venv .venv); PIP=(.venv/bin/python -m pip install)
else die "Python 3.12 is missing (or install uv: https://docs.astral.sh/uv/)"; fi

say "Python environment"
[ -x .venv/bin/python ] || "${PY[@]}"
if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
  # RTX 50-series (Blackwell, compute capability 10+) has no kernels in the CUDA 12.6 build the test matches ran on,
  # so it gets the CUDA 13.0 build of the same PyTorch. Older cards keep CUDA 12.6.
  CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | cut -d. -f1 | sort -n | tail -1 || true)
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)
  if [[ $CAP =~ ^[0-9]+$ ]] && (( CAP >= 10 )); then
    echo "NVIDIA GPU found (compute capability $CAP): installing PyTorch with CUDA 13.0"; INDEX=https://download.pytorch.org/whl/cu130
    [[ $DRIVER =~ ^[0-9]+$ ]] && (( DRIVER >= 580 )) ||
      printf '\033[33mWarning: CUDA 13.0 needs NVIDIA driver 580 or newer (you have %s). Update it from nvidia.com/drivers.\033[0m\n' "${DRIVER:-unknown}"
  else
    echo "NVIDIA GPU found: installing PyTorch with CUDA 12.6"; INDEX=https://download.pytorch.org/whl/cu126
  fi
elif [ "$(uname)" = Linux ]; then
  echo "No NVIDIA GPU: installing CPU PyTorch (a full match will take hours)"; INDEX=https://download.pytorch.org/whl/cpu
else INDEX=""; fi
# shellcheck disable=SC2086
"${PIP[@]}" $TORCH ${INDEX:+--index-url $INDEX}
"${PIP[@]}" -r requirements.lock

say "Web app"
(cd web && npm ci && npm run build)

say "Football detector (137 MB)"
[ -f models/football/gegen-detector.pth ] ||
  .venv/bin/hf download fattymango/gegen-detector gegen-detector.pth --local-dir models/football

say "Pitch mapper: PnLCalib and its weights (800 MB)"
if [ ! -d PnLCalib/.git ]; then
  git init -q PnLCalib && git -C PnLCalib remote add origin https://github.com/mguti97/PnLCalib
fi
git -C PnLCalib fetch -q --depth 1 origin "$PNL_COMMIT" && git -C PnLCalib checkout -q FETCH_HEAD
fetch() {   # url, file, sha256
  sha_ok "$2" "$3" || curl -fL --retry 3 -o "$2" "$1"
  sha_ok "$2" "$3" || die "$2 doesn't match its checksum"
}
fetch "$PNL_RELEASE/SV_kp" PnLCalib/SV_kp "$SV_KP_SHA"
fetch "$PNL_RELEASE/SV_lines" PnLCalib/SV_lines "$SV_LINES_SHA"
[ -f models/pitch/gegen-pitch.pth ] ||
  .venv/bin/hf download fattymango/gegen-pitch gegen-pitch.pth --local-dir models/pitch

say "Checking the install"
PYTHONPATH=. .venv/bin/python -c "import gegen.run, gegen.api, gegen.process, gegen.autocalib as a; assert a.available(), 'PnLCalib not found'"
for t in tests/*.py; do PYTHONPATH=. .venv/bin/python "$t" >/dev/null || die "self-check $t failed"; done
.venv/bin/python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only; automatic pitch mapping needs a CUDA GPU)')"

say "Done. Start Gegen with:  .venv/bin/python -m gegen.api   then open http://127.0.0.1:8000"
