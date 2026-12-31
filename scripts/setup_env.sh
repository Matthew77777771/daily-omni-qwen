#!/usr/bin/env bash
# Creates .venv-qwen in the project root and installs everything needed.
# Works on Linux and on Windows (Git Bash).
set -euo pipefail

cd "$(dirname "$0")/.."
VENV=.venv-qwen

# Pick a Python that PyTorch (cu124) and transformers 4.52 support: 3.10-3.12.
PYTHON=""
for cand in python3.12 python3.11 python3.10 "py -3.12" "py -3.11" "py -3.10" python3 python; do
  if $cand -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)' >/dev/null 2>&1; then
    PYTHON="$cand"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "ERROR: need Python 3.10, 3.11 or 3.12 (found none). Install one and re-run." >&2
  exit 1
fi
echo "Using $($PYTHON --version) ($PYTHON)"

if [ ! -d "$VENV" ]; then
  $PYTHON -m venv "$VENV"
fi

# venv layout differs: bin/ on Linux/macOS, Scripts/ on Windows.
if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  source "$VENV/Scripts/activate"
fi

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# librosa 1.0 dropped audioread, which qwen-omni-utils imports and passes to librosa.load.
python -m pip install transformers==4.52.3 accelerate librosa==0.11.0 "qwen-omni-utils[decord]" tqdm datasets zstandard
# autoawq is source-only and pins torch==2.3.1, which would downgrade torch.
# Build it against the torch installed above and don't let it touch dependencies.
python -m pip install --no-deps --no-build-isolation autoawq

python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
echo "Setup complete."
