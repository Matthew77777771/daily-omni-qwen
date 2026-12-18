#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.52.3 accelerate autoawq "qwen-omni-utils[decord]" tqdm