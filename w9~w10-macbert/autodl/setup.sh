#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import sys,torch; assert sys.version_info >= (3,11), "Choose Python >=3.11 image"; assert tuple(map(int,torch.__version__.split("+")[0].split(".")[:2])) >= (2,6), "Choose PyTorch >=2.6 image"; print("Keep existing CUDA torch:",torch.__version__)'
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python runner.py doctor
python runner.py verify
