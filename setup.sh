#!/usr/bin/env bash
set -euo pipefail

module load conda
conda create -n hedging python=3.10 -y
conda activate hedging
pip install -r requirements.txt
