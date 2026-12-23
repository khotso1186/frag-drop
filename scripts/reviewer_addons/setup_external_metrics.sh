#!/usr/bin/env bash
set -euo pipefail

# Run from the LADBC project root, e.g. /content/drive/MyDrive/ladbc.
# Each learned metric gets its own virtual environment so its dependencies do
# NOT change the LADBC/Transformers environment.

ROOT="$(pwd)"
mkdir -p external

# ---------------- XCOMET ----------------
if [ ! -d external/venv_xcomet ]; then
  python -m venv external/venv_xcomet
fi
external/venv_xcomet/bin/python -m pip install --upgrade pip
external/venv_xcomet/bin/python -m pip install "unbabel-comet>=2.2.0" "pandas>=2.0"

# ---------------- MetricX ----------------
if [ ! -d external/metricx/.git ]; then
  git clone https://github.com/google-research/metricx.git external/metricx
fi
if [ ! -d external/venv_metricx ]; then
  python -m venv external/venv_metricx
fi
external/venv_metricx/bin/python -m pip install --upgrade pip
external/venv_metricx/bin/python -m pip install -r external/metricx/requirements.txt
external/venv_metricx/bin/python -m pip install "pandas>=2.0"

# ---------------- GEMBA ----------------
if [ ! -d external/GEMBA/.git ]; then
  git clone https://github.com/MicrosoftTranslator/GEMBA.git external/GEMBA
fi
if [ ! -d external/venv_gemba ]; then
  python -m venv external/venv_gemba
fi
external/venv_gemba/bin/python -m pip install --upgrade pip
external/venv_gemba/bin/python -m pip install -e external/GEMBA "pandas>=2.0"

echo "Metric environments created without modifying the LADBC Python environment."
echo "XCOMET Python : $ROOT/external/venv_xcomet/bin/python"
echo "MetricX Python: $ROOT/external/venv_metricx/bin/python"
echo "GEMBA Python  : $ROOT/external/venv_gemba/bin/python"
echo "XCOMET may require accepting the Hugging Face model license and HF login."
echo "GEMBA additionally requires OPENAI_API_KEY or Azure credentials."