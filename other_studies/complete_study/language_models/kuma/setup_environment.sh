#!/bin/bash
# On the Kuma login node, once: the Python environment and the model weights at the fixed revisions
# of kuma/model_revisions.json. Usage: bash kuma/setup_environment.sh   (from WORK_DIR). Llama 3.2 needs a
# Hugging Face login first (hf auth login), done by the user with a token of an account that accepted its licence.
set -eo pipefail  # no -u: the module system reads unset variables
source "$(dirname "$0")/kuma_settings.sh"
module load gcc python
python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$(dirname "$0")/requirements_kuma.txt"
export HF_HOME
python - "$(dirname "$0")/model_revisions.json" <<'PYTHON'
import json, sys
from huggingface_hub import snapshot_download
for name, revision in json.load(open(sys.argv[1])).items():
    print(name, snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
PYTHON
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
