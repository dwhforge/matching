#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${DECISION_PYTHON:-python3}
# snapshot_download is incremental and keeps the resolved revision in the HF cache.
"$py" - <<'PY'
from huggingface_hub import snapshot_download
import os
snapshot_download('besktech/ru-jev',revision=os.getenv('RUJEV_REVISION','main'),local_dir=os.getenv('RUJEV_DIR','models/ru-jev'),allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
PY
