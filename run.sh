#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

# Include pip-installed NVIDIA cuDNN/cuBLAS libs so faster-whisper/ctranslate2 can use CUDA.
NVIDIA_LIBS="$(python3 -c '
import pathlib, site
paths = []
for sp in site.getsitepackages() + [site.getusersitepackages()]:
    root = pathlib.Path(sp) / "nvidia"
    if root.is_dir():
        paths.extend(str(p) for p in sorted(root.glob("*/lib")))
print(":".join(paths))
' 2>&1 | tail -n 1 || true)"
if [[ -n "$NVIDIA_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

echo "Starting WaveCut at http://${HOST}:${PORT}"
exec python3 -m uvicorn app.main:app --host "$HOST" --port "$PORT"
