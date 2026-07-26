#!/usr/bin/env bash
# Install everything needed to run the gesture-detection POC.
#
#   ./scripts/setup.sh            # system libs (if root) + python deps + models
#   ./scripts/setup.sh --no-apt   # skip the system library step
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_APT=0
[[ "${1:-}" == "--no-apt" ]] && SKIP_APT=1

# MediaPipe's native library links against GLES/EGL even for CPU-only inference.
# On slim Debian/Ubuntu images these are absent and `create_from_options` fails
# with "libGLESv2.so.2: cannot open shared object file".
if [[ "$SKIP_APT" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  if [[ "$(id -u)" -eq 0 ]]; then
    echo "==> installing GLES/EGL runtime libraries"
    apt-get update -qq || true
    apt-get install -y -qq libgles2 libegl1
  else
    echo "==> skipping apt (not root); if MediaPipe fails to load, run:"
    echo "    sudo apt-get install -y libgles2 libegl1"
  fi
fi

echo "==> installing python dependencies"
python3 -m pip install --quiet -r "$ROOT/requirements.txt"
python3 -m pip install --quiet -e "$ROOT"

echo "==> downloading MediaPipe model bundles"
python3 -m avfeed.models --download

echo
echo "Setup complete. Try:"
echo "  avfeed demo --out out/demo          # synthetic sequence, no video needed"
echo "  avfeed analyze path/to/talk.mp4 --out out/talk"
