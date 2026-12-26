#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="$ROOT/.conda"
DIST="$ROOT/dist"
TARGET="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
OUT="$DIST/$TARGET"
# --tone-analyzer-only skips Torch, Demucs and the other two tools.
ONLY_TONE=0
[ "${1:-}" = "--tone-analyzer-only" ] && ONLY_TONE=1

find_conda() {
  for candidate in "${CONDA_EXE:-}" "$(command -v micromamba || true)" "$(command -v conda || true)"; do
    if [ -n "${candidate:-}" ] && [ -x "$candidate" ]; then printf '%s\n' "$candidate"; return; fi
  done
  printf 'Conda or micromamba is required to build the runtime.\n' >&2
  exit 1
}

CONDA_BIN="$(find_conda)"
if [[ "$CONDA_BIN" == *micromamba ]]; then
  [ -x "$PREFIX/bin/python" ] || "$CONDA_BIN" create -y -p "$PREFIX" python=3.11 pip ffmpeg -c conda-forge
  RUN=("$CONDA_BIN" run -p "$PREFIX")
else
  [ -x "$PREFIX/bin/python" ] || "$CONDA_BIN" create -y -p "$PREFIX" python=3.11 pip ffmpeg -c conda-forge
  RUN=("$CONDA_BIN" run -p "$PREFIX" --no-capture-output)
fi

"${RUN[@]}" python -m pip install --upgrade pip
if [ "$ONLY_TONE" = 1 ]; then
  grep -E '^(pyinstaller|soundfile|numpy)' "$ROOT/requirements.txt" > "$ROOT/.conda/tone-requirements.txt"
  "${RUN[@]}" python -m pip install -r "$ROOT/.conda/tone-requirements.txt"
else
  "${RUN[@]}" python -m pip install -r "$ROOT/requirements.txt"
fi
mkdir -p "$OUT" "$ROOT/.build"

build_tool() {
  local source="$1" name="$2"
  "${RUN[@]}" pyinstaller --noconfirm --onefile --clean \
    --hidden-import backports.tarfile --collect-data demucs \
    --collect-all imageio_ffmpeg --collect-binaries torchcodec \
    --name "$name" --distpath "$OUT" --workpath "$ROOT/.build/$name/work" \
    --specpath "$ROOT/.build/$name/spec" "$ROOT/runtime/$source"
}

if [ "$ONLY_TONE" = 0 ]; then
  build_tool stem_separator.py coversmith-stem-separator
  build_tool yt_downloader.py coversmith-yt-downloader
fi
"${RUN[@]}" pyinstaller --noconfirm --onefile --clean --exclude-module scipy \
  --add-data "$ROOT/runtime/tone_model.json:." \
  --name coversmith-tone-analyzer --distpath "$OUT" --workpath "$ROOT/.build/tone/work" \
  --specpath "$ROOT/.build/tone/spec" "$ROOT/runtime/tone_analyzer.py"
"${RUN[@]}" python "$ROOT/scripts/write-runtime-manifest.py" "$OUT"
printf 'Runtime artifacts: %s\n' "$OUT"
