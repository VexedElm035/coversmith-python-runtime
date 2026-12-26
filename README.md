# Coversmith Python Runtime

Independent, optional CLI tools for Coversmith. The repository owns Python,
Conda, FFmpeg, Demucs, yt-dlp, and PyInstaller. Coversmith consumes only the
compiled executables and `runtime-manifest.json`; end users do not install
Python or external media tools.

## Build

macOS/Linux:

```bash
./scripts/build-python.sh
```

Windows:

```powershell
.\scripts\build-python.ps1
```

The scripts create an isolated `.conda` prefix, install the pinned runtime
dependencies, and produce platform-native artifacts under:

```text
dist/<platform>-<architecture>/
  coversmith-stem-separator[.exe]
  coversmith-yt-downloader[.exe]
  coversmith-tone-analyzer[.exe]
  runtime-manifest.json
```

Set `CONDA_EXE` to a Miniconda/Miniforge executable when it is not on `PATH`.
The `.conda` prefix is a build dependency only and is never bundled into the
Coversmith application.

## Runtime protocol

All tools support `--runtime-info` and emit newline-delimited JSON on stdout.
Human-readable diagnostics go to stderr. Protocol version 1 events include
`runtime-info`, `progress`, and `completed`.

Stem separation writes a complete project atomically:

```text
~/Music/Coversmith/Projects/Song.gpractice/
  project.json
  audio/stems/{vocals,drums,bass,guitar,piano,other}.mp3
```

The working directory uses `.gpractice.incomplete` and is renamed only after
all stems and a valid Coversmith `project.json` have been written. Coversmith
therefore never indexes a partial separation.

## Tone analyzer

`runtime/tone_analyzer.py` splits a guitar stem into sections with a similar
sound and looks for effects. It only reads files. Coversmith runs it for
**Analyze Guitar**; `./scripts/build-python.sh --tone-analyzer-only` builds
just this tool, without Torch and Demucs.

```bash
.conda/bin/python runtime/tone_analyzer.py --text --input Song.gpractice
```

It needs `numpy` and `soundfile`; the scripts in `research/` also need `scipy`
and `coversmith-pedal-render`, built from Coversmith with
`-DCOVERSMITH_BUILD_TOOLS=ON`. `research/train.py` rebuilds
`runtime/tone_model.json`; `research/evaluate.py` tests on songs with known
changes and on real stems with known effects added.

Only sections, delay and tremolo are reported as findings. A delay that equals
the beat may also be tightly repeated playing. The guesses under `unverified`
did not hold up on real stems.

## Development with Coversmith

Point CMake at a built artifact directory:

```bash
cmake -S ../coversmith -B ../coversmith/build \
  -DCOVERSMITH_RUNTIME_DIR="$PWD/dist/darwin-arm64"
```

If the runtime is absent, Coversmith still builds and runs; only the optional
download and separation capabilities are disabled. Official packages should
use `-DCOVERSMITH_RUNTIME_MODE=REQUIRED`.
