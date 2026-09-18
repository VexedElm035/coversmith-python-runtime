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
  runtime-manifest.json
```

Set `CONDA_EXE` to a Miniconda/Miniforge executable when it is not on `PATH`.
The `.conda` prefix is a build dependency only and is never bundled into the
Coversmith application.

## Runtime protocol

Both tools support `--runtime-info` and emit newline-delimited JSON on stdout.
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

## Development with Coversmith

Point CMake at a built artifact directory:

```bash
cmake -S ../coversmith -B ../coversmith/build \
  -DCOVERSMITH_RUNTIME_DIR="$PWD/dist/darwin-arm64"
```

If the runtime is absent, Coversmith still builds and runs; only the optional
download and separation capabilities are disabled. Official packages should
use `-DCOVERSMITH_RUNTIME_MODE=REQUIRED`.
