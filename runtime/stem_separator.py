#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch  # pyright: ignore[reportMissingImports]
import soundfile as sf  # pyright: ignore[reportMissingImports]

try:
    from demucs.apply import apply_model  # pyright: ignore[reportMissingImports]
    from demucs.pretrained import get_model  # pyright: ignore[reportMissingImports]
    from demucs.separate import load_track, save_audio  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:
    if exc.name in {"demucs", "demucs.apply", "demucs.pretrained", "demucs.separate"}:
        raise SystemExit(
            "Demucs is not installed in this runtime. Install requirements and use Python 3.10/3.11."
        )
    raise

DEFAULT_MODEL = "htdemucs_6s"
DEFAULT_OVERLAP = 0.25
DEFAULT_SHIFTS = 1
DEFAULT_SEGMENT_SECONDS = None
RUNTIME_VERSION = "0.1.0"
PROTOCOL_VERSION = 1


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=True), flush=True)


def safe_project_name(value: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", value).strip().strip(".")
    return cleaned or "Untitled Project"


def configure_embedded_ffmpeg() -> None:
    try:
        import imageio_ffmpeg  # pyright: ignore[reportMissingImports]

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if not ffmpeg_exe:
            return

        ffmpeg_dir = str(Path(ffmpeg_exe).resolve().parent)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path

        # Demucs/torchaudio loaders can read this convention in some stacks.
        os.environ.setdefault("FFMPEG_BINARY", ffmpeg_exe)
    except Exception:
        # Keep running; demucs will raise a clear error if decode still fails.
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Separate song stems with htdemucs_6s")
    parser.add_argument("--runtime-info", action="store_true", help="Print runtime metadata and exit")
    parser.add_argument("--input", help="Input song path")
    parser.add_argument("--output-dir", help="Coversmith Projects directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Only htdemucs_6s is supported")
    parser.add_argument("--output-format", choices=["mp3", "wav"], default="mp3")
    parser.add_argument("--mp3-bitrate", type=int, default=320)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps", "directml"])
    parser.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
    parser.add_argument("--shifts", type=int, default=DEFAULT_SHIFTS)
    parser.add_argument("--segment", type=float, default=DEFAULT_SEGMENT_SECONDS)
    parser.add_argument("--with-hash", action="store_true", help="Include sha256 fields in manifest")
    parser.add_argument("--clear-cache", action="store_true", default=True)
    parser.add_argument("--no-clear-cache", action="store_false", dest="clear_cache")
    parser.add_argument("--no-parallel-write", action="store_true", default=True)
    parser.add_argument("--parallel-write", action="store_false", dest="no_parallel_write")
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_device(preferred: str) -> tuple[object, str]:
    if preferred == "cpu":
        return torch.device("cpu"), "cpu"

    if preferred == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        raise RuntimeError("CUDA was requested but is not available")

    if preferred == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps"), "mps"
        raise RuntimeError("MPS was requested but is not available")

    if preferred == "directml":
        try:
            import torch_directml  # pyright: ignore[reportMissingImports]

            return torch_directml.device(), "directml"
        except Exception as exc:
            raise RuntimeError(f"DirectML was requested but is not available: {exc}") from exc

    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps"), "mps"

    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"

    if platform.system() == "Windows":
        try:
            import torch_directml  # pyright: ignore[reportMissingImports]

            return torch_directml.device(), "directml"
        except Exception:
            pass

    return torch.device("cpu"), "cpu"


def main() -> int:
    args = parse_args()
    if args.runtime_info:
        emit("runtime-info", tool="stem-separator", toolVersion=RUNTIME_VERSION,
             protocolVersion=PROTOCOL_VERSION, features=["demucs-6s", "gpractice-v1", "wav-output", "mp3-output"])
        return 0
    if not args.input or not args.output_dir:
        raise SystemExit("--input and --output-dir are required")
    configure_embedded_ffmpeg()

    if not 0.0 <= float(args.overlap) < 1.0:
        raise SystemExit("--overlap must be in the range [0, 1)")

    if int(args.shifts) < 1:
        raise SystemExit("--shifts must be >= 1")

    if args.segment is not None and float(args.segment) <= 0:
        raise SystemExit("--segment must be > 0 when provided")

    if args.model != DEFAULT_MODEL:
        raise SystemExit("Only htdemucs_6s is supported")

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists() or not input_path.is_file():
        raise SystemExit(f"Input file not found: {input_path}")

    output_base = Path(args.output_dir).expanduser().resolve()
    output_base.mkdir(parents=True, exist_ok=True)

    emit("progress", stage="loading-model", percent=2.0, message="Loading htdemucs_6s")
    model = get_model(DEFAULT_MODEL)
    model.eval()

    effective_segment: float | None = None if args.segment is None else float(args.segment)
    model_default_segment = getattr(model, "segment", None)
    if effective_segment is not None and model_default_segment is not None:
        # HTDemucs variants can fail with shape mismatches when forced segment differs
        # from the training segment. In that case, prefer the model-native value.
        model_default_segment = float(model_default_segment)
        if abs(effective_segment - model_default_segment) > 1e-6:
            print(
                (
                    "Warning: overriding requested --segment "
                    f"{effective_segment} with model default {model_default_segment} "
                    "to keep htdemucs_6s stable"
                ),
                file=sys.stderr,
            )
            effective_segment = model_default_segment

    compute_device, device_label = resolve_device(args.device)
    if device_label == "cpu":
        cpu_count = os.cpu_count() or 1
        torch.set_num_threads(max(1, cpu_count // 2))
    model.to(compute_device)

    emit("progress", stage="decoding", percent=5.0, message="Reading source audio")
    mix = load_track(str(input_path), model.audio_channels, model.samplerate)
    mix = mix.to(compute_device)
    input_duration_sec = mix.shape[-1] / float(model.samplerate)

    start = time.perf_counter()
    emit("progress", stage="separating", percent=10.0, message="Separating six stems")
    with torch.no_grad():
        estimates = apply_model(
            model,
            mix.unsqueeze(0),
            device=compute_device,
            progress=False,
            num_workers=0,
            segment=effective_segment,
            overlap=float(args.overlap),
            shifts=int(args.shifts),
        )[0]
    elapsed_sec = time.perf_counter() - start

    separation_id = uuid4().hex
    base_name = safe_project_name(input_path.stem)
    project_dir = output_base / f"{base_name}.gpractice"
    suffix = 2
    while project_dir.exists() or project_dir.with_suffix(".gpractice.incomplete").exists():
        project_dir = output_base / f"{base_name} ({suffix}).gpractice"
        suffix += 1
    incomplete_dir = Path(str(project_dir) + ".incomplete")
    stems_dir = incomplete_dir / "audio" / "stems"
    stems_dir.mkdir(parents=True, exist_ok=False)

    stems_manifest: dict[str, dict[str, object]] = {}
    sample_rate = int(model.samplerate)

    write_jobs: list[tuple[str, object, Path]] = []
    for idx, stem_name in enumerate(model.sources):
        stem_tensor = estimates[idx]
        extension = "wav" if args.output_format == "wav" else "mp3"
        stem_file = stems_dir / f"{stem_name}.{extension}"

        write_jobs.append((stem_name, stem_tensor, stem_file))

    # Demucs PyTorch save path is sequential; keep it that way by default to reduce memory pressure.
    for index, (stem_name, stem_tensor, stem_file) in enumerate(write_jobs):
        emit("progress", stage="writing-stems", percent=75.0 + (index / len(write_jobs)) * 20.0,
             message=f"Writing {stem_name}")
        stem_cpu = stem_tensor.detach().cpu()
        if args.output_format == "wav":
            audio = stem_cpu.transpose(0, 1).numpy()
            sf.write(str(stem_file), audio, sample_rate)
        else:
            save_audio(stem_cpu, str(stem_file), sample_rate, bitrate=int(args.mp3_bitrate))

        channels = int(stem_cpu.shape[0]) if stem_cpu.ndim >= 2 else 1
        duration_sec = float(stem_cpu.shape[1]) / float(sample_rate) if stem_cpu.ndim >= 2 else 0.0

        stem_entry: dict[str, object] = {
            "path": stem_file.name,
            "size_bytes": stem_file.stat().st_size,
            "duration_sec": round(duration_sec, 6),
            "sample_rate": sample_rate,
            "channels": channels,
        }
        if bool(args.with_hash):
            stem_entry["sha256"] = sha256_file(stem_file)

        stems_manifest[stem_name] = stem_entry

        if args.output_format == "wav":
            del audio
        del stem_cpu
        del stem_tensor

    del estimates
    del mix
    gc.collect()

    manifest_data = {
        "schemaVersion": 1,
        "title": input_path.stem,
        "type": "stem",
        "audio": {"stems": [
            {"role": name, "path": f"audio/stems/{name}.{args.output_format}"}
            for name in model.sources
        ]},
        "guitarChain": {
            "noiseGate": {"enabled": True, "thresholdDb": -55.0},
            "ir": {"path": ""},
            "nam": {"path": ""}
        },
        "countIn": {"enabled": True, "beats": 4, "bpm": 120.0},
        "runtime": {
            "tool": "stem-separator", "toolVersion": RUNTIME_VERSION,
            "model": DEFAULT_MODEL, "device": device_label,
            "separationId": separation_id, "elapsedSeconds": round(elapsed_sec, 6),
            "sourceFile": input_path.name
        }
    }

    if bool(args.clear_cache):
        if device_label == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device_label == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    manifest_tmp = incomplete_dir / "project.json.tmp"
    manifest_path = incomplete_dir / "project.json"
    with manifest_tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, ensure_ascii=True, indent=2)
    manifest_tmp.replace(manifest_path)
    incomplete_dir.replace(project_dir)
    emit("completed", projectFolder=str(project_dir), manifestPath=str(project_dir / "project.json"),
         separationId=separation_id, model=DEFAULT_MODEL, device=device_label, stemCount=len(stems_manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
