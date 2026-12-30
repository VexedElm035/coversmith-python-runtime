"""Guitar stem -> how likely each pitch starts or sounds, 100 times a second.

Results are cached in .build/tab-cache, so only the first run is slow.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import unicodedata
from importlib.util import find_spec
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".build/tab-cache"
WEIGHTS = ROOT / ".build/tab-models"
FPS = 100
LOW = 21  # MIDI pitch of the first of the 88 columns.
MODELS = ("gaps", "fl", "basic")
CHANNELS = ("mono", "left", "right")


def stem_path(project, role="guitar"):
    return Path(project) / f"audio/stems/{role}.mp3"


def load(project, channel="mono", rate=16000, role="guitar"):
    audio, source = sf.read(stem_path(project, role), dtype="float32", always_2d=True)
    audio = audio.mean(1) if channel == "mono" else audio[:, 0 if channel == "left" else -1]
    return librosa.resample(audio, orig_sr=source, target_sr=rate, res_type="soxr_hq")


def _crnn(audio, name):
    import torch
    from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN

    net = Regress_onset_offset_frame_velocity_CRNN(FPS, 88)
    # Safe loading: tensors plus plain numpy arrays, no arbitrary code.
    allowed = [(np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.ndarray, np.dtype,
               *{type(np.dtype(t)) for t in "f4 f8 i4 i8".split()}]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(WEIGHTS / f"guitar-{name}.pth", map_location="cpu", weights_only=True)["model"]
    net.load_state_dict(state.get("note_model", state), strict=True)
    device = os.environ.get("TAB_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    net.eval().to(device)

    # Ten-second windows; the outer second at each end only gives context.
    size, hop = 160000, 128000
    total = len(audio) // 160 + 1
    padded = np.concatenate([np.zeros(16000, np.float32), audio, np.zeros(size + hop, np.float32)])
    onset, frame = [], []
    with torch.no_grad():
        starts = range(0, len(audio) + 1, hop)
        for i in range(0, len(starts), 4):
            batch = np.stack([padded[s:s + size] for s in starts[i:i + 4]])
            out = net(torch.from_numpy(batch).to(device))
            keep = slice(100, 900)
            onset.append(out["reg_onset_output"][:, keep].cpu().numpy().reshape(-1, 88))
            frame.append(out["frame_output"][:, keep].cpu().numpy().reshape(-1, 88))
    return np.concatenate(onset)[:total], np.concatenate(frame)[:total]


def _basic(audio):
    import onnxruntime

    folder = Path(find_spec("basic_pitch").submodule_search_locations[0])
    session = onnxruntime.InferenceSession(str(folder / "saved_models/icassp_2022/nmp.onnx"),
                                           providers=["CPUExecutionProvider"])
    size, trim, step = 43844, 15, 256
    hop = size - 2 * trim * step
    padded = np.concatenate([np.zeros(trim * step, np.float32), audio, np.zeros(size, np.float32)])
    names = [o.name for o in session.get_outputs()]
    onset, frame = [], []
    for s in range(0, len(audio) + 1, hop):
        out = dict(zip(names, session.run(None, {session.get_inputs()[0].name: padded[s:s + size][None, :, None]})))
        # Outputs are told apart by name order: :1 is notes, :2 is onsets.
        note, start = out["StatefulPartitionedCall:1"][0], out["StatefulPartitionedCall:2"][0]
        assert note.shape == start.shape == (172, 88)
        # A window is 43844 / 256 = 171.3 frames, so keep exactly one hop.
        frame.append(note[trim:trim + hop // step]); onset.append(start[trim:trim + hop // step])
    native = [np.concatenate(x) for x in (onset, frame)]
    block = hop // step
    times = (np.arange(len(native[0])) // block * hop + np.arange(len(native[0])) % block * step) / 22050
    grid = np.arange(int(len(audio) / 22050 * FPS) + 1) / FPS
    index = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
    return native[0][index], native[1][index]


def listen(project, model, channel="mono"):
    """(onset, frame) arrays of shape (time, 88)."""
    path = stem_path(project)
    stat = path.stat()
    # Accents can be spelled two ways in a path; both must find the same entry.
    name = unicodedata.normalize("NFC", str(path.absolute()))
    key = hashlib.sha1(f"{name}{stat.st_size}{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    cached = CACHE / f"{key}-{model}-{channel}.npz"
    if not cached.exists():
        began = time.time()
        rate = 22050 if model == "basic" else 16000
        audio = load(project, channel, rate)
        onset, frame = _basic(audio) if model == "basic" else _crnn(audio, model)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, onset=onset.astype(np.float16), frame=frame.astype(np.float16))
        print(f"{Path(project).stem[:30]} {model} {channel}: {time.time() - began:.0f} s", file=sys.stderr, flush=True)
    data = np.load(cached)
    return data["onset"].astype(np.float32), data["frame"].astype(np.float32)


if __name__ == "__main__":  # listen.py models channels project...
    for project in sys.argv[3:]:
        for channel in sys.argv[2].split(","):
            for model in sys.argv[1].split(","):
                listen(project, model, channel)
