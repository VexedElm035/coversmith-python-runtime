"""Guitar clips whose effects are known, because Coversmith's own pedals made
them. The playing is a plucked-string model with varied parts and human timing.

Needs coversmith-pedal-render (configure Coversmith with
-DCOVERSMITH_BUILD_TOOLS=ON); name it in COVERSMITH_PEDAL_RENDER.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, sosfilt

RATE = 44100
CHORDS = [[40, 47, 52, 55, 59, 64], [45, 52, 57, 60, 64, 69], [43, 47, 50, 55, 59, 67],
          [48, 52, 55, 60, 64, 67], [38, 45, 50, 54, 57, 62]]


def pluck(rng, midi, level, ring, damp, brightness):
    period = RATE / (440 * 2 ** ((midi - 69 + rng.uniform(-0.04, 0.04)) / 12)) - 0.5
    n, fraction = int(period), period - int(period)
    burst = lfilter([brightness], [1, brightness - 1], rng.uniform(-1, 1, n))
    burst = burst - np.roll(burst, int(rng.uniform(0.12, 0.3) * n))
    loop = np.zeros(n + 3)
    loop[0] = 1
    loop[n:n + 3] -= damp * np.array([(1 - fraction) / 2, 0.5, fraction / 2])
    length = int((ring + 0.12) * RATE)
    excitation = np.zeros(length)
    excitation[:min(n, length)] = burst[:length]
    note = lfilter([1], loop, excitation)
    release = int(ring * RATE)
    note[release:] *= np.exp(-np.arange(length - release) / (0.02 * RATE))
    return note * level


def play(rng, seconds):
    """A dry performance: list of notes first, so it can be played twice."""
    beat = 60 / rng.uniform(75, 160)
    style = rng.integers(4)  # Strumming, arpeggio, lead, muted riff.
    chord, t, notes = 0, 0.05, []
    while t < seconds:
        c, level = CHORDS[chord], rng.uniform(0.5, 1)
        if style == 0:
            length = beat * (1 if rng.random() < 0.4 else 0.5)
            notes += [(t + 0.006 * s, c[s], level * 0.5, length, 0.996) for s in range(6) if rng.random() < 0.85]
        elif style == 1:
            length = beat / 2
            notes.append((t, c[rng.integers(6)], level, beat * 1.8, 0.997))
        elif style == 2:
            length = beat * rng.choice([0.5, 0.5, 1, 2])
            notes.append((t, c[rng.integers(2, 6)] + 12, level, length, 0.998))
        else:
            length = beat / 2
            if rng.random() > 0.2:
                notes += [(t + 0.002 * s, c[s], level * 0.6, beat * 0.3, 0.985) for s in range(3)]
        t += length
        if rng.random() < 0.15:
            chord = rng.integers(len(CHORDS))
    return notes


def perform(rng, notes, seconds):
    out = np.zeros(int(seconds * RATE))
    brightness = rng.uniform(0.3, 0.7)
    for t, midi, level, ring, damp in notes:
        start = int(max(0, t + rng.uniform(-0.008, 0.008)) * RATE)
        note = pluck(rng, midi, level, ring, damp, brightness)[:max(0, len(out) - start)]
        out[start:start + len(note)] += note
    return out * rng.uniform(0.2, 0.4) / (np.max(np.abs(out)) + 1e-9)


def random_pedals(rng):
    pick = lambda *names: str(rng.choice(names))
    u = lambda a, b: float(rng.uniform(a, b))
    pedals = {"compressor": {"enabled": bool(rng.random() < 0.3), "amount": u(0.2, 0.7)}}
    kind = rng.random()
    if kind < 0.3:
        pedals["overdrive"] = {"enabled": True, "mode": pick("classic", "transparent", "modern"), "drive": u(0.2, 0.7), "tone": u(0.3, 0.8)}
    elif kind < 0.6:
        pedals["distortion"] = {"enabled": True, "mode": pick("distortion", "fuzz", "metal"), "gain": u(0.3, 0.9), "tone": u(0.3, 0.7)}
    if rng.random() < 0.35:
        if rng.random() < 0.6:
            pedals["chorus"] = {"enabled": True, "mode": pick("classic", "vintage", "vibrato", "flanger"), "rateHz": u(0.3, 2), "depth": u(0.3, 0.8), "mix": u(0.3, 0.6)}
        else:
            pedals["phaser"] = {"enabled": True, "mode": pick("script", "vibe", "deep"), "rateHz": u(0.2, 2), "depth": u(0.5, 0.9)}
    if rng.random() < 0.25:
        pedals["tremolo"] = {"enabled": True, "mode": pick("bias", "optical", "harmonic"), "rateHz": u(2.5, 9), "depth": u(0.35, 0.9)}
    if rng.random() < 0.4:
        pedals["delay"] = {"enabled": True, "mode": pick("digital", "analog", "tape"), "timeMs": u(120, 800), "feedback": u(0.1, 0.6), "mix": u(0.12, 0.45), "width": u(0, 1)}
    if rng.random() < 0.5:
        pedals["reverb"] = {"enabled": True, "type": pick("room", "plate", "spring", "hall"), "decay": u(0.25, 0.8), "mix": u(0.18, 0.5)}
    return pedals


def labels(pedals):
    on = lambda name: pedals.get(name, {}).get("enabled", False)
    return {"drive": on("overdrive") or on("distortion"), "heavy": on("distortion"),
            "movement": on("chorus") or on("phaser"), "reverb": on("reverb"),
            "delay": on("delay"), "tremolo": on("tremolo")}


def render(audio, pedals, speaker):
    tool = os.environ["COVERSMITH_PEDAL_RENDER"]
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder, "in"), Path(folder, "out")
        audio.astype("<f4").tofile(source)
        job = {"input": str(source), "output": str(target), "pedals": pedals, "speaker": speaker}
        subprocess.run([tool, str(RATE)], input=json.dumps(job) + "\n", text=True, check=True, stdout=subprocess.DEVNULL)
        return np.fromfile(target, "<f4").reshape(-1, 2)


def through_mp3(audio):
    peak = max(1.0, float(np.max(np.abs(audio))) * 1.02)
    memory = io.BytesIO()
    sf.write(memory, audio / peak, RATE, format="MP3")
    memory.seek(0)
    return sf.read(memory, dtype="float32", always_2d=True)[0][:len(audio)]


def studio(rng, takes):
    """What a mix and a stem separator do to a guitar."""
    if len(takes) == 2:
        pan = rng.uniform(0.6, 1)
        mixed = np.stack([takes[0][:, 0] * pan + takes[1][:, 0] * (1 - pan), takes[1][:, 1] * pan + takes[0][:, 1] * (1 - pan)], axis=1)
    else:
        mixed = takes[0]
    mixed = sosfilt(butter(2, rng.uniform(60, 160), "high", fs=RATE, output="sos"), mixed, axis=0)
    mixed = sosfilt(butter(1, rng.uniform(4000, 14000), "low", fs=RATE, output="sos"), mixed, axis=0)
    mixed = mixed / (np.sqrt(np.mean(mixed ** 2)) + 1e-9)
    # Bleed: noise bursts on a beat, like leftover drums.
    noise = sosfilt(butter(1, [300, 6000], "band", fs=RATE, output="sos"), rng.normal(size=mixed.shape), axis=0)
    t = np.arange(len(mixed)) / RATE
    noise *= np.exp(-(t % rng.uniform(0.35, 0.8)) / 0.08)[:, None]
    mixed = mixed + noise * 10 ** (rng.uniform(-45, -22) / 20)
    return through_mp3((0.1 * mixed).astype(np.float32))


def make_clip(seed, seconds=14.0, pedals=None):
    rng = np.random.default_rng(seed)
    pedals = random_pedals(rng) if pedals is None else pedals
    notes = play(rng, seconds)
    takes = [render(np.repeat(perform(rng, notes, seconds)[:, None], 2, axis=1), pedals, True)
             for _ in range(2 if rng.random() < 0.35 else 1)]
    return studio(rng, takes), pedals
