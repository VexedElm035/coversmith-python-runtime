#!/usr/bin/env python3
"""Finds the guitar sounds in a stem and guesses the effects behind them.

Prototype. It reads audio and prints; it never changes a project.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

RUNTIME_VERSION = "0.1.0"
PROTOCOL_VERSION = 1
MODEL_PATH = Path(__file__).with_name("tone_model.json")

# Decision levels, set with research/evaluate.py.
ECHO_THRESHOLD = 14.0
TREMOLO_THRESHOLD = 0.45


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=True), flush=True)


def db(power):
    return 10.0 * np.log10(np.asarray(power) + 1e-12)


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2], rate


def spectra(audio: np.ndarray, starts: np.ndarray, size: int) -> np.ndarray:
    """Power spectra of both channels, summed so that nothing cancels."""
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    out = np.empty((len(starts), size // 2 + 1), dtype=np.float32)
    for first in range(0, len(starts), 64):
        block = starts[first:first + 64]
        frames = audio[block[:, None] + np.arange(size)] * window[None, :, None]
        out[first:first + 64] = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=2)
    return out


def band(power: np.ndarray, bin_hz: float, low: float, high: float) -> np.ndarray:
    return power[:, int(low / bin_hz):int(high / bin_hz)]


def flatness(power: np.ndarray) -> np.ndarray:
    return np.mean(db(power), axis=1) - db(np.mean(power, axis=1))


def block_levels(audio: np.ndarray, size: int, hop: int) -> np.ndarray:
    energy = np.concatenate([[0.0], np.cumsum(np.mean(audio.astype(np.float64) ** 2, axis=1))])
    starts = np.arange(0, max(0, len(audio) - size + 1), hop)
    return db((energy[starts + size] - energy[starts]) / size)


# ----------------------------------------------------------- measurements


def measure_echo(pieces: list[np.ndarray], rate: int) -> dict[str, float]:
    """A real echo repeats the waveform exactly, which leaves a sharp peak in
    the cepstrum. Rhythmic playing repeats notes, not waveforms, and averages
    out."""
    size = 1 << 17
    bin_hz = rate / size
    low, high = int(120 / bin_hz), int(5000 / bin_hz)
    taper = np.sin(np.pi * np.arange(high - low) / (high - low)) ** 2
    total, frames = np.zeros(size // 2 + 1), 0
    for piece in pieces:
        for start in range(0, max(1, len(piece) - size * 3 // 4), size // 2):
            part = piece[start:start + size]
            if len(part) < size // 2:
                continue
            part = np.pad(part, ((0, size - len(part)), (0, 0)))
            log_power = db(spectra(part, np.array([0]), size)[0, low:high] + 1e-9)
            smooth = np.convolve(log_power, np.ones(121) / 121, mode="same")
            ripple = np.clip(log_power - smooth, -25, 15) * np.log(10) / 10 * taper
            line = np.zeros(size)
            line[low:high] = ripple
            total += np.fft.rfft(line).real
            frames += 1
    result = {"score": 0.0, "ms": 0.0, "level": 0.0, "feedback": 0.0}
    if frames == 0:
        return result
    cepstrum = total * 2 / (0.5 * (high - low)) / frames
    block = int(0.02 * rate)
    first, last = int(0.07 * rate), int(1.3 * rate)
    best = first
    for start in range(first, last, block):
        noise = np.median(np.abs(cepstrum[start - block:start + 2 * block])) / 0.6745
        peak = start + int(np.argmax(cepstrum[start:start + block]))
        if cepstrum[peak] / noise > result["score"]:
            result["score"], best = float(cepstrum[peak] / noise), peak
    level = float(np.clip(cepstrum[best], 1e-6, 1))
    # Repeats beyond the longest measurable lag count as none.
    second = float(np.max(cepstrum[2 * best - 3:2 * best + 4], initial=0.0))
    result.update(ms=1000 * best / rate, level=level,
                  feedback=float(np.clip(second / level + level / 2, 0, 0.95)))
    return result


def measure_tremolo(pieces: list[np.ndarray], rate: int, gate: float) -> dict[str, float]:
    hop = rate // 200
    fps = rate / hop
    rates = 2.0 * 1.02 ** np.arange(91)
    explained, depth, weight = np.zeros(len(rates)), np.zeros(len(rates)), 0
    for piece in pieces:
        level = block_levels(piece, 4 * hop, hop)
        if len(level) < 4 * fps:
            continue
        # Plucks rise by several dB within 15 ms; tremolo does not.
        onsets, last = [0], 0
        for i in np.flatnonzero(level[3:] - level[:-3] > 3.0) + 3:
            if i - last > 12:
                onsets.append(int(i))
                last = i
        residual = np.full(len(level), np.nan)
        for a, b in zip(onsets, onsets[1:] + [len(level)]):
            index = np.arange(a + 8, b - 3)
            index = index[level[index] > gate] if len(index) else index
            if len(index) >= 30:  # Remove the note's own decay.
                residual[index] = level[index] - np.polyval(np.polyfit(index - a, level[index], 1), index - a)
        window = int(4 * fps)
        for start in range(0, len(residual) - window + 1, window // 2):
            index = start + np.flatnonzero(~np.isnan(residual[start:start + window]))
            if len(index) < window * 2 // 5:
                continue
            y = residual[index]
            wave = np.exp(-2j * np.pi * rates[:, None] * index[None, :] / fps)
            amplitude = 2 * np.abs(wave @ y) / len(y)
            explained += np.minimum(1, amplitude ** 2 / 2 * len(y) / (np.sum(y ** 2) + 1e-9))
            depth += amplitude
            weight += 1
    if weight == 0:
        return {"score": 0.0, "hz": 0.0, "depthDb": 0.0}
    best = int(np.argmax(explained))
    return {"score": float(explained[best] / weight), "hz": float(rates[best]),
            "depthDb": float(2 * depth[best] / weight)}


def measure_motion(power: np.ndarray, bin_hz: float, gate: float, size: int) -> list[float]:
    """How much partials waver around a smooth fade: chorus, phaser, vibrato
    and doubled guitars all make them move."""
    length = 20
    t = np.arange(length) - (length - 1) / 2
    low, high = int(200 / bin_hz), int(3500 / bin_hz)
    found = []
    for start in range(0, len(power) - length + 1, length // 2):
        p = power[start:start + length]
        head = p[0]
        k = np.arange(low, high)
        k = k[(head[k] >= head[k - 1]) & (head[k] >= head[k + 1]) & (db(head[k] / (0.0625 * size * size)) > gate - 6)]
        if len(k) == 0:
            continue
        y = db(p[:, k - 1] + p[:, k] + p[:, k + 1])
        keep = (np.max(np.diff(y, axis=0), axis=0) < 6) & (y[-1] > y[0] - 25)
        y = y[:, keep]
        slope = (t @ y) / np.sum(t * t)
        found.append(np.sqrt(np.mean((y - y.mean(axis=0) - t[:, None] * slope) ** 2, axis=0)))
    values = np.concatenate(found) if found else np.array([])
    return [float(v) for v in np.quantile(values, [0.25, 0.5, 0.75])] if len(values) >= 50 else [2.0, 2.4, 3.2]


def measure(audio: np.ndarray, rate: int, ranges: list[tuple[float, float]]) -> dict[str, object]:
    """Everything known about one guitar sound, pooled over its sections."""
    pieces = [audio[int(a * rate):int(b * rate)] for a, b in ranges]
    pieces = [p for p in pieces if len(p) > rate]
    size, hop = 4096, 1024
    levels = np.concatenate([block_levels(p, size, hop) for p in pieces])
    loud = float(np.quantile(levels, 0.8))
    gate = loud - 25
    stft = [spectra(p, np.arange(0, len(p) - size + 1, hop), size) for p in pieces]
    bin_hz = rate / size
    motion = np.mean([measure_motion(s, bin_hz, gate, size) for s in stft], axis=0)
    playing = levels > gate
    power = np.concatenate(stft)[playing]
    crest = []
    for p in pieces:
        frames = p[:len(p) // hop * hop].mean(axis=1).reshape(-1, hop)
        crest.append((db(np.max(frames ** 2, axis=1)) - db(np.mean(frames ** 2, axis=1)))[block_levels(p, hop, hop)[:len(frames)] > gate])
    joined = np.concatenate(pieces).astype(np.float64)
    mid = np.mean(((joined[:, 0] + joined[:, 1]) / 2) ** 2)
    side = np.mean(((joined[:, 0] - joined[:, 1]) / 2) ** 2)
    shape = db(np.mean(power, axis=0))
    body = db(np.mean(band(power, bin_hz, 200, 1000)))
    # Change of the spectrum from frame to frame, without level changes.
    logs = db(band(power, bin_hz, 200, 5000) + 1e-9)[::2]
    flux = np.std(np.diff(logs, axis=0), axis=1)
    echo = measure_echo(pieces, rate)
    tremolo = measure_tremolo(pieces, rate, gate - 10)
    features = {
        "flatLow": float(np.median(flatness(band(power, bin_hz, 300, 1000)))),
        "flatMid": float(np.median(flatness(band(power, bin_hz, 1000, 4000)))),
        "flatMidP20": float(np.quantile(flatness(band(power, bin_hz, 1000, 4000)), 0.2)),
        "flatHigh": float(np.median(flatness(band(power, bin_hz, 4000, 8000)))),
        "crest": float(np.median(np.concatenate(crest))),
        "presence": float(db(np.mean(band(power, bin_hz, 2000, 5000))) - body),
        "air": float(db(np.mean(band(power, bin_hz, 6000, 10000))) - body),
        "dynamics": float(np.quantile(levels[playing], 0.9) - np.quantile(levels[playing], 0.2)),
        "flux": float(np.median(flux)),
        "motionLow": float(motion[0]), "motion": float(motion[1]), "motionHigh": float(motion[2]),
        "side": float(max(-40.0, db(side) - db(mid))),
        "echo": float(np.log(max(1.0, echo["score"]))), "tremolo": tremolo["score"],
    }
    return {"seconds": float(np.sum(playing)) * hop / rate, "levelDb": loud, "features": features,
            "echo": echo, "tremolo": tremolo, "shape": shape}


# ----------------------------------------------------------- sections


def frame_vectors(audio: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """One description of the sound every half second. Averages over a second
    describe the tone rather than the notes. One unit is a clear difference."""
    size, hop = 4096, rate // 12
    starts = np.arange(0, len(audio) - size + 1, hop)
    power = spectra(audio, starts, size)
    levels = db(np.array([np.mean(audio[s:s + size] ** 2) for s in starts]))
    seconds = np.array([db(np.mean(audio[s:s + rate // 2] ** 2)) for s in range(0, len(audio) - rate // 2, rate // 2)])
    playing = levels > np.quantile(seconds, 0.85) - 32
    bin_hz = rate / size
    edges = [100, 200, 320, 500, 800, 1250, 2000, 3200, 5000, 8000]
    total = db(np.sum(band(power, bin_hz, 100, 8000), axis=1))
    bands = np.stack([np.maximum(-45, db(np.sum(band(power, bin_hz, a, b), axis=1)) - total)
                      for a, b in zip(edges, edges[1:])], axis=1) / 5
    flat = np.stack([flatness(band(power, bin_hz, 300, 1000)), flatness(band(power, bin_hz, 1000, 4000))], axis=1) / 2
    vectors, active = [], []
    for first in range(0, len(starts) - 11, 6):
        index = first + np.flatnonzero(playing[first:first + 12])
        active.append(len(index) >= 5)
        if not active[-1]:
            vectors.append(np.zeros(13))
            continue
        spread = np.quantile(levels[index], 0.9) - np.quantile(levels[index], 0.2)
        vectors.append(np.concatenate([bands[index].mean(axis=0), np.median(flat[index], axis=0),
                                       [np.quantile(levels[index], 0.7) / 6, spread / 8]]))
    return np.array(vectors), np.array(active)


def split_sections(vectors: np.ndarray, active: np.ndarray, price: float = 25.0, minimum: int = 10,
                   merge: float = 2.0, most: int = 6) -> list[tuple[int, int, int]]:
    """Returns (first, last, tone) in half seconds."""
    # Runs of playing, ignoring rests shorter than three seconds.
    runs, i = [], 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        end = i + 1
        while np.any(active[end:end + 6]):
            end += int(np.flatnonzero(active[end:end + 6])[0]) + 1
        if end - i >= 4:
            runs.append((i, end))
        i = end
    pieces: list[tuple[int, int]] = []
    for a, b in runs:
        # Best split into stretches of constant sound: squared error plus a
        # price per split.
        x = vectors[a:b] * active[a:b, None]
        s0 = np.concatenate([[0], np.cumsum(active[a:b])])
        s1 = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
        s2 = np.concatenate([[0], np.cumsum(np.sum(x * x, axis=1))])
        n = b - a
        best, back = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=int)
        best[0] = 0
        for j in range(1, n + 1):
            starts = np.arange(0, j - minimum + 1) if j >= minimum else np.array([0])
            if j < minimum and j != n:
                continue
            count = np.maximum(1, s0[j] - s0[starts])
            cost = s2[j] - s2[starts] - np.sum((s1[j] - s1[starts]) ** 2, axis=1) / count
            value = best[starts] + cost + price
            back[j] = starts[int(np.argmin(value))]
            best[j] = np.min(value)
        cuts = [n]
        while cuts[-1] > 0:
            cuts.append(int(back[cuts[-1]]))
        pieces += [(a + s, a + e) for s, e in zip(cuts[::-1], cuts[::-1][1:])]
    if not pieces:
        return []
    # Merge the most similar sounds until the rest are clearly different.
    # Short passages always join the sound they resemble most.
    groups = [[i] for i in range(len(pieces))]
    weights = [float(max(1, np.sum(active[a:b]))) for a, b in pieces]
    means = [np.sum(vectors[a:b] * active[a:b, None], axis=0) / w for (a, b), w in zip(pieces, weights)]
    while len(groups) > 1:
        m = np.array(means)
        distance = np.sqrt(np.sum((m[:, None] - m[None]) ** 2, axis=2)) + np.diag(np.full(len(m), np.inf))
        short = np.array(weights) < 16
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        if distance[i, j] > merge and len(groups) <= most:
            if not short.any():
                break
            i = int(np.argmin(weights))
            j = int(np.argmin(distance[i]))
        i, j = min(i, j), max(i, j)
        means[i] = (means[i] * weights[i] + means[j] * weights[j]) / (weights[i] + weights[j])
        weights[i] += weights[j]
        groups[i] += groups[j]
        del means[j], weights[j], groups[j]
    groups.sort(key=min)
    tones = {member: tone for tone, group in enumerate(groups) for member in group}
    merged: list[tuple[int, int, int]] = []
    for index, (a, b) in enumerate(pieces):
        if merged and merged[-1][2] == tones[index] and a - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], b, tones[index])
        else:
            merged.append((a, b, tones[index]))
    return merged


def refine_cuts(audio: np.ndarray, rate: int, sections: list[tuple[int, int, int]]) -> list[tuple[float, float, int]]:
    """Moves each change to where the sound really changes, in seconds. The
    search above works on one-second averages, which blur the moment."""
    size, hop = 2048, 512
    edges = [100, 200, 320, 500, 800, 1250, 2000, 3200, 5000, 8000]
    times = [[a / 2 + 0.25, b / 2 + 0.5] for a, b, _ in sections]

    def describe_frames(start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        starts = np.arange(max(0, int(start * rate)), min(len(audio), int(end * rate)) - size, hop)
        power = spectra(audio, starts, size)
        bands = [np.sum(band(power, rate / size, a, b), axis=1) for a, b in zip(edges, edges[1:])]
        total = np.sum(bands, axis=0)
        shape = np.maximum(-45, db(np.array(bands) / (total + 1e-9))) / 5
        flat = flatness(band(power, rate / size, 1000, 4000)) / 2
        # Limited, so that a short rest does not look like another sound.
        return np.vstack([shape, flat, np.maximum(db(total), np.max(db(total)) - 25) / 6]).T, (starts + size / 2) / rate

    for i in range(1, len(sections)):
        if sections[i][0] - sections[i - 1][1] > 1:
            continue  # A rest: the new sound starts where playing resumes.
        middle = sections[i][0] / 2 + 0.5
        reach = 2.5
        x, t = describe_frames(max(times[i - 1][0], middle - 8), min(times[i][1], middle + 8))
        before, after = x[t < middle - 1], x[t > middle + 1]
        if len(before) < 20 or len(after) < 20:
            continue
        spread = np.sqrt((before.var(axis=0) + after.var(axis=0)) / 2) + 0.1
        # How much better each frame fits the old sound than the new one.
        fit = np.sum(((x - after.mean(axis=0)) / spread) ** 2 - ((x - before.mean(axis=0)) / spread) ** 2, axis=1)
        near = np.flatnonzero(np.abs(t - middle) < reach)
        cut = t[near[int(np.argmax(np.cumsum(fit)[near]))]]
        # A new sound begins with a new note: use the strongest attack nearby.
        level = block_levels(audio[int((cut - 0.3) * rate):int((cut + 0.35) * rate)], rate // 50, rate // 200)
        rise = level[6:] - level[:-6]
        if len(rise) and np.max(rise) > 4:
            cut = cut - 0.3 + (int(np.argmax(rise)) + 4) / 200
        times[i - 1][1] = times[i][0] = float(cut)
    return [(a, b, tone) for (a, b), (*_, tone) in zip(times, sections)]


# ----------------------------------------------------------- naming


def probability(model: dict, name: str, features: dict[str, float]) -> float:
    part = model["effects"][name]
    x = np.array([(features[key] - m) / s for key, m, s in zip(model["features"], model["mean"], model["scale"])])
    x = np.concatenate([x, x * x])
    return float(1 / (1 + np.exp(-(x @ np.array(part["weights"]) + part["bias"]))))


def describe(tone: dict, model: dict | None) -> list[dict[str, object]]:
    """Only delay and tremolo passed the test on real stems (research/evaluate.py),
    so only they are named. The trained guesses are kept apart."""
    effects: list[dict[str, object]] = []
    echo, tremolo = tone["echo"], tone["tremolo"]
    if echo["score"] > ECHO_THRESHOLD:
        effects.append({"effect": "delay", "strength": "strong" if echo["score"] > 25 else "weak", "timeMs": round(echo["ms"], 1),
                        "feedback": round(echo["feedback"], 2), "level": round(echo["level"], 2)})
    if tremolo["score"] > TREMOLO_THRESHOLD and tremolo["depthDb"] > 2:
        effects.append({"effect": "tremolo", "strength": "strong" if tremolo["score"] > 0.6 else "weak",
                        "rateHz": round(tremolo["hz"], 2), "depthDb": round(tremolo["depthDb"], 1)})
    if model:
        tone["unverified"] = {name: round(probability(model, name, tone["features"]), 2) for name in model["effects"]}
        # Comparable within one song only.
        part = max(1e-6, min(1 - 1e-6, probability(model, "heavy", tone["features"])))
        tone["driveIndex"] = float(np.log(part / (1 - part)))
    return effects


def analyze(audio: np.ndarray, rate: int, progress=lambda percent, message: None) -> dict[str, object]:
    model = json.loads(MODEL_PATH.read_text()) if MODEL_PATH.exists() else None
    progress(10, "Finding where the sound changes")
    sections = refine_cuts(audio, rate, split_sections(*frame_vectors(audio, rate)))
    count = max((tone for *_, tone in sections), default=-1) + 1
    tones = []
    for tone in range(count):
        progress(20 + 75 * tone / count, f"Analyzing sound {chr(65 + tone)}")
        ranges = [(a, min(b, len(audio) / rate)) for a, b, t in sections if t == tone]
        measured = measure(audio, rate, ranges)
        measured.pop("shape")
        tones.append({"name": chr(65 + tone), "effects": describe(measured, model), **measured})
    # Each section on its own: an echo may be switched on for one of them.
    details = []
    for a, b, t in sections:
        piece = audio[int(a * rate):int(b * rate)]
        details.append(measure_echo([piece], rate) if b - a >= 8 else None)
    ranked = sorted(tones, key=lambda tone: tone.get("driveIndex", 0.0))
    for rank, tone in enumerate(ranked):
        tone["driveRank"] = rank + 1
    return {"durationSeconds": len(audio) / rate, "tones": tones,
            "sections": [{"start": round(a, 2), "end": round(b, 2), "tone": chr(65 + t), "echo": e,
                          "delay": None if e is None else e["score"] > ECHO_THRESHOLD}
                         for (a, b, t), e in zip(sections, details)]}


def timeline(result: dict) -> str:
    clock = lambda s: f"{int(s) // 60}:{s % 60:04.1f}"
    lines = []
    for s in result["sections"]:
        echo = s["echo"]
        heard = f"echo {echo['ms']:.0f} ms (score {echo['score']:.0f})" if echo and echo["score"] > ECHO_THRESHOLD else ""
        lines.append(f"  {clock(s['start'])}-{clock(s['end'])}  {s['tone']}  {heard}".rstrip())
    for tone in result["tones"]:
        parts = [f"drive {tone['driveRank']}/{len(result['tones'])} ({tone.get('driveIndex', 0):+.1f})",
                 f"level {tone['levelDb']:.0f} dB", f"brightness {tone['features']['presence']:.0f} dB"]
        parts += [f"{e['strength']} {e['effect']} " + (f"{e['timeMs']:.0f} ms" if "timeMs" in e else f"{e['rateHz']:.1f} Hz") for e in tone["effects"]]
        lines.append(f"  {tone['name']}: {tone['seconds']:.0f} s, " + ", ".join(parts))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Guess the guitar effects used in a stem")
    parser.add_argument("--runtime-info", action="store_true", help="Print runtime metadata and exit")
    parser.add_argument("--input", help="Guitar stem, or a .gpractice project folder")
    parser.add_argument("--text", action="store_true", help="Print a readable timeline instead of JSON events")
    args = parser.parse_args()
    if args.runtime_info:
        emit("runtime-info", tool="tone-analyzer", toolVersion=RUNTIME_VERSION,
             protocolVersion=PROTOCOL_VERSION, features=["guitar-sections", "effect-guess"])
        return 0
    if not args.input:
        raise SystemExit("--input is required")
    path = Path(args.input).expanduser().resolve()
    if path.is_dir():
        stems = json.loads((path / "project.json").read_text(encoding="utf-8"))["audio"].get("stems", [])
        guitar = [stem["path"] for stem in stems if stem["role"] == "guitar"]
        if not guitar:
            raise SystemExit("This project has no guitar stem")
        path = path / guitar[0]
    if not path.is_file():
        raise SystemExit(f"Input file not found: {path}")
    if not args.text:
        emit("progress", stage="decoding", percent=2.0, message="Reading the guitar stem")
    audio, rate = load_audio(path)
    report = (lambda *_: None) if args.text else (lambda p, m: emit("progress", stage="analyzing", percent=p, message=m))
    result = analyze(audio, rate, report)
    if args.text:
        print(timeline(result))
    else:
        emit("completed", **result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
