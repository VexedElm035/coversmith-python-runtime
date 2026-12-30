"""Trusted Guitar Pro tab -> notes placed on the recording's timeline.

The alignment only looks at the audio (rises in energy at each pitch class), never at a
transcription model, so it cannot favour the model being scored.
"""
from __future__ import annotations

from pathlib import Path

import guitarpro
import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from listen import load

RATE, HOP = 22050, 256
# Tabs that follow the recording only up to this bar: from there on the audio
# fit of "Autre temps" drops from about 6 to about 1, which is chance.
MATCHES = {"Autre temps (Album version)": 16}
SKIP = ("bass", "drum", "string", "vocal", "voice", "piano", "synth", "key")


def _bar_order(headers):
    """Bars in playing order, following repeats and alternative endings."""
    order, start, turn, i = [], 0, 1, 0
    while i < len(headers):
        h = headers[i]
        if h.isRepeatOpen and i != start:
            start, turn = i, 1
        if not h.repeatAlternative or h.repeatAlternative >> (turn - 1) & 1:
            order.append(i)
            if h.repeatClose > 0:
                if turn <= h.repeatClose:
                    turn += 1
                    i = start
                    continue
                start, turn = i + 1, 1
        i += 1
    return order


def read_tab(path):
    """dict with notes [quarter, midi, string, fret, bar], bars, tempo, tuning."""
    song = guitarpro.parse(str(path))
    tracks = [t for t in song.tracks if not t.isPercussionTrack and len(t.strings) >= 6
              and not any(word in t.name.lower() for word in SKIP)]
    notes, bars, at = [], [], 0.0
    clock, nominal, tempo = 0.0, [], song.tempo
    for index in _bar_order(song.measureHeaders):
        header = song.measureHeaders[index]
        bars.append(at)
        nominal.append(clock)
        changes = [(0, tempo)] + sorted({((beat.start - header.start) / 960, beat.effect.mixTableChange.tempo.value)
                                         for t in song.tracks for voice in t.measures[index].voices for beat in voice.beats
                                         if beat.effect.mixTableChange and beat.effect.mixTableChange.tempo})
        for (a, bpm), (b, _) in zip(changes, changes[1:] + [(header.length / 960, 0)]):
            clock += (b - a) * 60 / bpm
        tempo = changes[-1][1]
        for track in tracks:
            for voice in track.measures[index].voices:
                for beat in voice.beats:
                    for note in beat.notes:
                        if note.type.name == "normal":
                            string = track.strings[note.string - 1].value
                            fret = note.value + track.offset
                            notes.append((at + (beat.start - header.start) / 960, string + fret, string, fret, len(bars) - 1))
        at += header.length / 960
    return {"notes": np.array(sorted(set(notes))), "bars": np.array(bars + [at]), "nominal": np.array(nominal + [clock]), "tempo": song.tempo,
            "tuning": sorted(s.value for s in tracks[0].strings), "tracks": [t.name for t in tracks]}


def _place(project, tab):
    """Seconds for each bar line, plus how clearly each bar was found.

    The recordings follow a click, so the tab keeps its own tempo and only its
    offset may change: rarely by a jump (a bar more or less than the tab), or
    slowly by a few milliseconds per bar.
    """
    audio = load(project, "mono", RATE)
    pitch = np.log1p(50 * np.abs(librosa.cqt(audio, sr=RATE, hop_length=HOP, fmin=librosa.midi_to_hz(36), n_bins=60)))
    rise = np.maximum(0, pitch - np.roll(pitch, 3, axis=1))
    rise = np.stack([rise[k::12].sum(0) for k in range(12)])
    # The rise is compared over 3 frames, so an attack shows about 1 frame late.
    rise = np.roll(rise - rise.mean(0), -1, axis=1)
    # Quiet passages count as much as loud ones.
    power = uniform_filter1d((rise ** 2).mean(0), int(6 * RATE / HOP))
    rise /= np.sqrt(power + 0.02 * power.max())

    def score(speed):
        lines = tab["nominal"] / speed
        offsets = np.arange(-6, 6, HOP / RATE)
        out = np.zeros((len(lines) - 1, len(offsets)))
        for i in range(len(out)):
            notes = tab["notes"][tab["notes"][:, 4] == i]
            if not len(notes):
                continue
            events = np.unique(np.c_[notes[:, 0], notes[:, 1] % 12], axis=0)
            when = np.interp(events[:, 0], tab["bars"], lines)
            frames = np.round((when[:, None] + offsets) * RATE / HOP).astype(int)
            inside = (frames >= 0) & (frames < rise.shape[1])
            out[i] = np.where(inside, rise[events[:, 1].astype(int)[:, None], np.clip(frames, 0, rise.shape[1] - 1)], 0).mean(0)
        return out, offsets, lines

    apart = np.abs(np.subtract.outer(np.arange(1034), np.arange(1034)))

    def track(speed, bars=None):
        local, offsets, lines = score(speed)
        n = len(offsets)
        price = np.where(apart[:n, :n] <= 12, 0.15 * apart[:n, :n], 5.0).astype(np.float32)
        best, back = local[0], []
        for row in local[1:bars]:
            options = best[:, None] - price
            back.append(options.argmax(0))
            best = options.max(0) + row
        k, chosen = int(best.argmax()), []
        for b in back[::-1]:
            chosen.append(k)
            k = int(b[k])
        return best.max(), np.array(chosen + [k])[::-1], local, offsets, lines

    # Coarse search, then fine: a click track matches its written tempo exactly.
    speed = max(np.arange(0.9, 1.101, 0.01), key=lambda x: track(x, 24)[0])
    speed = max(np.arange(speed - 0.01, speed + 0.0101, 0.002), key=lambda x: track(x, 40)[0])
    _, chosen, local, offsets, lines = track(speed)
    fit = (local[np.arange(len(local)), chosen] - local.mean(1)) / (local.std(1) + 1e-9)
    at = lines[:-1] + offsets[chosen]
    return np.append(at, lines[-1] + offsets[chosen[-1]]), fit, speed


def reference(project):
    tab = read_tab(next(Path(project).glob("*.gp5")))
    from listen import CACHE
    cached = CACHE / f"align5-{Path(project).stem}.npz"
    if not cached.exists():
        bars, fit, speed = _place(project, tab)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cached, bars=bars, fit=fit, speed=speed)
    data = np.load(cached)
    tab["seconds"], tab["fit"], tab["speed"] = data["bars"], data["fit"], float(data["speed"])
    tab["times"] = np.interp(tab["notes"][:, 0], tab["bars"], tab["seconds"])
    # Bars whose surroundings (5 bars) clearly match the audio.
    filled = np.bincount(tab["notes"][:, 4].astype(int), minlength=len(tab["fit"])) > 0
    width = np.ones(5)
    around = np.convolve(tab["fit"] * filled, width, "same") / np.maximum(np.convolve(filled, width, "same"), 1)
    tab["sure"] = around > 1.0
    tab["sure"][MATCHES.get(Path(project).stem, len(tab["sure"])):] = False
    return tab


if __name__ == "__main__":
    import sys
    for project in sys.argv[1:]:
        tab = reference(project)
        print(f"{Path(project).stem}: {len(tab['notes'])} notes, {tab['tracks']}, speed x{tab['speed']:.4f}, sure bars {tab['sure'].sum()}/{len(tab['sure'])}")
        offset = tab["seconds"] - tab["nominal"] / tab["speed"]
        print("  bar:offset(fit)", " ".join(f"{i}:{o:.2f}({f:.1f})" for i, (o, f) in enumerate(zip(offset, tab["fit"])) if i % 4 == 0))
