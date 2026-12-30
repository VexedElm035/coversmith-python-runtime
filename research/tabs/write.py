"""Tempo grid and output files: JSON, text tab and Guitar Pro."""
from __future__ import annotations

import json

import guitarpro as gp
import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

from listen import load

NAMES = "C C# D D# E F F# G G# A A# B".split()


def beats(project, notes, rate=22050, hop=256, span=24.0):
    """Beat times for the whole song, its tempo, and whether that is steady.

    Finds the tempo whose beats, eighths and sixteenths line up best with the
    attacks inside 24-second windows, then follows its phase from window to
    window, so slow drift is allowed.
    """
    fps = rate / hop
    attacks = 0
    for role in ("drums", "guitar"):
        x = librosa.onset.onset_strength(y=load(project, "mono", rate, role), sr=rate, hop_length=hop)
        x = np.maximum(0, x - uniform_filter1d(x, int(fps)))
        attacks = attacks + x / (np.sqrt(np.maximum(0, uniform_filter1d(x ** 2, int(8 * fps)))) + 0.1 * x.std() + 1e-9)
    size = int(span * fps)
    starts = np.arange(0, max(1, len(attacks) - size), size // 4)
    window = np.hanning(size)
    pieces = np.stack([np.pad(attacks[s:s + size], (0, max(0, size - len(attacks[s:s + size])))) * window for s in starts])
    time = np.arange(size) / fps

    def strength(bpm, multiple):
        return pieces @ np.exp(-2j * np.pi * time * bpm / 60 * multiple)

    tempos = np.arange(60, 180, 0.25)
    total = pieces.sum(1) + 1e-9
    fit = np.array([sum(w * np.mean(np.abs(strength(b, m)) / total) for m, w in ((1, 1.0), (2, 0.8), (4, 0.8)))
                    for b in tempos]) * np.exp(-0.5 * (np.log2(tempos / 110) / 0.9) ** 2)
    best = tempos[fit.argmax()]
    fine = np.arange(best - 0.3, best + 0.301, 0.02)
    bpm = fine[np.argmax([np.sum(np.abs(strength(b, 4)) + np.abs(strength(b, 2))) for b in fine])]

    # Phase of the sixteenths in each window, continued without jumps.
    z = strength(bpm, 4)
    phase = -np.angle(z * np.exp(-2j * np.pi * starts / fps * bpm / 60 * 4)) / (2 * np.pi)
    smooth = [phase[0]]
    for p in phase[1:]:
        smooth.append(smooth[-1] + (p - smooth[-1] + 0.5) % 1 - 0.5)
    smooth = median_filter(np.array(smooth), 5, mode="nearest")
    middle = (starts + size / 2) / fps
    period = 15 / bpm  # One sixteenth.
    count = int(len(attacks) / fps / period) + 40
    slots = np.arange(-16, count) * period
    slots = slots + np.interp(slots, middle, smooth) * period
    drift = float(np.ptp(smooth))

    level = maximum_filter1d(attacks, 5)
    hit = lambda at: np.interp(at * fps, np.arange(len(level)), level, left=0, right=0)
    if drift < 0.6:
        # Which of the four sixteenths is the beat.
        times = slots[int(np.argmax([hit(slots[i::4]).mean() for i in range(4)]))::4]
    else:
        # Played without a click: measure the tempo every 3 s, then follow it.
        short = int(10 * fps)
        near = bpm * np.arange(0.94, 1.0601, 0.0025)
        curve = []
        shape = np.hanning(short)
        for s in range(0, max(1, len(attacks) - short), int(3 * fps)):
            piece = attacks[s:s + short] * shape[:len(attacks[s:s + short])]
            t = np.arange(len(piece)) / fps
            curve.append(near[np.argmax([sum(abs(piece @ np.exp(-2j * np.pi * t * b / 60 * m)) for m in (1, 2, 4)) for b in near])])
        curve = median_filter(np.array(curve), 5, mode="nearest")
        local = np.interp(np.arange(len(attacks)) / fps, np.arange(len(curve)) * 3 + 5, curve)
        _, frames = librosa.beat.beat_track(onset_envelope=attacks, sr=rate, hop_length=hop, bpm=local, tightness=300, trim=False)
        times = frames / fps
        times = np.convolve(np.pad(times, 1, mode="reflect", reflect_type="odd"), [0.25, 0.5, 0.25], "valid")
        bpm = 60 / np.median(np.diff(times))
        step = 60 / bpm
        times = np.concatenate([np.arange(times[0] - step, -step, -step)[::-1], times, times[-1] + step * np.arange(1, 9)])
    # 1 or below would mean the grid is no better than chance.
    inner = times[(times > 0) & (times < len(level) / fps)][:-1]
    quarter = np.diff(times).mean() / 4
    beats.contrast = float(hit(inner).mean() / np.mean([hit(inner + quarter * k).mean() for k in (0.5, 1.5, 2.5, 3.5)]))

    # Which beat starts a bar: chords change there most often.
    where = np.clip(np.searchsorted(times, notes[:, 0] + 0.04) - 1, 0, len(times) - 1)
    chroma = np.zeros((len(times), 12))
    np.add.at(chroma, (where, notes[:, 1].astype(int) % 12), notes[:, 3])
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 0.5
    change = np.r_[0, 1 - (chroma[1:] * chroma[:-1]).sum(1)]
    bar = int(np.argmax([change[i::4].mean() for i in range(4)]))
    times = times[bar:]
    # Drop whole empty bars before the recording starts.
    times = times[4 * max(0, int(np.searchsorted(times, 0) - 1) // 4):]
    return times, bpm, drift < 0.6


def grid(notes, places, times):
    """{(bar, sixteenth): {string: (fret, confidence)}} in 4/4."""
    cells = {}
    slots = np.round(np.interp(notes[:, 0], times, np.arange(len(times))) * 4).astype(int)
    for slot, note, (string, fret) in zip(slots, notes, places):
        if string >= 0:
            cell = cells.setdefault((slot // 16, slot % 16), {})
            if string not in cell or cell[string][1] < note[3]:
                cell[int(string)] = (int(fret), float(note[3]))
    return cells


def text(cells, times, tuning, title, per_line=2):
    lines, last = [title, ""], max((b for b, _ in cells), default=-1)
    labels = [f"{NAMES[p % 12]:<2}" for p in tuning]
    for first in range(0, last + 1, per_line):
        bars = range(first, min(first + per_line, last + 1))
        if not any((b, s) in cells for b in bars for s in range(16)):
            continue
        at = times[min(first * 4, len(times) - 1)]
        lines.append(f"[{int(at // 60)}:{at % 60:04.1f}] bar {first + 1}")
        for string in range(5, -1, -1):
            row = labels[string] + "|"
            for b in bars:
                row += "".join(str(cells.get((b, s), {}).get(string, ("-",))[0]).ljust(3, "-") for s in range(16)) + "|"
            lines.append(row)
        doubt = "".join("".join(("?" if (b, s) in cells and np.mean([c for _, c in cells[b, s].values()]) < 0.35 else " ").ljust(3)
                                for s in range(16)) + " " for b in bars)
        lines += ["   " + doubt.rstrip(), ""]
    return "\n".join(lines)


def guitar_pro(cells, tuning, tempo, title, path):
    # The format only stores Western European text.
    plain = title.encode("cp1252", "ignore").decode("cp1252").strip()
    song = gp.Song(title=plain, tempo=int(round(tempo)))
    track = song.tracks[0]
    track.name = "Guitar (automatic)"
    track.strings = [gp.GuitarString(i + 1, int(p)) for i, p in enumerate(reversed(tuning))]
    track.channel.instrument = 27
    last = max((b for b, _ in cells), default=0)
    while len(song.measureHeaders) <= last:
        header = gp.MeasureHeader(number=len(song.measureHeaders) + 1,
                                  start=960 + 3840 * len(song.measureHeaders))
        song.measureHeaders.append(header)
        track.measures.append(gp.Measure(track, header))
    lengths = [(16, 1, False), (12, 2, True), (8, 2, False), (6, 4, True), (4, 4, False), (3, 8, True), (2, 8, False), (1, 16, False)]
    for b, measure in enumerate(track.measures):
        voice = measure.voices[0]
        voice.beats.clear()
        starts = [s for s in range(16) if (b, s) in cells]
        position = 0
        while position < 16:
            following = next((s for s in starts if s > position), 16)
            size, value, dotted = next(x for x in lengths if x[0] <= following - position)
            notes = cells.get((b, position))
            beat = gp.Beat(voice, status=gp.BeatStatus.normal if notes else gp.BeatStatus.rest,
                           duration=gp.Duration(value=value, isDotted=dotted),
                           start=measure.header.start + position * 240)
            for string, (fret, _) in sorted((notes or {}).items(), reverse=True):
                beat.notes.append(gp.Note(beat, value=fret, string=6 - string, type=gp.NoteType.normal))
            voice.beats.append(beat)
            position += size
    gp.write(song, str(path), version=(5, 1, 0))


def save(folder, title, notes, places, tuning, tuning_name, times, tempo, even):
    folder.mkdir(parents=True, exist_ok=True)
    cells = grid(notes, places, times)
    data = {"title": title, "tuning": [int(p) for p in tuning], "tuningName": tuning_name, "tempo": round(float(tempo), 2),
            "steadyTempo": even, "beats": np.round(times, 3).tolist(),
            "notes": [{"seconds": round(float(t), 3), "length": round(float(d), 3), "midi": int(m), "string": int(s),
                       "fret": int(f), "confidence": round(float(c), 2)}
                      for (t, m, d, c), (s, f) in zip(notes, places) if s >= 0]}
    (folder / "tab.json").write_text(json.dumps(data, ensure_ascii=False))
    head = f"{title}\n{tuning_name}, about {tempo:.0f} BPM. Columns are sixteenths; ? marks doubtful notes."
    (folder / "tab.txt").write_text(text(cells, times, tuning, head))
    guitar_pro(cells, tuning, tempo, title, folder / "tab.gp5")
    return data
