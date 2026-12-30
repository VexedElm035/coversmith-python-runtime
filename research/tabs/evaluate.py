"""Score heard notes against the trusted tabs."""
from __future__ import annotations

import numpy as np

from listen import FPS, LOW


def decode(onset, frame, threshold=0.3, frame_threshold=0.1, low=28, high=93):
    """Notes [seconds, midi, seconds held, confidence], in time order."""
    before, after = np.roll(onset, 1, 0), np.roll(onset, -1, 0)
    times, keys = np.nonzero((onset >= threshold) & (onset >= before) & (onset > after))
    notes = []
    for key in np.unique(keys):
        if not low <= key + LOW <= high:
            continue
        starts = times[keys == key]
        # One attack can leave two peaks; keep the stronger within 50 ms.
        kept = []
        for t in starts:
            if kept and t - kept[-1] < 5:
                if onset[t, key] > onset[kept[-1], key]:
                    kept[-1] = t
            else:
                kept.append(t)
        silent = np.flatnonzero(frame[:, key] < frame_threshold)
        for t, following in zip(kept, kept[1:] + [len(onset)]):
            i = np.searchsorted(silent, t + 5)
            end = min(following, silent[i] if i < len(silent) else len(onset))
            notes.append((t / FPS, key + LOW, max(end - t, 5) / FPS, onset[t, key]))
    return np.array(sorted(notes)).reshape(-1, 4)


def match(reference, heard, window=0.05, octave=False):
    """Pairs of (reference index, heard index): same pitch, close in time."""
    pairs = []
    fold = (lambda x: x % 12) if octave else (lambda x: x)
    a, b = fold(reference[:, 1]), fold(heard[:, 1])
    for pitch in np.intersect1d(a, b):
        i, j = np.flatnonzero(a == pitch), np.flatnonzero(b == pitch)
        m = n = 0
        while m < len(i) and n < len(j):
            gap = heard[j[n], 0] - reference[i[m], 0]
            if abs(gap) <= window:
                pairs.append((i[m], j[n])); m += 1; n += 1
            elif gap < 0:
                n += 1
            else:
                m += 1
    return pairs


def rates(hits, reference, heard):
    p, r = hits / max(heard, 1), hits / max(reference, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def truth(tab):
    """Reference notes [seconds, midi, string, fret] in the bars that align."""
    keep = tab["sure"][tab["notes"][:, 4].astype(int)]
    notes = np.c_[tab["times"], tab["notes"][:, 1:4]][keep]
    return notes[np.lexsort((notes[:, 1], notes[:, 0]))]


def inside(tab, heard):
    """Only the heard notes that fall in the bars being scored."""
    bar = np.searchsorted(tab["seconds"], heard[:, 0] + 0.03, side="right") - 1
    ok = (bar >= 0) & (bar < len(tab["sure"]))
    ok[ok] = tab["sure"][bar[ok]]
    return heard[ok]


def score(tab, heard, window=0.05, octave=False):
    notes = truth(tab)
    # Two guitars in unison sound as one note.
    _, first = np.unique(np.round(notes[:, :2], 3), axis=0, return_index=True)
    notes = notes[first]
    notes, heard = notes[notes[:, 0].argsort()], inside(tab, heard)
    return rates(len(match(notes, heard, window, octave)), len(notes), len(heard))
