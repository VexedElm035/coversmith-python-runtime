"""Decides which candidate notes are real.

Every model proposes notes generously. A small classifier, trained on the
trusted tabs, then weighs what all models heard, whether the same note comes
back when the riff repeats, and whether it is only an overtone.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from evaluate import decode, inside, match, truth
from listen import FPS, LOW, listen


def repeats(activity, seconds=4.0, most=8, least=0.45):
    """What the same riff shows elsewhere: (average activity, number of repeats).

    Works on time shifts alone, so it needs neither a tempo nor bar lines.
    """
    keys = np.flatnonzero(activity.max(0) > 0.2)
    size, hop, half = int(seconds * FPS / 2), int(seconds * FPS / 4), 2
    small = uniform_filter1d(maximum_filter1d(activity[:, keys], 5, axis=0), 3, axis=0)[::half]
    n = len(small)
    length = 2 ** int(np.ceil(np.log2(n + size)))
    spectrum = np.fft.rfft(small, length, axis=0)
    energy = np.concatenate([[0], np.cumsum((small ** 2).sum(1))])
    norms = np.sqrt(np.maximum(energy[np.minimum(np.arange(n) + size, n)] - energy[:n], 0)) + 0.5
    wide = maximum_filter1d(activity, 5, axis=0)
    total, count, weight = np.zeros_like(activity), np.zeros(len(activity)), np.zeros(len(activity))
    for start in range(0, n - size, hop):
        patch = small[start:start + size]
        if norms[start] < 1.0:
            continue
        sim = np.fft.irfft((spectrum * np.conj(np.fft.rfft(patch, length, axis=0))).sum(1), length)[:n - size]
        sim = sim / (norms[start] * norms[:n - size])
        sim[max(0, start - FPS // half):start + FPS // half] = 0
        found = []
        while len(found) < most:
            i = int(sim.argmax())
            if sim[i] < least:
                break
            found.append((i, sim[i]))
            sim[max(0, i - FPS // half):i + FPS // half] = 0
        a, b = start * half, (start + size) * half
        weight[a:b] += 1
        count[a:b] += len(found)
        if found:
            stack = sum(s * wide[i * half:i * half + b - a] for i, s in found)
            total[a:b] += stack / sum(s for _, s in found)
    return total / np.maximum(weight, 1)[:, None], count / np.maximum(weight, 1)


def candidates(project, use=("gaps", "fl", "basic", "riffs")):
    """(notes, features). Notes are [seconds, midi, held, 0]."""
    heard = {m: listen(project, m) for m in ("gaps", "fl", "basic")}
    size = min(len(x[0]) for x in heard.values())
    onset = {m: x[0][:size] for m, x in heard.items()}
    frame = {m: x[1][:size] for m, x in heard.items()}
    if "sides" in use:
        for side in ("left", "right"):
            a, b = listen(project, "gaps", side)
            onset[side], frame[side] = a[:size], b[:size]
    sharp = [m for m in ("gaps", "fl", "left", "right") if m in onset]
    blend = np.mean([maximum_filter1d(onset[m], 3, axis=0) for m in sharp], axis=0)
    notes = decode(blend, np.mean([frame[m] for m in sharp], axis=0), 0.07)
    t, k = np.round(notes[:, 0] * FPS).astype(int), notes[:, 1].astype(int) - LOW

    def at(x, shift=0, reach=2):
        wide = maximum_filter1d(x, 2 * reach + 1, axis=0)
        key = k + shift
        return np.where((key >= 0) & (key < 88), wide[t, np.clip(key, 0, 87)], 0)

    columns = [k + LOW, at(blend), at(blend, 0, 15) - at(blend)]
    for m in onset:
        if m in ("gaps", "fl", "basic") and m not in use:
            continue
        columns += [at(onset[m], 0, 4)]
        after = np.clip(t + 5, 0, size - 1)
        columns += [np.mean([frame[m][np.clip(t + d, 0, size - 1), k] for d in (3, 8, 15)], axis=0),
                    frame[m][np.clip(t - 5, 0, size - 1), k]]
    for shift in (-24, -19, -12, -7, -1, 1, 7, 12, 19):  # Overtones and neighbours.
        columns.append(at(blend, shift, 3))
    rank = blend[t].argsort(1).argsort(1)
    columns += [87 - rank[np.arange(len(k)), k], blend[t].sum(1), notes[:, 2]]
    if "riffs" in use:
        support, count = repeats(blend)
        columns += [at(support, 0, 1), count[t], at(support, 0, 1) - at(blend, 0, 2)]
        # How usual this pitch is within 8 seconds.
        near = uniform_filter1d((blend > 0.3).astype(np.float32), 16 * FPS // 2, axis=0) * 800
        columns.append(near[t, k])
    return notes, np.column_stack(columns).astype(np.float32)


def labelled(project, tab, use):
    notes, x = candidates(project, use)
    kept = inside(tab, np.c_[notes[:, :2], np.arange(len(notes)), notes[:, 3]])
    index = kept[:, 2].astype(int)
    y = np.zeros(len(notes))
    # The tab's bar lines are only accurate to a few hundredths of a second.
    for _, j in match(truth(tab), kept, 0.08):
        y[index[j]] = 1
    return x[index], y[index]


def train(sets):
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y = np.concatenate([a for a, _ in sets]), np.concatenate([b for _, b in sets])
    weight = np.concatenate([np.full(len(b), 1 / np.sqrt(len(b))) for _, b in sets])
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=12,
                                           min_samples_leaf=60, l2_regularization=5, random_state=0)
    return model.fit(x, y, sample_weight=weight / weight.mean())


def judged(model, notes, x, threshold):
    sure = model.predict_proba(x)[:, 1]
    keep = sure >= threshold
    return np.c_[notes[keep, :3], sure[keep]]
