"""Heard pitches -> strings and frets: the easiest route for the left hand."""
from __future__ import annotations

from itertools import product

import numpy as np

STANDARD = np.array([40, 45, 50, 55, 59, 64])
TUNINGS = {"E standard": STANDARD}
for name, down in (("Eb", 1), ("D", 2), ("C#", 3), ("C", 4), ("B", 5)):
    TUNINGS[name + " standard"] = STANDARD - down
for name, down in (("D", 0), ("C#", 1), ("C", 2), ("B", 3)):
    TUNINGS["Drop " + name] = STANDARD - down - np.array([2, 0, 0, 0, 0, 0])

# stretch, height on the neck, open string, skipped string, hand move, changing
# the string of a pitch that was just played, extra finger
# Found by random search on the trusted tabs.
WEIGHTS = np.array([0.756, 0.032, -0.504, 0.689, 0.709, 0.052, 0.13])


def groups(notes, gap=0.035):
    """Notes that start together, as lists of indices."""
    out = []
    for i in range(len(notes)):
        if out and notes[i, 0] - notes[out[-1][0], 0] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def shapes(pitches, tuning, weights, frets=22, keep=24, memory={}):
    """Cheapest ways to hold these pitches: [(cost, strings, frets, hand)]."""
    key = (tuple(pitches), tuple(tuning), tuple(weights))
    if key in memory:
        return memory[key]
    stretch, height, opened, skipped, _, _, finger = weights
    options = [[(s, int(p - tuning[s])) for s in range(6) if 0 <= p - tuning[s] <= frets] for p in pitches]
    found = []
    for choice in product(*options):
        strings = [s for s, _ in choice]
        if len(set(strings)) < len(strings):
            continue
        held = [f for _, f in choice if f]
        span = max(held) - min(held) if held else 0
        if span > (4 if held and min(held) < 7 else 5):
            continue
        # A barre covers the lowest fret with one finger.
        fingers = len([f for f in held if f > min(held)]) + 1 if held else 0
        if fingers > 4:
            continue
        cost = (stretch * span + height * (np.mean(held) if held else 0) + opened * (len(choice) - len(held))
                + skipped * (max(strings) - min(strings) + 1 - len(strings)) + finger * max(0, fingers - 1) * 0.3)
        if held and len(held) < len(choice):  # Open strings go with low frets.
            cost += 0.25 * max(0, min(held) - 5)
        found.append((float(cost), tuple(strings), tuple(f for _, f in choice), min(held) if held else None))
    found.sort(key=lambda x: x[0])
    memory[key] = found[:keep]
    return memory[key]


def finger(notes, tuning, weights=WEIGHTS):
    """(string 0 = lowest, fret) per note; -1 where a note cannot be played.
    Also returns the average cost per group, to compare tunings."""
    tuning = np.asarray(tuning)
    result = np.full((len(notes), 2), -1)
    steps, lost = [], 0
    for group in groups(notes):
        # Drop the least certain note until a hand can hold the rest.
        group = sorted({int(notes[i, 1]): i for i in sorted(group, key=lambda i: notes[i, 3])}.values(),
                       key=lambda i: -notes[i, 3])[:6]
        while group:
            ordered = sorted(group, key=lambda i: notes[i, 1])
            options = shapes([int(notes[i, 1]) for i in ordered], tuning, weights)
            if options:
                break
            group = group[:-1]
            lost += 1
        if group:
            steps.append((notes[ordered[0], 0], ordered, options))
    if not steps:
        return result, np.inf
    move, swap = weights[4], weights[5]
    # State: a shape plus where the hand is (open strings leave it in place).
    states = [(o[0], [k], o[3] if o[3] is not None else 3, dict(zip([int(notes[i, 1]) for i in steps[0][1]], o[1])))
              for k, o in enumerate(steps[0][2])]
    for (before, _, _), (now, ordered, options) in zip(steps, steps[1:]):
        haste = 1 / (0.35 + min(now - before, 2.0))
        pitches = [int(notes[i, 1]) for i in ordered]
        fresh = []
        for k, (cost, strings, _, hand) in enumerate(options):
            best = None
            for total, trail, place, held in states:
                target = place if hand is None else hand
                away = abs(target - place)
                price = total + move * haste * max(0, away - 1) + 0.05 * min(away, 1)
                price += swap * sum(held.get(p, s) != s for p, s in zip(pitches, strings))
                if best is None or price < best[0]:
                    best = (price, trail, target)
            fresh.append((best[0] + cost, best[1] + [k], best[2], dict(zip(pitches, strings))))
        states = fresh
        if len(states[0][1]) > 400:  # Settle the distant past to stay fast.
            best = min(states, key=lambda s: s[0])
            states = [s for s in states if s[1][:300] == best[1][:300]]
    total, trail, *_ = min(states, key=lambda s: s[0])
    for (_, ordered, options), k in zip(steps, trail):
        for i, s, f in zip(ordered, options[k][1], options[k][2]):
            result[i] = s, f
    return result, (total + 4 * lost) / len(steps)


def find_tuning(notes, limit=900):
    """Most comfortable tuning. Notes below its lowest string count heavily."""
    sample = notes[np.argsort(-notes[:, 3])[:limit]]
    sample = sample[sample[:, 0].argsort()]
    costs = {}
    for name, tuning in TUNINGS.items():
        # Open strings are what gives a tuning away, so reward them.
        weights = WEIGHTS.copy()
        weights[2] = -0.5
        costs[name] = finger(sample, tuning, weights)[1] + 6 * np.mean(sample[:, 1] < tuning[0])
        # A dropped string is only believable if its two extra notes are played.
        if name.startswith("Drop") and np.mean((sample[:, 1] >= tuning[0]) & (sample[:, 1] < tuning[0] + 2)) < 0.02:
            costs[name] += 0.3
    return min(costs, key=costs.get), costs
