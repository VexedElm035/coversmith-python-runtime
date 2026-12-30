"""Guitar stem of a Coversmith project -> tab.

  transcribe.py --test  TABBED_PROJECT...   score each song, trained on the others
  transcribe.py --train TABBED_PROJECT...   save the judge used below
  transcribe.py PROJECT...                  write tab.json, tab.txt and tab.gp5
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

from evaluate import inside, match, rates, score, truth
from frets import TUNINGS, find_tuning, finger
from judge import candidates, judged, labelled, train
from listen import ROOT, WEIGHTS

USE = ("gaps", "fl", "basic", "riffs")
THRESHOLD = 0.15  # Scores are flat between 0.1 and 0.25.
JUDGE = WEIGHTS / "judge.joblib"
OUTPUT = ROOT / ".build/tab-output"


def transcribe(project, model, threshold=THRESHOLD, use=USE):
    notes = judged(model, *candidates(project, use), threshold)
    name, _ = find_tuning(notes)
    return notes, finger(notes, TUNINGS[name])[0], name


def tab_score(tab, notes, places, tuning):
    """As the note score, but the string must be right as well."""
    actual = {}
    for t, midi, string, _ in truth(tab):
        actual.setdefault((round(t, 3), int(midi)), set()).add(int(string))
    keys = np.array(sorted(actual))
    kept = inside(tab, np.c_[notes[:, :2], np.arange(len(notes)), notes[:, 3]])
    pairs = match(keys, kept)
    right = sum(places[int(kept[j, 2]), 0] >= 0 and
                tuning[places[int(kept[j, 2]), 0]] in actual[round(keys[i, 0], 3), int(keys[i, 1])] for i, j in pairs)
    return right / max(len(pairs), 1), rates(right, len(keys), len(kept))[2]


def test(projects):
    from reference import reference

    tabs = {p: reference(p) for p in projects}
    sets = {p: labelled(p, tabs[p], USE) for p in projects}
    for p in projects:
        model = train([sets[o] for o in projects if o != p])
        notes, places, name = transcribe(p, model)
        near, loose = score(tabs[p], notes), score(tabs[p], notes, 0.1)
        strings, whole = tab_score(tabs[p], notes, places, TUNINGS[name])
        real = next((n for n, t in TUNINGS.items() if list(t) == tabs[p]["tuning"]), "?")
        print(f"{Path(p).stem}\n  notes: precision {near[0]:.2f} recall {near[1]:.2f} F1 {near[2]:.2f} (within 100 ms: {loose[2]:.2f})"
              f"\n  string right for {strings:.0%} of the found notes, F1 with string {whole:.2f}\n  tuning {name}, tab says {real}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--test":
        test(sys.argv[2:])
    elif sys.argv[1] == "--train":
        from reference import reference
        joblib.dump(train([labelled(p, reference(p), USE) for p in sys.argv[2:]]), JUDGE)
    else:
        from write import beats, save
        judge = joblib.load(JUDGE)
        for project in sys.argv[1:]:
            notes, places, name = transcribe(project, judge)
            times, tempo, even = beats(project, notes)
            title = Path(project).stem
            save(OUTPUT / title, title, notes, places, TUNINGS[name], name, times, tempo, even)
            print(f"{title}: {len(notes)} notes, {name}, {tempo:.1f} BPM{'' if even else ' (drifting)'}, beat contrast {beats.contrast:.2f} -> {OUTPUT / title}")
