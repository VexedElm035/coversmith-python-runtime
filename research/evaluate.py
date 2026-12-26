"""Two checks closer to real use than single clips.

    python research/evaluate.py sections            songs with known changes
    python research/evaluate.py stems a.mp3 b.mp3   known effects added to real stems
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "research")]
import clips  # noqa: E402
import tone_analyzer as ta  # noqa: E402

SOUNDS = {
    "clean": {"reverb": {"enabled": True, "mix": 0.2}},
    "chorus": {"chorus": {"enabled": True, "mode": "vintage", "mix": 0.5}, "reverb": {"enabled": True, "mix": 0.3}},
    "drive": {"overdrive": {"enabled": True, "drive": 0.5}},
    "metal": {"distortion": {"enabled": True, "mode": "metal", "gain": 0.6}},
    "lead": {"distortion": {"enabled": True, "gain": 0.5}, "delay": {"enabled": True, "timeMs": 410, "mix": 0.3}},
}


def song(seed):
    """Four sounds in the order A B A C, 16 seconds each."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.choice(list(SOUNDS), 3, replace=False)
    order = [a, a, a, a] if seed % 4 == 0 else [a, b, a, c]
    level = {name: rng.uniform(0.7, 1.3) for name in SOUNDS}
    parts = [clips.make_clip(seed * 10 + i, 16.0, SOUNDS[s])[0] * level[s] for i, s in enumerate(order)]
    audio = np.concatenate(parts)
    found = ta.refine_cuts(audio, clips.RATE, ta.split_sections(*ta.frame_vectors(audio, clips.RATE)))
    truth = [16 * i for i in range(1, 4) if order[i] != order[i - 1]]
    cuts = [round(start, 2) for start, _, _ in found[1:]]
    hits = sum(any(abs(t - c) <= 2 for c in cuts) for t in truth)
    return order, truth, cuts, hits, "".join(chr(65 + t) for *_, t in found)


def added(job):
    path, index = job
    audio, rate = ta.load_audio(Path(path))
    sections = ta.split_sections(*ta.frame_vectors(audio, rate))
    longest = sorted(sections, key=lambda s: s[0] - s[1])[index]
    piece = audio[longest[0] * rate // 2:min(longest[1], longest[0] + 60) * rate // 2]
    piece = piece * 0.3 / (np.max(np.abs(piece)) + 1e-9)
    tests = {
        "as is": {},
        "+delay 317 ms": {"delay": {"enabled": True, "timeMs": 317, "mix": 0.25, "feedback": 0.3}},
        "+tremolo 6.3 Hz": {"tremolo": {"enabled": True, "rateHz": 6.3, "depth": 0.6}},
        "+chorus": {"chorus": {"enabled": True, "mode": "vintage", "mix": 0.5, "depth": 0.6}},
        "+phaser": {"phaser": {"enabled": True, "depth": 0.8}},
        "+reverb": {"reverb": {"enabled": True, "type": "hall", "mix": 0.4}},
        "+distortion": {"distortion": {"enabled": True, "gain": 0.6}},
    }
    lines = [f"{Path(path).stem} {longest[0] // 120}:{longest[0] // 2 % 60:02d}"]
    for name, pedals in tests.items():
        result = clips.through_mp3(clips.render(piece, pedals, False)) if pedals else piece
        m = ta.measure(result, rate, [(0, len(result) / rate)])
        import json
        model = json.loads(ta.MODEL_PATH.read_text())
        p = {k: ta.probability(model, k, m["features"]) for k in model["effects"]}
        lines.append(f"  {name:16s} drive {p['drive']:.2f} heavy {p['heavy']:.2f} movement {p['movement']:.2f} reverb {p['reverb']:.2f}"
                     f" | echo {m['echo']['score']:5.1f} {m['echo']['ms']:4.0f} ms | tremolo {m['tremolo']['score']:.2f} {m['tremolo']['hz']:.1f} Hz")
    return "\n".join(lines)


def main():
    if sys.argv[1] == "sections":
        with ProcessPoolExecutor(2) as pool:
            results = list(pool.map(song, range(1, 17)))
        for order, truth, cuts, hits, tones in results:
            print(f"{' '.join(order):30s} changes {truth}  found {cuts}  {tones}")
        errors = [min((c - t for c in r[2]), key=abs, default=99) for r in results for t in r[1]]
        errors = [e for e in errors if abs(e) <= 2]
        print("timing errors (s):", *[f"{e:+.2f}" for e in errors])
        total, hits = sum(len(r[1]) for r in results), sum(r[3] for r in results)
        print(f"found {hits} of {total} changes, {sum(len(r[2]) for r in results) - hits} extra cuts")
    else:
        with ProcessPoolExecutor(2) as pool:
            print("\n".join(pool.map(added, [(p, i) for p in sys.argv[2:] for i in (0, 1)])))


if __name__ == "__main__":
    main()
