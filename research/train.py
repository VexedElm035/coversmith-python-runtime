"""Trains runtime/tone_model.json and reports accuracy on clips it never saw.

    python research/train.py [clips] [cache file]

Measuring clips takes most of the time; with a cache file it happens once.
Delete the file after changing the measurements.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "research")]
import clips  # noqa: E402
import tone_analyzer as ta  # noqa: E402


def sample(seed):
    audio, pedals = clips.make_clip(seed)
    m = ta.measure(audio, clips.RATE, [(0.0, len(audio) / clips.RATE)])
    return m["features"], clips.labels(pedals), m["echo"], m["tremolo"], pedals


def fit(x, y, strength):
    x = np.hstack([x, x * x])
    sign = np.where(y, 1.0, -1.0)

    def loss(w):
        z = sign * (x @ w[:-1] + w[-1])
        slope = -sign / (1 + np.exp(np.clip(z, -50, 50)))
        return np.sum(np.logaddexp(0, -z)) + strength * w[:-1] @ w[:-1], np.append(x.T @ slope + 2 * strength * w[:-1], np.sum(slope))

    w = minimize(loss, np.zeros(x.shape[1] + 1), jac=True).x
    return w[:-1], w[-1]


def score(x, model):
    return 1 / (1 + np.exp(-(np.hstack([x, x * x]) @ model[0] + model[1])))


def report(name, truth, guess):
    found = np.sum(truth & guess) / max(1, np.sum(truth))
    false = np.sum(~truth & guess) / max(1, np.sum(~truth))
    print(f"{name:10s} found {found:4.0%} of {np.sum(truth):3d}   false alarms {false:4.0%} of {np.sum(~truth):3d}")


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 480
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    data = json.loads(cache.read_text()) if cache and cache.exists() else []
    if len(data) < count:
        with ProcessPoolExecutor(3) as pool:
            data += pool.map(sample, range(1000 + len(data), 1000 + count), chunksize=4)
        if cache:
            cache.write_text(json.dumps(data))
    data = data[:count]
    names = list(data[0][0])
    x = np.array([[d[0][n] for n in names] for d in data])
    truth = {k: np.array([d[1][k] for d in data]) for k in data[0][1]}
    train = np.arange(count) % 3 != 0
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0) + 1e-6
    x = (x - mean) / scale
    model = {"features": names, "mean": mean.tolist(), "scale": scale.tolist(), "effects": {}}
    print(f"{train.sum()} training clips, {(~train).sum()} test clips")
    for effect in ("drive", "heavy", "movement", "reverb"):
        use = train & (truth["drive"] if effect == "heavy" else True)
        test = ~train & (truth["drive"] if effect == "heavy" else True)
        part = fit(x[use], truth[effect][use], 3.0)
        threshold = 0.5 if effect in ("drive", "heavy") else 0.6
        model["effects"][effect] = {"weights": part[0].tolist(), "bias": float(part[1]), "threshold": threshold}
        report(effect, truth[effect][test], score(x[test], part) > threshold)
    echo = np.array([d[2]["score"] for d in data])
    hits = echo > ta.ECHO_THRESHOLD
    report("delay", truth["delay"], hits)
    errors = [abs(d[2]["ms"] - d[4]["delay"]["timeMs"]) for d, h in zip(data, hits) if h and d[1]["delay"]]
    print(f"           time within 5 ms in {np.mean(np.array(errors) < 5):.0%}")
    print("           scores without delay, 90/97/100%:", np.round(np.quantile(echo[~truth["delay"]], [0.9, 0.97, 1]), 1))
    trem = np.array([d[3]["score"] for d in data])
    hits = (trem > ta.TREMOLO_THRESHOLD) & (np.array([d[3]["depthDb"] for d in data]) > 2)
    report("tremolo", truth["tremolo"], hits)
    errors = [abs(d[3]["hz"] / d[4]["tremolo"]["rateHz"] - 1) for d, h in zip(data, hits) if h and d[1]["tremolo"]]
    print(f"           rate within 5% in {np.mean(np.array(errors) < 0.05):.0%}")
    print("           scores without tremolo, 90/97/100%:", np.round(np.quantile(trem[~truth["tremolo"]], [0.9, 0.97, 1]), 2))
    ta.MODEL_PATH.write_text(json.dumps(model, indent=1) + "\n")


if __name__ == "__main__":
    main()
