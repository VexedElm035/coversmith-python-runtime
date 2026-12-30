# Guitar tab prototype

Turns the guitar stem of a `.gpractice` project into a tab. Research only: it
is not part of the built runtime. It reads projects and writes to `.build/`.

    python -m venv .build/tab-venv
    .build/tab-venv/bin/pip install -r research/tabs/requirements.txt
    .build/tab-venv/bin/pip install --no-deps basic-pitch==0.4.0

Put `guitar-gaps.pth` and `guitar-fl.pth` from
https://huggingface.co/xavriley/midi-transcription-models (MIT) in
`.build/tab-models`. Then:

    transcribe.py --test  TABBED...    score each song, trained on the others
    transcribe.py --train TABBED...    save the judge
    transcribe.py PROJECT...           write tab.json, tab.txt, tab.gp5

`TABBED` projects contain a trusted `.gp5`.

| File | Role |
| --- | --- |
| `listen.py` | Runs three note models, cached. A few minutes per song on an M1, once. |
| `judge.py` | Picks the real notes; repeats of a riff vote for each other. |
| `frets.py` | Finds the tuning, then the easiest strings and frets. |
| `write.py` | Tempo grid and output files. |
| `reference.py` | Places a trusted tab on the recording, from the audio alone. |
| `evaluate.py` | Note matching and scores. |

## Results (each song scored without training on it)

| Song | Note F1, 50 ms | Note F1, 100 ms | String right |
| --- | --- | --- | --- |
| Sur l'océan couleur de fer | 0.59 | 0.61 | 60% |
| Buried Alive | 0.45 | 0.49 | 57% |
| Autre temps, bars 1-16 | 0.28 | 0.45 | 100% |

- The Autre temps tab differs from the recording (G#3 where F#3 sounds, shorter
  rests), so its score says little.
- Three songs also guided the design choices and fingering weights, so expect
  somewhat less on new songs.
- Riff voting helped every song. Left/right channels as extra evidence did not.
- Known gaps: all guitars land on one tab, 4/4 only, tempo can be doubled, no
  bends, slides, palm mutes or dead notes, and too many notes in distorted
  strumming.
