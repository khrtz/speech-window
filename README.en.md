# Speech Window

[日本語](README.md) · [CI](https://github.com/khrtz/speech-window/actions/workflows/ci.yml) · [Releases](https://github.com/khrtz/speech-window/releases)

![A synthetic PCM waveform, its detected intervals, and the final clips split near low-energy samples.](docs/overview.png)

Turn voice activity detections into sample-accurate windows for ASR or speech dataset preparation. Short gaps can be merged, long regions can be split at quiet points, and context padding counts toward the hard clip-length limit.

## Install

Python 3.10 or newer. NumPy is the only runtime dependency.

```sh
python -m pip install https://github.com/khrtz/speech-window/releases/download/v0.1.0/speech_window-0.1.0-py3-none-any.whl
```

## Quickstart

```python
from speech_window import Span, plan_segments

clips = plan_segments(
    160_000,
    [Span(8_000, 44_000), Span(46_000, 100_000)],
    merge_gap=3_200,
    min_samples=16_000,
    max_samples=64_000,
    pad=1_600,
    cut_costs={48_000: 0.02, 56_000: 0.17},
)
print([(span.start, span.end) for span in clips])
# [(6400, 48000), (48000, 101600)]
```

Supply VAD detections as half-open, integer sample spans `[start, end)`. Output spans can be passed directly to `pcm[start:end]`. For mono PCM, `rms_cut_costs(pcm, hop_samples=320, window_samples=640)` scores candidate cuts every 20 ms over 40 ms windows at 16 kHz.

- The planner merges overlapping or touching spans and spans separated by at most `merge_gap`. Merged spans shorter than `min_samples` are dropped.
- It uses the minimum number of chunks required by `max_samples`. Each cut chooses the cheapest feasible candidate, with a balanced fallback when none is available. It relaxes the post-split minimum only when strictly necessary to cover the merged span while respecting the maximum.
- Padding extends the outer edges of the merged region. It stays in bounds, avoids overlapping clips, and counts toward `max_samples`.

Audio I/O, VAD, and transcription are supplied by the caller. RMS identifies low-energy positions heuristically. Word boundaries require timing from an aligner or recognizer.

## Demo and tests

Run [the synthetic PCM demo](examples/demo.py) to reproduce the spans in the graphic.

```sh
python -m pip install -e ".[test]"
python examples/demo.py
python -m pytest
```

[MIT License](LICENSE)
