"""Plan clip boundaries over synthetic PCM and precomputed VAD spans."""

import numpy as np

from speech_window import Span, plan_segments, rms_cut_costs

RATE = 16_000
DETECTIONS = [Span(4000, 27000), Span(30000, 90000), Span(100000, 120000)]


def example():
    samples = np.arange(8 * RATE)
    envelope = np.zeros(len(samples))
    for span in DETECTIONS:
        time = samples[span.start : span.end] / RATE
        envelope[span.start : span.end] = 0.25 + 0.35 * np.sin(13 * time) ** 2
    for dip in (31_680, 59_520):
        envelope *= 1 - 0.97 * np.exp(-((samples - dip) / 900) ** 2)
    mono = envelope * np.sin(2 * np.pi * samples * 210 / RATE)
    costs = rms_cut_costs(mono, hop_samples=320, window_samples=640)
    segments = plan_segments(
        len(mono), DETECTIONS, min_samples=RATE, max_samples=2 * RATE,
        merge_gap=RATE // 4, pad=RATE // 10, cut_costs=costs,
    )
    return mono, segments


if __name__ == "__main__":
    _, segments = example()
    for span in segments:
        print(f"[{span.start / RATE:.3f}, {span.end / RATE:.3f}) s")
