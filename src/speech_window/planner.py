"""Constrained speech windows on an integer sample grid."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from operator import index

import numpy as np
from numpy.typing import ArrayLike


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        value = index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True, order=True)
class Span:
    """Half-open sample interval [start, end)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        start = _integer(self.start, "start")
        end = _integer(self.end, "end", start + 1)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


def rms_cut_costs(mono: ArrayLike, *, hop_samples: int, window_samples: int) -> dict[int, float]:
    """Measure local RMS at candidate cuts on a fixed grid across mono PCM."""
    hop = _integer(hop_samples, "hop_samples", 1)
    width = _integer(window_samples, "window_samples", 1)
    array = np.asarray(mono)
    if array.ndim != 1 or np.iscomplexobj(array):
        raise ValueError("mono must be a one-dimensional real PCM array")
    signal = np.asarray(array, dtype=np.float64)
    if not np.isfinite(signal).all():
        raise ValueError("mono must contain finite samples")

    costs = {}
    before = width // 2
    after = width - before
    for position in range(hop, len(signal), hop):
        frame = signal[max(0, position - before) : min(len(signal), position + after)]
        scale = float(np.max(np.abs(frame)))
        if scale == 0:
            costs[position] = 0.0
            continue
        relative = frame / scale
        costs[position] = scale * sqrt(float(np.mean(relative * relative)))
    return costs


def _split(
    region: Span, minimum: int, maximum: int, positions: list[int], costs: Mapping[int, float]
) -> list[Span]:
    length = region.end - region.start
    count = (length + maximum - 1) // maximum
    floor = min(minimum, length // count)
    start = region.start
    pieces = []
    for remaining in range(count - 1, 0, -1):
        low = max(start + floor, region.end - remaining * maximum)
        high = min(start + maximum, region.end - remaining * floor)
        divisor = remaining + 1
        ideal = start + (region.end - start + divisor // 2) // divisor
        first = bisect_left(positions, low)
        last = bisect_right(positions, high)
        cut = min(
            (positions[i] for i in range(first, last)),
            key=lambda point: (costs[point], abs(point - ideal), point),
            default=max(low, min(ideal, high)),
        )
        pieces.append(Span(start, cut))
        start = cut
    pieces.append(Span(start, region.end))
    return pieces


def plan_segments(
    num_samples: int,
    detections: Iterable[Span],
    *,
    max_samples: int,
    min_samples: int = 1,
    merge_gap: int = 0,
    pad: int = 0,
    cut_costs: Mapping[int, float] | None = None,
) -> list[Span]:
    """Merge VAD detections, split at feasible quiet cuts, then add edge context."""
    size = _integer(num_samples, "num_samples")
    minimum = _integer(min_samples, "min_samples", 1)
    maximum = _integer(max_samples, "max_samples", minimum)
    gap = _integer(merge_gap, "merge_gap")
    pad = _integer(pad, "pad")
    costs = {}
    for position, cost in (cut_costs or {}).items():
        position = _integer(position, "cut position", 1)
        if position >= size or not isfinite(cost) or cost < 0:
            raise ValueError("cut costs require interior sample positions and finite nonnegative costs")
        costs[position] = float(cost)
    positions = sorted(costs)

    merged: list[Span] = []
    for span in sorted(detections):
        if span.end > size:
            raise ValueError("detection extends past num_samples")
        if merged and span.start - merged[-1].end <= gap:
            merged[-1] = Span(merged[-1].start, max(span.end, merged[-1].end))
        else:
            merged.append(span)
    regions = [span for span in merged if span.end - span.start >= minimum]

    result = []
    for i, region in enumerate(regions):
        pieces = _split(region, minimum, maximum, positions, costs)
        left_edge = (regions[i - 1].end + region.start) // 2 if i else 0
        right_edge = (region.end + regions[i + 1].start) // 2 if i + 1 < len(regions) else size
        left = min(pad, region.start - left_edge)
        right = min(pad, right_edge - region.end)
        first, last = pieces[0], pieces[-1]
        if len(pieces) == 1:
            budget = maximum - (first.end - first.start)
            right = min(right, budget - min(left, (budget + 1) // 2))
            left = min(left, budget - right)
            pieces[0] = Span(first.start - left, first.end + right)
        else:
            left = min(left, maximum - (first.end - first.start))
            right = min(right, maximum - (last.end - last.start))
            pieces[0] = Span(first.start - left, first.end)
            pieces[-1] = Span(last.start, last.end + right)
        result.extend(pieces)
    return result
