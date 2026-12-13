import numpy as np
import pytest

from speech_window import Span, plan_segments, rms_cut_costs


def test_merge_nested_and_adjacent_detections_before_filtering():
    spans = [Span(54, 55), Span(40, 44), Span(6, 7), Span(0, 10), Span(12, 21)]
    assert plan_segments(60, spans, min_samples=3, max_samples=25, merge_gap=2) == [
        Span(0, 21), Span(40, 44),
    ]


def test_uses_lowest_cost_within_feasible_bounds():
    spans = plan_segments(35, [Span(0, 35)], min_samples=10, max_samples=15,
                          cut_costs={4: 0, 12: 0.2, 13: 0.3, 24: 0.2, 30: 0})
    assert spans == [Span(0, 12), Span(12, 24), Span(24, 35)]


def test_padding_keeps_partition_disjoint_and_within_size_limit():
    assert plan_segments(40, [Span(6, 14), Span(16, 39)], max_samples=10, pad=8) == [
        Span(5, 15), Span(15, 24), Span(24, 32), Span(32, 40),
    ]
    assert plan_segments(14, [Span(0, 7)], max_samples=10, pad=8) == [Span(0, 10)]
    assert plan_segments(14, [Span(7, 14)], max_samples=10, pad=8) == [Span(4, 14)]


def test_all_small_bounds_preserve_coverage_and_use_minimum_number_of_chunks():
    for maximum in range(1, 12):
        for minimum in range(1, maximum + 1):
            for length in range(minimum, 50):
                spans = plan_segments(length, [Span(0, length)], min_samples=minimum, max_samples=maximum)
                count = (length + maximum - 1) // maximum
                assert len(spans) == count
                assert (spans[0].start, spans[-1].end) == (0, length)
                assert all(a.end == b.start for a, b in zip(spans, spans[1:]))
                assert all(min(minimum, length // count) <= s.end - s.start <= maximum for s in spans)


def test_sample_rms_works_at_edges_and_identifies_silence():
    signal = np.array([10, 10, 10, 0, 0, 10, 10, 10], dtype=np.int16)
    costs = rms_cut_costs(signal, hop_samples=2, window_samples=2)
    assert costs == {2: 10, 4: 0, 6: 10}
    assert rms_cut_costs([], hop_samples=2, window_samples=99) == {}
    assert rms_cut_costs([1e308] * 3, hop_samples=2, window_samples=33) == {2: 1e308}


def test_rejects_invalid_input_and_handles_no_detections():
    assert plan_segments(0, [], max_samples=2) == []
    with pytest.raises(ValueError, match="past"):
        plan_segments(4, [Span(0, 5)], max_samples=5)
    with pytest.raises(ValueError, match="max_samples"):
        plan_segments(4, [], min_samples=3, max_samples=2)
    with pytest.raises(ValueError, match="cut costs"):
        plan_segments(4, [], max_samples=2, cut_costs={1: -1})
    with pytest.raises(ValueError, match="one-dimensional"):
        rms_cut_costs([[1], [0]], hop_samples=1, window_samples=2)
    with pytest.raises(ValueError, match="integer"):
        Span(np.bool_(False), 1)
