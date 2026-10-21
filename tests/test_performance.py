import numpy as np

from rehand.performance import FrameRateMeter, UniqueFrameRateMeter


def test_frame_rate_meter_hides_startup_spike_until_sample_is_ready():
    meter = FrameRateMeter(window_seconds=1.0, minimum_samples=8, warmup_seconds=0.4)
    times = [0.0, 0.0001, 0.05, 0.10, 0.15, 0.20, 0.30]
    assert all(meter.tick(now) == 0.0 for now in times)
    measured = meter.tick(0.40)
    assert 15.0 < measured < 25.0


def test_frame_rate_meter_converges_to_recent_window():
    meter = FrameRateMeter(window_seconds=1.0, minimum_samples=8, warmup_seconds=0.4)
    meter.tick(0.0)
    value = 0.0
    for index in range(1, 46):
        value = meter.tick(index / 30.0)
    assert 29.0 < value < 31.0


def test_frame_rate_meter_reset_requires_new_warmup():
    meter = FrameRateMeter(window_seconds=1.0, minimum_samples=4, warmup_seconds=0.2)
    for now in (0.0, 0.1, 0.2, 0.3):
        meter.tick(now)
    meter.reset(2.0)
    assert meter.tick(2.01) == 0.0


def test_default_meter_requires_half_second_and_ten_intervals():
    meter = FrameRateMeter()
    for index in range(10):
        assert meter.tick(index * 0.05) == 0.0
    assert meter.tick(0.50) > 0.0


def test_unique_frame_meter_does_not_count_duplicated_virtual_frames():
    meter = UniqueFrameRateMeter()
    value = 0.0
    for index in range(121):
        frame = np.full((36, 64, 3), index // 2, dtype=np.uint8)
        value = meter.tick(frame, index / 60.0)

    assert 29.0 <= value <= 31.0


def test_frame_rate_meter_reports_slow_stream_instead_of_permanent_zero():
    meter = FrameRateMeter()
    for index in range(40):
        measured = meter.tick(index / 8)
    assert 7.9 < measured < 8.1
