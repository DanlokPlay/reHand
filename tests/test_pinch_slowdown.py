import math
from dataclasses import replace

import pytest

from rehand.hand.gestures import observe_gestures, pinch_metrics
from rehand.settings import Settings, SettingsStore
from .test_application import build, wait_for
from .test_pinch_pointer import apply, system
from .test_simple_pipeline import OPEN


def partial_hand(index, fps, shift):
    points = list(OPEN.points)
    thumb = points[4]
    _, close, _, _ = pinch_metrics(OPEN.landmarks(), frame_aspect=4/3)
    ratio = 1.30 + .20 * math.sin(2 * math.pi * 5 * index/fps)
    points[8] = (thumb[0] + close * ratio/(4/3), thumb[1], thumb[2])
    return replace(OPEN, points=tuple((x+shift, y, z) for x, y, z in points))


@pytest.mark.parametrize('value', [0, 1, 40, 80, 95, 99, 100])
def test_slowdown_survives_settings_round_trip(tmp_path, value):
    store = SettingsStore(tmp_path/'settings.json')
    store.save(replace(Settings(), pinch_slowdown=value))
    assert store.load().pinch_slowdown == value


@pytest.mark.parametrize('value', [None, True, -1, 101, 80.0, '80', float('nan'), float('inf')])
def test_invalid_slowdown_uses_disabled_default(value):
    settings = Settings.from_dict({'pinch_slowdown': value, 'scroll_speed': 12})
    assert settings.pinch_slowdown == 0 and settings.scroll_speed == 12


def test_slowdown_loads_before_model_and_changes_live_without_restarting(tmp_path):
    store = SettingsStore(tmp_path/'settings.json')
    store.save(replace(Settings(), pinch_slowdown=80))
    service, _ = build(tmp_path)
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        pipeline = service.pipeline
        assert pipeline.pinch_pointer.pinch_slowdown == 80
        service.toggle()
        assert service.latest().enabled
        generation = service.generation
        source = service._source_thread
        for value in (100, 0, 37):
            service.set_settings(pinch_slowdown=value)
            assert pipeline.pinch_pointer.pinch_slowdown == value
            assert service.pipeline is pipeline and service._source_thread is source
            assert service.generation == generation and service.latest().enabled
        service.pause()
        service.toggle()
        assert pipeline.pinch_pointer.pinch_slowdown == 37
        wait_for(lambda: store.load().pinch_slowdown == 37)
    finally:
        service.close()


@pytest.mark.parametrize('fps', [15, 30, 60])
def test_repeated_incomplete_pinches_obey_strength_and_resume_when_open(fps):
    errors = {}
    for strength in (0, 80, 100):
        result = system(strength)
        _, _, pipeline, mouse, runtime = result
        anchor = mouse.position()
        try:
            for index in range(1, 4*fps+1):
                # Identical palm translation and +/-1 screen-pixel measurement noise.
                shift = -(index/fps*15)/1919*.51 + (.51/1919)*(1 if index % 2 else -1)
                hand = partial_hand(index, fps, shift)
                measured = observe_gestures(hand.landmarks(), frame_aspect=4/3)
                assert measured.pinch_ready and not measured.pinch_pressed
                apply(result, 1.04+index/fps, hand)
                if strength == 100:
                    assert mouse.position() == anchor
            errors[strength] = math.dist(mouse.position(), pipeline.target_position)
            assert not mouse.events and not mouse.left_pressed
            if strength == 0:
                assert pipeline.pinch_pointer.anchor is None and pipeline.pinch_pointer.recovery is None
            opened = replace(OPEN, points=tuple((x+shift, y, z) for x, y, z in OPEN.points))
            for index in range(1, fps+1):
                apply(result, 5.04+index/fps, opened)
            assert math.dist(mouse.position(), pipeline.target_position) <= 3
            assert not mouse.events
        finally:
            runtime.close()
            pipeline.close()
    assert errors[0] <= 7
    assert errors[80] >= errors[0]+10
    assert errors[100] >= errors[80]+20
