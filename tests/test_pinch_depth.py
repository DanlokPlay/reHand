import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from rehand.hand.gestures import hand_scale, observe_gestures

SAMPLES = json.loads((Path(__file__).parent/'fixtures/live_pinch_depth.json').read_text())['samples']


def hand(points):
    return SimpleNamespace(landmark=[SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in points])


@pytest.mark.parametrize('sample', SAMPLES)
def test_live_contact_is_not_rejected_by_drifting_world_depth(sample):
    image, world = hand(sample['image']), hand(sample['world'])
    observation = observe_gestures(image, frame_aspect=sample['width']/sample['height'], world_landmarks=world)
    assert observation.pinch_available
    assert observation.pinch_pressed == sample['pressed']
    held = observe_gestures(image, already_pressed=True, frame_aspect=sample['width']/sample['height'], world_landmarks=world)
    assert held.pinch_contact == sample['pressed']
    assert held.pinch_released != sample['pressed']


@pytest.mark.parametrize('scale', [.1, .25, .5, 1])
def test_small_image_does_not_create_a_false_contact_from_the_minimum_distance(scale):
    for expected in (True, False):
        sample = next(s for s in SAMPLES if s['pressed'] == expected)
        image = hand([(.5+(x-.5)*scale, .5+(y-.5)*scale, z*scale) for x,y,z in sample['image']])
        observation = observe_gestures(image, frame_aspect=sample['width']/sample['height'], world_landmarks=hand(sample['world']))
        assert observation.pinch_pressed == expected


def test_facing_fingertips_overlapping_in_projection_still_require_close_depth():
    sample = next(s for s in SAMPLES if s['pressed'])
    image, world = hand(sample['image']), hand(sample['world'])
    aspect = sample['width']/sample['height']
    thumb = image.landmark[4]
    image.landmark[8] = SimpleNamespace(x=thumb.x, y=thumb.y,
                                      z=thumb.z+hand_scale(image, aspect)*1.2/aspect)
    assert not observe_gestures(image, frame_aspect=aspect, world_landmarks=world).pinch_pressed
