import pytest

from rehand.config import COMPACT_CONTROL_AREA, EXPANDED_CONTROL_AREA
from rehand.hand.cursor import AbsolutePalmMapper, PalmPose, ScreenRect
from rehand.hand.geometry import edge_quality
from rehand.hand.gestures import PinchAvailability, pinch_availability, tracking_point
from rehand.hand.session import TrackingState
from rehand.hand.simple_pipeline import SimpleHandPipeline
from rehand.settings import Settings, SettingsStore
from .support import HandSample, Sample, SnapshotLandmarker, demo_samples
from .test_application import build, wait_for


@pytest.mark.parametrize('frame_size', [(640, 480), (1280, 720)])
@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('anchor,expected', [
    ((.20, .48), (0, 0)),
    ((.83, .86), (1919, 1079)),
    ((.515, .67), (960, 540)),
    ((-.1, -.1), (0, 0)),
    ((1.1, 1.1), (1919, 1079)),
])
def test_expanded_area_reaches_screen_bounds_and_preserves_normalized_coordinates(frame_size, mirror, anchor, expected):
    width, height = frame_size
    mapper = AbsolutePalmMapper(ScreenRect(-1920, -70, 1920, 1080), mirror,
                                control_area=EXPANDED_CONTROL_AREA)
    result = mapper.map_pose(PalmPose(anchor[0]*width, anchor[1]*height, 50), width, height)
    expected_x = 1919-expected[0] if mirror else expected[0]
    assert result == pytest.approx((-1920+expected_x, -70+expected[1]), abs=1)


def test_wider_area_reduces_movement_for_the_same_palm_displacement():
    screen = ScreenRect(0, 0, 1920, 1080)
    start, end = PalmPose(500, 700, 50), PalmPose(510, 710, 50)
    displacements = []
    for area in (COMPACT_CONTROL_AREA, EXPANDED_CONTROL_AREA):
        mapper = AbsolutePalmMapper(screen, False, control_area=area)
        first, second = (mapper.map_pose(pose, 1000, 1000) for pose in (start, end))
        displacements.append((second[0]-first[0], second[1]-first[1]))
    compact, expanded = displacements
    assert expanded == (30, 28)
    assert expanded[0] <= compact[0]*.81+1
    assert expanded[1] <= compact[1]*.74+1


def hand_at(x, y, scale):
    # Fabricated hand, not a measurement of camera visibility for every hand size.
    original = next(demo_samples(1)).hands[0]
    center_x, center_y = tracking_point(original.landmarks())
    return HandSample(tuple((x+(px-center_x)*scale, y+(py-center_y)*scale, pz*scale)
                            for px, py, pz in original.points), 'Right', .95)


@pytest.mark.parametrize('anchor', [(.20, .48), (.20, .86), (.83, .48), (.83, .86)])
def test_representative_hand_keeps_fingers_visible_at_expanded_area_corners(anchor):
    hand = hand_at(*anchor, .6).landmarks()
    quality = edge_quality(hand)
    assert not quality.palm_near_edge and not quality.fingertips_near_edge
    assert pinch_availability(hand) == PinchAvailability.FULL


def test_large_hand_at_edge_is_still_rejected_when_palm_is_clipped():
    model = SnapshotLandmarker()
    pipeline = SimpleHandPipeline(model, AbsolutePalmMapper(ScreenRect(0, 0, 1920, 1080),
                                                           control_area=EXPANDED_CONTROL_AREA))
    try:
        for timestamp in (1.0, 1.04):
            sample = Sample(timestamp, 640, 480, (hand_at(.83, .86, 1.0),))
            model.feed(sample)
            output = pipeline.process(sample.frame(), timestamp, (500, 500), now=timestamp)
            assert output.session.state == TrackingState.LOST
            assert output.cursor_position is None and not output.commands
    finally:
        pipeline.close()


def test_control_area_setting_migrates_and_roundtrips_without_losing_preferences(tmp_path):
    assert Settings.from_dict({'source': 'scrcpy', 'inverse_x': False}).control_area == 'compact'
    for invalid in (None, True, 5, 'unknown', [], {}):
        assert Settings.from_dict({'control_area': invalid}).control_area == 'compact'
    store = SettingsStore(tmp_path/'settings.json')
    for name in ('compact', 'custom'):
        settings = Settings(control_area=name, source='scrcpy', inverse_x=False, scroll_speed=12)
        store.save(settings)
        assert store.load() == settings


def test_area_switch_pauses_releases_and_cancels_previous_results(tmp_path):
    service, mouse = build(tmp_path)
    try:
        service.start()
        wait_for(lambda: service.latest().ready and service.latest().tracking == 'TRACKED')
        assert service.pipeline.cursor_mapper.control_area == COMPACT_CONTROL_AREA
        service.toggle()
        wait_for(lambda: bool(mouse.moves))
        mouse.left_down()
        service.pipeline.controller.state.mouse_pressed = True
        token = service.runtime.begin()
        previous = service.runtime.poll()
        movements = len(mouse.moves)
        service.set_settings(control_area='expanded')
        assert not service.latest().enabled and not mouse.left_pressed
        assert service.pipeline.cursor_mapper.control_area == EXPANDED_CONTROL_AREA
        assert len(mouse.moves) == movements
        assert not service.runtime.apply(previous, token)
        wait_for(lambda: service.store.load().control_area == 'custom')
        service.toggle()
        service.set_settings(control_area='expanded')
        assert service.latest().enabled  # Reapplying the same choice does not pause.
    finally:
        service.close()
        assert service.wait_closed(.5)


def test_saved_compact_area_is_applied_when_model_starts(tmp_path):
    SettingsStore(tmp_path/'settings.json').save(Settings(control_area='compact'))
    service, _mouse = build(tmp_path)
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert service.pipeline.cursor_mapper.control_area == COMPACT_CONTROL_AREA
    finally:
        service.close()
