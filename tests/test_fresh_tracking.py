"""Replay the fresh-detector rotation through the unchanged pinch lifecycle."""
import json
from pathlib import Path
from types import SimpleNamespace

from rehand.hand.controller import HandController,PinchState
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import observe_gestures


def hand(points):
    return SimpleNamespace(landmark=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in points]) if points else None


def test_recorded_rotating_contact_does_not_turn_into_clicks_or_release_mid_drag():
    recording=json.loads((Path(__file__).parent/'fixtures/fresh_pinch_rotation.json').read_text())
    controller,engine=HandController(),GestureEngine();events=[]
    for frame in recording['frames']:
        at=100+frame['at']
        measured=observe_gestures(hand(frame['image']),frame_aspect=recording['aspect'],
            world_landmarks=hand(frame['world']),already_pressed=controller.pinch_was_pressed,
            dragging=controller.pinch_dragging)
        events.extend((frame['at'],c.type.value) for c in controller.update(engine.update(measured,at),now=at))
    assert [event for at,event in events]==['left_down','left_up','left_down','left_up']
    assert 5<events[2][0]<7 and 18<events[3][0]<19.5
    assert controller.pinch_state==PinchState.OPEN and not controller.state.mouse_pressed
