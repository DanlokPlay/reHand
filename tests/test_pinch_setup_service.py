"""Profile lifecycle across real source workers; input must stay inhibited."""
from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand
from rehand.hand.pinch_model import ProfileStore, TrainingResult, fit
from .test_application import Model, Source, Sources, build, wait_for
from .test_pinch_model import SAMPLES, hand, rows


class SpatialModel(Model):
    def submit(self, frame, timestamp):
        sample = SAMPLES[0]
        self.packet = LandmarkPacket(timestamp, round(timestamp*1000), (
            LandmarkedHand(hand(sample['image']), None, 1, hand(sample['world'])),))


def profile():
    return fit(rows(0)+rows(1), [0]*40+[1]*40)


def test_unvalidated_profiles_are_never_loaded_or_configured_in_normal_release(tmp_path):
    service,_=build(tmp_path)
    service.pinch_profiles.models['Test camera']=profile()
    try:
        service.start()
        wait_for(lambda:service.latest().ready)
        assert service.pipeline.pinch_model is None and not service.latest().pinch_profile
        assert not service.begin_pinch_setup()
    finally:
        service.close()
        assert service.wait_closed(1)


def test_setup_keeps_inference_live_but_suppresses_system_input_and_explicitly_applies(tmp_path):
    service, mouse = build(tmp_path, model_factory=SpatialModel)
    service.experimental_pinch = True
    learned = profile()
    try:
        service.start()
        wait_for(lambda: service.latest().tracking=='TRACKED')
        service.toggle()
        wait_for(lambda: mouse.moves)
        assert service.begin_pinch_setup()
        assert not service.latest().enabled and service.runtime.inhibited
        movements = len(mouse.moves)
        wait_for(lambda: service.pinch_setup_status().hand_visible)
        assert service.capture_pinch_example()
        wait_for(lambda: service.pinch_setup_status().samples>=3)
        assert len(mouse.moves)==movements and not mouse.left_pressed
        service.toggle()  # A hotkey cannot enable OS input during capture.
        assert not service.latest().enabled
        service.calibration.result = TrainingResult(learned, 'ready', 1, 1)
        assert service.end_pinch_setup(apply=True)
        wait_for(lambda: ProfileStore(service.pinch_profiles.path).models.get('Test camera')==learned)
        assert service.pipeline.pinch_model==learned
        assert not service.latest().enabled and not service.runtime.inhibited
        assert not service._configuration_depth and not mouse.left_pressed
    finally:
        service.close()
        assert service.wait_closed(1)


def test_cancel_rejected_training_and_different_camera_preserve_existing_profile(tmp_path):
    service, _ = build(tmp_path, Sources(Source('A'),Source('B'),Source('A')))
    service.experimental_pinch = True
    learned = profile()
    service.pinch_profiles.models['A'] = learned
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert service.pipeline.pinch_model==learned
        assert service.begin_pinch_setup()
        service.calibration.result=TrainingResult(None,'rejected')
        assert not service.end_pinch_setup(apply=True)
        assert service.pipeline.pinch_model==learned
        assert service.begin_pinch_setup()
        service.calibration.result=TrainingResult(learned,'ready',1,1)
        assert not service.end_pinch_setup()  # Closing is never an Apply action.
        assert service.pipeline.pinch_model==learned
        assert service.begin_pinch_setup()
        service.calibration.result=TrainingResult(learned,'ready',1,1)
        service.connect_source()
        wait_for(lambda: service.latest().source_name=='B')
        assert not service.end_pinch_setup(apply=True)
        assert service.pipeline.pinch_model is None and 'B' not in service.pinch_profiles.models
        assert not service._configuration_depth and not service.latest().enabled
        service.connect_source()
        wait_for(lambda: service.latest().source_name=='A')
        assert service.pipeline.pinch_model==learned
        service.reset_pinch_profile()
        wait_for(lambda: not ProfileStore(service.pinch_profiles.path).models)
        assert service.pipeline.pinch_model is None and not service.latest().enabled
    finally:
        service.close()
        assert service.wait_closed(1)


def test_phone_profiles_are_scoped_to_serial_and_facing_not_generic_source_id(tmp_path):
    first, second = Source('Android'),Source('Android')
    first._serial, second._serial = 'phone-a','phone-b'
    service, _ = build(tmp_path, Sources(first,second))
    service.experimental_pinch = True
    learned=profile()
    service.pinch_profiles.models['phone:phone-a:back']=learned
    service.set_settings(source='scrcpy',facing='back')
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert service.pipeline.pinch_model==learned
        service.connect_source()
        wait_for(lambda: service._source_identity=='phone:phone-b:back')
        assert service.pipeline.pinch_model is None
    finally:
        service.close()
        assert service.wait_closed(1)
