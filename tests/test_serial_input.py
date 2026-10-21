import threading
from .test_simple_pipeline import FRAME, OPEN, Model, acquire, build
from .support import Sample
from rehand.hand.session import TrackingState

def test_camera_submission_cannot_advance_gestures_while_dispatch_is_locked():
    class NotifyingModel(Model):
        def __init__(self):
            super().__init__(); self.submitted=threading.Event()
        def submit(self,frame,timestamp):
            super().submit(frame,timestamp); self.submitted.set()
    result=build(NotifyingModel()); clock,model,pipeline,mouse,runtime=result
    acquire(result); model.submitted.clear(); before=pipeline.last_timestamp
    clock.now=1.08; model.feed(Sample(1.08,640,480,(OPEN,))); token=runtime.begin()
    thread=threading.Thread(target=lambda:runtime.process_frame(FRAME,1.08,token))
    try:
        with runtime.lock:
            thread.start(); assert model.submitted.wait(1)
            assert pipeline.last_timestamp==before
        thread.join(1)
        assert not thread.is_alive() and pipeline.last_timestamp==1.08
    finally:
        thread.join(1); runtime.close(); pipeline.close()

def test_blocked_submission_leaves_watchdog_free_to_release_a_lost_grab():
    class BlockingModel(Model):
        block=False
        def __init__(self):
            super().__init__(); self.entered,self.finish=threading.Event(),threading.Event()
        def submit(self,frame,timestamp):
            super().submit(frame,timestamp)
            if self.block:
                self.entered.set(); assert self.finish.wait(2)
    result=build(BlockingModel()); clock,model,pipeline,mouse,runtime=result
    acquire(result); mouse.left_down(); pipeline.controller.state.mouse_pressed=True
    model.block=True; clock.now=1.08; model.feed(Sample(1.08,640,480,(OPEN,))); token=runtime.begin()
    thread=threading.Thread(target=lambda:runtime.process_frame(FRAME,1.08,token)); thread.start()
    try:
        assert model.entered.wait(1)
        clock.now=1.5
        assert runtime.poll().session.state==TrackingState.LOST and not mouse.left_pressed
        runtime.suspend(); runtime.resume()
    finally:
        model.finish.set(); thread.join(1); runtime.close(); pipeline.close()
    assert not thread.is_alive() and not mouse.left_pressed
