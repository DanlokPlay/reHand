"""Tap received camera frames without changing the ordinary application loop."""
import threading
import uuid


class RecordingSource:
    def __init__(self,source,owner,settings):
        self.source,self.owner,self.settings=source,owner,settings
        self.key=uuid.uuid4().hex

    def __getattr__(self,name):return getattr(self.source,name)

    def read_latest(self,sequence,timeout=.04):
        packet=self.source.read_latest(sequence,timeout=timeout)
        if packet is not None:
            self.owner.received(packet,self.key)
        return packet


class RecordingSources:
    def __init__(self,sources):
        self.sources=sources
        self.lock=threading.RLock()
        self.recording=None
        self.source_key=None

    def __getattr__(self,name):return getattr(self.sources,name)

    def candidates(self,settings):
        return tuple(RecordingSource(source,self,settings) for source in self.sources.candidates(settings))

    def received(self,packet,key):
        with self.lock:
            self.source_key=key
            recording=self.recording
        if recording is not None:recording.submit(packet,key)

    def attach(self,recording):
        with self.lock:self.recording=recording

    def detach(self):
        with self.lock:
            recording,self.recording=self.recording,None
        return recording
