"""Decode a live Annex B H.264 stream without a window or a recording file."""
from dataclasses import dataclass
from fractions import Fraction
import struct


PHONE_WORKING_EDGE = 1280


@dataclass(frozen=True)
class DecodedVideo:
    image: object
    timestamp: float
    source_size: tuple[int, int]


class H264Decoder:
    def __init__(self, max_edge=PHONE_WORKING_EDGE):
        import av
        self.codec = av.CodecContext.create('h264', 'r')
        self.codec.thread_type = 'SLICE'
        self.codec.thread_count = 2
        self.max_edge = max_edge
        self._pending_since = None
        self._times = {}
        self._sequence = 0

    def _frames(self, frames):
        result = []
        for frame in frames:
            timestamp = self._times.pop(frame.pts, None)
            if timestamp is None:
                raise RuntimeError('Декодер потерял время кадра телефона')
            source_size = frame.width, frame.height
            scale = min(1.0, self.max_edge / max(source_size))
            image = frame.reformat(width=max(1, round(frame.width*scale)),
                                   height=max(1, round(frame.height*scale)), format='bgr24').to_ndarray()
            result.append(DecodedVideo(image, timestamp, source_size))
        return result

    def feed(self, chunk, received_at):
        if self._pending_since is None:
            self._pending_since = received_at
        result = []
        for packet in self.codec.parse(chunk):
            self._sequence += 1
            packet.pts = packet.dts = self._sequence
            packet.time_base = Fraction(1, 1_000_000)
            self._times[self._sequence] = self._pending_since
            self._pending_since = received_at
            if len(self._times) > 64:
                raise RuntimeError('Декодирование камеры телефона задерживается')
            result.extend(self._frames(self.codec.decode(packet)))
        return result

    def finish(self, received_at):
        # For finite decoder verification only. A disconnected live source
        # never publishes the decoder's buffered tail as fresh camera input.
        return self.feed(b'', received_at) + self._frames(self.codec.decode(None))


class H264PacketDecoder(H264Decoder):
    """Decode complete scrcpy 4.1 packets without Annex B parser lookahead."""
    MAX_PACKET_SIZE = 32*1024*1024
    CONFIG_FLAG = 1 << 62
    SESSION_FLAG = 1 << 63

    def __init__(self, max_edge=PHONE_WORKING_EDGE):
        super().__init__(max_edge)
        self._header = bytearray()
        self._payload = bytearray()
        self._expected = None
        self._packet_since = None
        self._configuration = bytearray()
        self._flags = 0

    def feed(self, chunk, received_at):
        result = []
        offset = 0
        while offset < len(chunk):
            if self._packet_since is None:
                self._packet_since = received_at
            if self._expected is None:
                count = min(12-len(self._header), len(chunk)-offset)
                self._header.extend(chunk[offset:offset+count])
                offset += count
                if len(self._header) != 12:
                    continue
                self._flags, self._expected = struct.unpack('>QI', self._header)
                if (self._flags & self.SESSION_FLAG
                        or not 0 < self._expected <= self.MAX_PACKET_SIZE):
                    raise RuntimeError('Некорректный заголовок кадра scrcpy')
            count = min(self._expected-len(self._payload), len(chunk)-offset)
            self._payload.extend(chunk[offset:offset+count])
            offset += count
            if len(self._payload) != self._expected:
                continue
            if self._flags & self.CONFIG_FLAG:
                self._configuration.extend(self._payload)
                if len(self._configuration) > self.MAX_PACKET_SIZE:
                    raise RuntimeError('Слишком большая конфигурация видео scrcpy')
            else:
                import av
                self._sequence += 1
                packet = av.Packet(bytes(self._configuration)+bytes(self._payload))
                self._configuration.clear()
                packet.pts = packet.dts = self._sequence
                packet.time_base = Fraction(1, 1_000_000)
                self._times[self._sequence] = self._packet_since
                if len(self._times) > 64:
                    raise RuntimeError('Декодирование камеры телефона задерживается')
                result.extend(self._frames(self.codec.decode(packet)))
            self._header.clear()
            self._payload.clear()
            self._expected = self._packet_since = None
        return result

    def finish(self, received_at):
        if self._header or self._payload:
            raise RuntimeError('Неполный кадр scrcpy')
        return self._frames(self.codec.decode(None))
