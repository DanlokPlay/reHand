from fractions import Fraction
import struct
import re

import av
import numpy as np
import pytest

from rehand.camera.phone_video import H264Decoder, H264PacketDecoder


def encoded_packets(width=320, height=240, count=8):
    codec = av.CodecContext.create('libx264', 'w')
    codec.width, codec.height = width, height
    codec.pix_fmt = 'yuv420p'
    codec.time_base = Fraction(1, 30)
    codec.framerate = Fraction(30, 1)
    codec.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': '18', 'bf': '0'}
    packets = []
    for index in range(count):
        image = np.full((height, width, 3), 20+index*15, np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format='bgr24')
        frame.pts = index
        packets.extend(codec.encode(frame))
    packets.extend(codec.encode(None))
    return [bytes(packet) for packet in packets]


def encoded_video(width=320, height=240, count=8):
    return b''.join(encoded_packets(width,height,count))


def framed_video(width=320, height=240, count=8):
    return b''.join(struct.pack('>QI',index*33333,len(packet))+packet
                    for index,packet in enumerate(encoded_packets(width,height,count)))


@pytest.mark.parametrize('chunk_size', [7, 257, 65536])
def test_real_h264_decodes_fragmented_bytes_in_memory_with_original_times(chunk_size):
    data = encoded_video()
    decoder = H264Decoder()
    frames = []
    for index, start in enumerate(range(0, len(data), chunk_size)):
        frames.extend(decoder.feed(data[start:start+chunk_size], 10+index*.001))
    frames.extend(decoder.finish(20))
    assert len(frames) == 8
    assert all(frame.source_size == (320, 240) for frame in frames)
    assert all(frame.timestamp < 20 for frame in frames)
    assert all(a.timestamp <= b.timestamp for a, b in zip(frames, frames[1:]))
    assert all(abs(float(frame.image.mean())-(20+index*15)) < 5 for index, frame in enumerate(frames))


@pytest.mark.parametrize('size, expected', [((1920, 1080), (1280, 720)), ((1080, 1920), (720, 1280))])
def test_native_resolution_is_kept_as_metadata_and_working_frame_preserves_aspect(size, expected):
    decoder = H264Decoder()
    frames = decoder.feed(encoded_video(*size, count=3), 10) + decoder.finish(11)
    assert len(frames) == 3
    assert all(frame.source_size == size for frame in frames)
    assert all(frame.image.shape == (expected[1], expected[0], 3) for frame in frames)


@pytest.mark.parametrize('chunk_size',[1,7,257,65536])
def test_framed_h264_preserves_pixels_and_first_header_time_without_next_frame(chunk_size):
    decoder=H264PacketDecoder()
    packets=encoded_packets(count=4)
    frames=[]
    for index,packet in enumerate(packets):
        data=struct.pack('>QI',index*33333,len(packet))+packet
        decoded=[]
        for start in range(0,len(data),chunk_size):
            decoded.extend(decoder.feed(data[start:start+chunk_size],10+index+start*.000001))
        # A complete picture must be available before any next packet arrives.
        assert len(decoded)==1 and decoded[0].timestamp==10+index
        assert abs(float(decoded[0].image.mean())-(20+index*15))<5
        frames.extend(decoded)
    assert decoder.finish(20)==[]
    assert len(frames)==4


@pytest.mark.parametrize('size',[0,32*1024*1024+1,0xffffffff])
def test_framed_h264_rejects_invalid_sizes_before_allocating_payload(size):
    with pytest.raises(RuntimeError,match='заголовок'):
        H264PacketDecoder().feed(struct.pack('>QI',0,size),10)


def test_framed_h264_reports_truncated_packet():
    decoder=H264PacketDecoder()
    assert decoder.feed(struct.pack('>QI',0,10)+b'partial',10)==[]
    with pytest.raises(RuntimeError,match='Неполный'):
        decoder.finish(20)


def test_framed_h264_configuration_is_not_a_picture_and_does_not_age_the_next_frame():
    packet=encoded_packets(count=1)[0]
    starts=list(re.finditer(b'\x00\x00(?:\x00)?\x01',packet))
    configuration,media=bytearray(),bytearray()
    for index,match in enumerate(starts):
        end=starts[index+1].start() if index+1<len(starts) else len(packet)
        target=configuration if packet[match.end()] & 31 in (7,8) else media
        target.extend(packet[match.start():end])
    assert configuration and media
    decoder=H264PacketDecoder()
    assert decoder.feed(struct.pack('>QI',1<<62,len(configuration))+configuration,10)==[]
    frames=decoder.feed(struct.pack('>QI',1<<61,len(media))+media,11)
    assert len(frames)==1 and frames[0].timestamp==11
    reference=H264Decoder()
    expected=reference.feed(packet,10)+reference.finish(20)
    np.testing.assert_array_equal(frames[0].image,expected[0].image)
