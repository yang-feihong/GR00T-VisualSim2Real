"""Real CPU buffers and H.264 output across replay producer/consumer handoffs."""
import threading

import numpy as np
import pytest

from gr00t.rl.data_collection.replay_pipeline import (
    ReplayFramePipeline, apply_valid_circle_mask, benchmark_async_mode, owned_rgb_images,
)


def test_owned_frame_survives_renderer_buffer_reuse():
    buffer = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    expected = buffer.copy()
    copied = owned_rgb_images({'camera': buffer})
    buffer[:] = 0
    np.testing.assert_array_equal(copied['camera'], expected)
    assert not np.shares_memory(copied['camera'], buffer)
    with pytest.raises(ValueError, match='uint8'):
        owned_rgb_images({'camera': buffer.astype(np.float32)})


def test_bounded_queue_blocks_producer_and_preserves_order():
    entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
    output = []
    def consume(frame):
        if frame == 0:
            entered.set()
            assert release.wait(5)
        output.append(frame)
    pipe = ReplayFramePipeline(consume, max_pending=1)
    pipe.submit(0)
    assert entered.wait(5)
    def produce():
        pipe.submit(1)
        submitted.set()
    producer = threading.Thread(target=produce)
    producer.start()
    try:
        assert not submitted.wait(.05)
    finally:
        release.set()
        producer.join(timeout=5)
        pipe.close()
    assert submitted.is_set()
    assert output == [0, 1]
    assert pipe.high_watermark == 1


def test_background_failure_is_reported_and_shutdown_waits():
    def fail(batch):
        raise RuntimeError('encoder failed')
    pipe = ReplayFramePipeline(fail)
    future = pipe.submit(None)
    with pytest.raises(RuntimeError, match='encoder failed'):
        future.result(timeout=5)
    with pytest.raises(RuntimeError, match='encoder failed'):
        pipe.close()
    assert pipe.closed


@pytest.mark.parametrize('feather,axial,corner', [(0., 255, 0), (1., 128, 22)])
def test_mask_pixel_values_are_preserved(feather, axial, corner):
    rig = {'valid_circle_mask': {'center': [1., 1.], 'radius': 1. if not feather else 1.5,
                                'feather': feather}}
    image = np.full((3, 3, 3), 255, dtype=np.uint8)
    output = apply_valid_circle_mask(image, rig)
    np.testing.assert_array_equal(output[1, 1], [255]*3)
    np.testing.assert_array_equal(output[0, 1], [axial]*3)
    np.testing.assert_array_equal(output[0, 0], [corner]*3)
    assert image.min() == 255


def test_serial_and_overlapped_processing_encode_the_same_ordered_frames(tmp_path):
    av = pytest.importorskip('av')
    from gr00t.rl.data_collection.recording import StreamingVideoEncoder, _verify_video
    from gr00t.rl.data_collection.schema import transform_collection_images

    # Use the production dual-camera dimensions/transforms and real encoders.
    from gr00t.rl.data_collection.schema import camera_streams_for_mode
    streams = camera_streams_for_mode('dual')
    results = []
    for mode in ('serial', 'async'):
        encoders = {stream['key']: StreamingVideoEncoder(tmp_path/mode/(stream['key']+'.mp4'),
            stream['shape'], codec_options={'preset': 'ultrafast', 'crf': '18', 'threads': '1'})
            for stream in streams.values()}
        order = []
        def consume(item):
            frame, images = item
            transformed = transform_collection_images(images, 'dual')
            for key, image in transformed.items():
                encoders[key].append(image)
            order.append(frame)
        pipe = ReplayFramePipeline(consume)
        try:
            for frame in range(12):
                source = {name: np.full(spec['source_shape'], (frame*19) % 256, dtype=np.uint8)
                          for name, spec in streams.items()}
                pipe.submit((frame, owned_rgb_images(source)), asynchronous=mode=='async')
                for image in source.values():
                    image[:] = 7  # Simulate the next renderer update overwriting its buffers.
        finally:
            pipe.close()
            for encoder in encoders.values():
                encoder.close()
        assert order == list(range(12))
        decoded = {}
        for key, encoder in encoders.items():
            _verify_video(encoder.path, encoder.expected_shape, 12)
            with av.open(str(encoder.path)) as video:
                decoded[key] = [frame.to_ndarray(format='rgb24') for frame in video.decode(video=0)]
        results.append(decoded)
    for key in results[0]:
        np.testing.assert_array_equal(results[0][key], results[1][key])


def test_benchmark_transitions_drain_before_returning_to_serial():
    output = []
    pipe = ReplayFramePipeline(output.append)
    for tick in range(8):
        pipe.submit(tick, asynchronous=benchmark_async_mode(tick, 2, 4))
    pipe.close()
    assert output == list(range(8))
    assert [benchmark_async_mode(tick, 2, 4) for tick in range(10)] == [
        False, False, True, True, False, False, True, True, True, True]
