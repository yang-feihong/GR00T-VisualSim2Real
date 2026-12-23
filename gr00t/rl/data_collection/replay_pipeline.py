"""Bounded CPU work after a replay frame has left the simulator buffers."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import time


class ReplayFramePipeline:
    """One ordered CPU consumer overlaps rendering; errors reach the producer.

    Producers transfer CPU-owned buffers. SDK objects and mutable camera slots
    must never be passed to the consumer. One worker preserves video order.
    """

    def __init__(self, consume, *, max_pending=2):
        if max_pending < 1:
            raise ValueError('Replay pipeline capacity must be positive')
        self.consume = consume
        self.max_pending = max_pending
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='replay-images')
        self.pending = deque()
        self.wait_seconds = 0.
        self.high_watermark = 0
        self.closed = False

    def poll(self):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()

    def drain(self):
        while self.pending:
            self.pending.popleft().result()

    def submit(self, batch, *, asynchronous=True):
        if self.closed:
            raise RuntimeError('Replay image pipeline is closed')
        self.poll()
        if not asynchronous:
            self.drain()
            result = Future()
            result.set_result(self.consume(batch))
            return result
        if len(self.pending) >= self.max_pending:
            started = time.perf_counter()
            self.pending.popleft().result()
            self.wait_seconds += time.perf_counter() - started
        future = self.pool.submit(self.consume, batch)
        self.pending.append(future)
        self.high_watermark = max(self.high_watermark, len(self.pending))
        return future

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.drain()
        finally:
            self.pool.shutdown(wait=True)


def benchmark_async_mode(tick, window, rounds):
    """Alternate serial/overlapped CPU work, then retain the overlapped path."""
    if window < 0 or rounds < 0:
        raise ValueError('Replay benchmark sizes must be nonnegative')
    return not window or tick >= window * rounds or (tick // window) % 2 == 1


def owned_rgb_images(images):
    """Copy before advancing the renderer, even if its CPU view is contiguous."""
    import numpy as np
    result = {}
    for name, value in images.items():
        if np.asarray(value).dtype != np.uint8:
            raise ValueError(f'Camera {name} must provide uint8 RGB')
        result[name] = np.array(value, copy=True, order='C')
    return result


def apply_valid_circle_mask(image, rig):
    """The original RGB mask math; pure CPU inputs and worker-owned cache."""
    import numpy as np
    mask_cfg = rig.get('valid_circle_mask')
    if not mask_cfg:
        return image
    height, width = image.shape[:2]
    cache_key = (height, width)
    if rig.get('valid_circle_mask_cache_key') != cache_key:
        center_x, center_y = mask_cfg['center']
        radius, feather = float(mask_cfg['radius']), float(mask_cfg['feather'])
        yy, xx = np.ogrid[:height, :width]
        distance = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
        alpha = (np.clip((radius-distance)/feather, 0., 1.).astype(np.float32)
                 if feather > 0. else (distance <= radius).astype(np.float32))
        rig['valid_circle_mask_alpha'] = alpha[..., None]
        rig['valid_circle_mask_cache_key'] = cache_key
    return np.rint(image.astype(np.float32)*rig['valid_circle_mask_alpha']).astype(np.uint8)
