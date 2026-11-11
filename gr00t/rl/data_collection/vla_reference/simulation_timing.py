"""Simulation-clock camera sampling and independent wall-clock pacing."""

from collections import deque
import math
import time


def validate_image_hz(hz, control_hz=50):
    if not math.isfinite(hz) or hz < 2 or hz > control_hz or hz % 2 != 0:
        raise ValueError("Simulation image frequency must be a multiple of 2 Hz in [2, 50]")
    return float(hz)


class SimulationImageClock:
    """Express source timestamps in simulation seconds on the existing image API."""

    def __init__(self, control_hz):
        self.step_ns = round(1e9 / control_hz)
        self.last_timestamp_ns = 0
        self.reset(0)

    def reset(self, step):
        # A new episode must be newer than all old frames, even above 1x speed.
        self.origin_ns = max(time.monotonic_ns(), self.last_timestamp_ns + 1) - step * self.step_ns

    def timestamp(self, step):
        value = self.origin_ns + step * self.step_ns
        self.last_timestamp_ns = max(self.last_timestamp_ns, value)
        return value


class SimulationClock:
    def __init__(self, target_factor=1.0):
        self.reset(target_factor)

    def reset(self, target_factor):
        if not math.isfinite(target_factor) or target_factor <= 0:
            raise ValueError("Target real-time factor must be finite and positive")
        self.target_factor = float(target_factor)
        self.last_wall = time.perf_counter()
        self.samples = deque([(self.last_wall, 0.0)])
        self.sim_time = 0.0

    def advance(self, dt):
        # Includes work between steps (rendering, encoding and web telemetry).
        remaining = self.last_wall + dt / self.target_factor - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        self.last_wall = time.perf_counter()
        self.sim_time += dt
        self.samples.append((self.last_wall, self.sim_time))
        while len(self.samples) > 2 and self.samples[1][0] < self.last_wall - 5.0:
            self.samples.popleft()

    def actual_factor(self):
        wall, sim = self.samples[0]
        elapsed = self.last_wall - wall
        return (self.sim_time - sim) / elapsed if elapsed > 0 else 0.0

