"""Defer headless startup's automatic RTX draws until the first real capture."""
from contextlib import contextmanager

from gr00t.rl.startup_timing import get_startup_timing


@contextmanager
def defer_initialization_render(env):
    """Suppress SDK sensor-demand rendering, while physics and sensors still step.

    DirectRLEnv uses has_rtx_sensors both for reset texture-wait renders and for
    automatic draws between physics steps. Keep that demand false until the
    first explicit image capture, rather than no-op render (which can deadlock
    a texture-wait loop). The original renderer remains callable for capture.
    """
    if not getattr(env, '_initial_camera_capture_pending', False) or env.sim.has_gui():
        yield
        return
    sim = env.sim
    owned = 'has_rtx_sensors' in vars(sim)
    original = vars(sim).get('has_rtx_sensors')
    sim.has_rtx_sensors = lambda: False
    try:
        with get_startup_timing().phase('physics.initialization_without_camera_render'):
            yield
    finally:
        if owned:
            sim.has_rtx_sensors = original
        else:
            delattr(sim, 'has_rtx_sensors')
