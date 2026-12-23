"""Scene-relative replay coordinates, independent of robot reset sampling."""
import numpy as np

ALIGNMENT_VERSION = 'scene_origin_v3_parent_rounding'


def replay_scene_translation(provenance, replay_origin):
    if 'batch_scene_origin_m' not in provenance:
        raise ValueError('Replay requires recorded batch_scene_origin_m; robot reset is not a scene origin')
    source = np.asarray(provenance['batch_scene_origin_m'], dtype=np.float64)
    target = np.asarray(replay_origin, dtype=np.float64)
    if source.shape != (3,) or target.shape != (3,) or not np.isfinite([source, target]).all():
        raise ValueError('Replay scene origins must be finite xyz vectors')
    return target - source


def verify_scene_position(actual, recorded, source_origin, replay_origin, *,
                          parent_actual=None, parent_recorded=None):
    """Check measured SDK positions in the room frame, allowing FP32 rounding."""
    actual, recorded = np.asarray(actual), np.asarray(recorded)
    source_origin = np.asarray(source_origin, dtype=np.float64)
    replay_origin = np.asarray(replay_origin, dtype=np.float64)
    if (source_origin.shape != (3,) or replay_origin.shape != (3,)
            or not np.isfinite([source_origin, replay_origin]).all()):
        raise ValueError('Replay scene origins must be finite xyz vectors')
    if actual.shape != (3,) or recorded.shape != (3,) or not np.isfinite([actual, recorded]).all():
        raise RuntimeError('Nonfinite or malformed measured replay position')
    def spacing(value):
        value = np.asarray(value, dtype=np.float32)
        return np.maximum(np.abs(np.nextafter(value, np.float32(np.inf)) - value),
                          np.abs(value - np.nextafter(value, np.float32(-np.inf)))).astype(np.float64)
    error = np.abs((actual.astype(np.float64) - replay_origin) -
                   (recorded.astype(np.float64) - source_origin))
    tolerance = 1.e-5 + 2 * (spacing(actual) + spacing(recorded))
    if parent_actual is not None or parent_recorded is not None:
        # Articulation link positions inherit FP32 root translation rounding
        # in addition to their own world-coordinate rounding. The root can
        # cross a power-of-two boundary while its EE lies on the other side.
        parent_actual = np.asarray(parent_actual)
        parent_recorded = np.asarray(parent_recorded)
        if (parent_actual.shape != (3,) or parent_recorded.shape != (3,)
                or not np.isfinite([parent_actual, parent_recorded]).all()):
            raise ValueError('Replay parent positions must be finite xyz vectors')
        tolerance += 2 * (spacing(parent_actual) + spacing(parent_recorded))
    if np.any(error > tolerance):
        raise RuntimeError(f'Replay scene-relative position mismatch: error={error.tolist()}, tolerance={tolerance.tolist()}')
    return float(error.max())


def translate_replay_positions(positions, translation):
    """Apply the shared scene translation in float64, casting at the SDK boundary.

    NumPy inputs remain float64 until the caller writes to the simulator.
    Tensor inputs preserve their device and declared simulator dtype.
    """
    import torch

    if isinstance(positions, torch.Tensor):
        delta = torch.as_tensor(translation, device=positions.device, dtype=torch.float64)
        return (positions.to(torch.float64) + delta).to(positions.dtype)
    return np.asarray(positions, dtype=np.float64) + np.asarray(translation, dtype=np.float64)
