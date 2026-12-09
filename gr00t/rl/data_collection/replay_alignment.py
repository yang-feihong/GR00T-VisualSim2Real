"""Scene-relative replay coordinates, independent of robot reset sampling."""
import numpy as np

ALIGNMENT_VERSION = 'scene_origin_v2'


def replay_scene_translation(provenance, replay_origin):
    if 'batch_scene_origin_m' not in provenance:
        raise ValueError('Replay requires recorded batch_scene_origin_m; robot reset is not a scene origin')
    source = np.asarray(provenance['batch_scene_origin_m'], dtype=np.float64)
    target = np.asarray(replay_origin, dtype=np.float64)
    if source.shape != (3,) or target.shape != (3,) or not np.isfinite([source, target]).all():
        raise ValueError('Replay scene origins must be finite xyz vectors')
    return target - source


def verify_scene_position(actual, recorded, source_origin, replay_origin):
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
