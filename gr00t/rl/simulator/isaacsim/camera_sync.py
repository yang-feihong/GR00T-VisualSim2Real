"""Validate renderer camera parameters with its float32 view precision."""
import numpy as np


def renderer_camera_parameters_match(metadata):
    for actual, expected in metadata:
        for name, requested in expected.items():
            if name not in actual:
                return False
            requested = np.asarray(requested)
            received = np.asarray(actual[name])
            if received.size != requested.size:
                return False
            received = received.reshape(requested.shape)
            if not np.isfinite(received).all() or not np.isfinite(requested).all():
                return False
            tolerance = 1e-5
            if name == 'cameraViewTransform' and requested.shape == (4, 4):
                # View translation is -position @ rotation: a harmless rounded
                # rotation changes it at large world coordinates. Compare the
                # physical camera center separately, retaining the rotation
                # check and a world-position float32 precision allowance.
                if not np.allclose(received[:3], requested[:3], rtol=0., atol=tolerance):
                    return False
                if not np.isclose(received[3, 3], requested[3, 3], rtol=0., atol=tolerance):
                    return False
                try:
                    actual_center = np.linalg.inv(received)[3, :3]
                    expected_center = np.linalg.inv(requested)[3, :3]
                except np.linalg.LinAlgError:
                    return False
                tolerance += 4 * np.finfo(np.float32).eps * max(
                    1., np.linalg.norm(expected_center))
                if not np.allclose(actual_center, expected_center, rtol=0., atol=tolerance):
                    return False
                continue
            if not np.allclose(received, requested, rtol=0., atol=tolerance):
                return False
    return True
