"""Shared grasp-width thresholds used by source-asset admission and placement rules."""

import numpy as np

GRASP_WIDTH_MIN_M = 0.012
GRASP_WIDTH_MAX_M = 0.075


def has_two_graspable_dimensions(size_m):
    """The sole geometric source filter, independent of task and resting pose."""
    size = np.asarray(size_m, dtype=float)
    return bool(
        size.shape == (3,)
        and np.isfinite(size).all()
        and (size > 0).all()
        and ((size >= GRASP_WIDTH_MIN_M) & (size <= GRASP_WIDTH_MAX_M)).sum() >= 2
    )
