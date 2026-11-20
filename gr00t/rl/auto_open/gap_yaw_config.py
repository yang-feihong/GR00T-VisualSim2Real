"""Door-relative EE directions shared by offline and runtime gap search.

Across the doorway is -normal; toward the hinge is -tangent. The sector
contains their nonnegative combinations. The normal is the CLOSED-door normal,
so directions stay fixed while the leaf rotates. Both boundary axes are allowed.
"""
import math

# Common unwrapped parameter: 180=across, 270=toward hinge, every 5 degrees.
GAP_EE_YAW_DEG = tuple(float(deg) for deg in range(180, 271, 5))


def gap_ee_yaw_deg(tangent_sign):
    """Increasing physical yaw axis in the offline normal=(1,0) frame."""
    if tangent_sign not in (-1, 1):
        raise ValueError('Door tangent sign must be +/-1')
    return GAP_EE_YAW_DEG if tangent_sign == 1 else tuple(float(deg) for deg in range(90,181,5))


def gap_world_yaw_rad(psi_deg,tangent_sign,normal_heading_rad):
    """Broadcastable tensors/scalars; reflect the common door-relative axis."""
    return normal_heading_rad + (180. + tangent_sign*(psi_deg-180.))*(math.pi/180.)
