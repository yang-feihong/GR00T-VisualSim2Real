"""One numerical contract for door and pick.

Passive planning and rigid-frame arithmetic use float64. Warp mesh storage and
queries use float32 *after* conversion to the mesh-local frame. Commands use
float32 and must be validated after quantization, before publication. Boolean
masks and integer indices never change dtype. Runtime controllers and the
simulator do not inherit the planner's dtype.
"""

from functools import wraps

import torch

PLANNING_DTYPE = torch.float64
COLLISION_DTYPE = torch.float32
COMMAND_DTYPE = torch.float32


def position_quantization_radius(positions):
    """Bound source rounding before promotion; float64 cannot recover lost bits.

    The result is a float64 Euclidean half-ULP radius per xyz point. Keep the
    simulator's source dtype for nextafter, then perform bound arithmetic in
    planning precision. This is uncertainty, not a collision clearance.
    """
    up = torch.nextafter(positions, torch.full_like(positions, torch.inf))
    down = torch.nextafter(positions, torch.full_like(positions, -torch.inf))
    value = positions.double()
    half_ulp = torch.maximum(up.double() - value, value - down.double()) * 0.5
    return half_ulp.norm(dim=-1)


def planning_tensor(value):
    """Promote floating tensors in planning inputs without mutating live state."""
    if torch.is_tensor(value):
        return value.to(dtype=PLANNING_DTYPE) if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: planning_tensor(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(planning_tensor(item) for item in value)
    if isinstance(value, list):
        return [planning_tensor(item) for item in value]
    return value


def planning_precision(function):
    """Normalize a passive planning entry; nested calls reuse promoted tensors.

    Objects such as scene adapters, controllers and solvers are left untouched.
    Results remain in planning precision until an explicit command boundary.
    """
    @wraps(function)
    def wrapped(*args, **kwargs):
        # A caller-owned diagnostics dictionary is an output sink, not input
        # state. Preserve its identity so candidate generation can fill it.
        normalized = {key: value if key == 'diagnostics' else planning_tensor(value)
                      for key, value in kwargs.items()}
        return function(*planning_tensor(args), **normalized)
    return wrapped


def collision_tensor(local_value):
    """Pack mesh-local data for the single-precision Warp query interface."""
    return local_value.to(dtype=COLLISION_DTYPE).contiguous()


def command_tensor(value):
    """Quantize to the actual controller buffer dtype before acceptance checks."""
    return value.to(dtype=COMMAND_DTYPE)


def published_tensor(value):
    """Represent a quantized command in float64 for collision/IK acceptance."""
    return planning_tensor(command_tensor(value))


def command_pose_path(positions, orientations, physical_positions=None):
    """Prepare exactly published references, retaining a calibrated EE offset."""
    command = command_tensor(positions)
    orientation = command_tensor(orientations)
    if physical_positions is not None:
        physical_positions = (planning_tensor(physical_positions)
                              + planning_tensor(command) - planning_tensor(positions))
    return command, orientation, physical_positions
