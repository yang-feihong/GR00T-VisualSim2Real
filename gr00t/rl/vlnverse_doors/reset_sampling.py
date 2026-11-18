"""Original Doorman proposals, rigidly placed in a room and rejection filtered."""

import numpy as np
import torch

from gr00t.rl.robot_control.kinematics import _axis_rotation
from gr00t.rl.robot_control.precision import planning_tensor
from gr00t.rl.envs.door.reset_sampling import sample_door_resets, NoCollisionFreeDoorReset
from gr00t.rl.robot_control.grid_segment_query import GridSegmentQuery
from gr00t.rl.robot_control.pose_collision import pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M


def scene_pose_transform(center, door_yaw):
    """Place XY/yaw in the room; configured root height stays above world ground.

    Door-leaf base Z is an asset offset, not the room ground elevation.
    """
    def transform(roots, yaw):
        rotation = _axis_rotation(roots.new_tensor(door_yaw), 2, roots.dtype)
        # Pointwise arithmetic also keeps batch shape from affecting rounding.
        x = roots[..., 0] * rotation[0, 0] + roots[..., 1] * rotation[0, 1]
        y = roots[..., 0] * rotation[1, 0] + roots[..., 1] * rotation[1, 1]
        return torch.stack((x, y, roots[..., 2]), -1) + roots.new_tensor((center[0], center[1], 0.0)), yaw + door_yaw
    return transform


def door_line_free(grid, start, end):
    """Intersect the segment with occupied grid cells, including diagonal ones.

    A zero-width OpenCV raster line can slip diagonally between wall pixels.
    Slab intersections cover the complete segment without adding a new radius.
    """
    a = (np.asarray(start) - grid.lower) / grid.resolution
    b = (np.asarray(end) - grid.lower) / grid.resolution
    low = np.floor(np.minimum(a, b) + .5).astype(int)
    high = np.floor(np.maximum(a, b) + .5).astype(int)
    if (low < 0).any() or high[0] >= grid.occupied.shape[1] or high[1] >= grid.occupied.shape[0]:
        return False
    cells = np.argwhere(grid.occupied[low[1]:high[1]+1, low[0]:high[0]+1])
    if not len(cells):
        return True
    lower = cells[:, ::-1] + low - .5
    upper = lower + 1.
    enter, leave = np.zeros(len(cells)), np.ones(len(cells))
    for axis in (0, 1):
        delta = b[axis] - a[axis]
        if abs(delta) < 1e-12:
            leave[(a[axis] < lower[:, axis]) | (a[axis] > upper[:, axis])] = -1.
        else:
            first = (lower[:, axis] - a[axis]) / delta
            last = (upper[:, axis] - a[axis]) / delta
            enter = np.maximum(enter, np.minimum(first, last))
            leave = np.minimum(leave, np.maximum(first, last))
    return not bool((enter <= leave + 1e-12).any())


def sample_room_reset(seeds, joints, geometry, obstacles, widths, side, offset_xy,
                      height, *, center, door_yaw, grid, room):
    """Reject room collisions and a wall/obstacle between the root and doorway.

    All doors use the same predicates. No spawn lists, approach anchors, heading
    overrides or fallback positions participate in sampling. The proposal RNG,
    half disk and visibility checks belong to Doorman. Room rejection permits
    additional rounds of the same proposal stream without weakening any check.
    """
    queries = getattr(grid, '_segment_queries', None)
    if queries is None:
        queries = grid._segment_queries = {}
    key = str(joints.device)
    if key not in queries:
        queries[key] = GridSegmentQuery(grid.occupied, grid.lower, grid.resolution, joints.device)
    segment_query = queries[key]
    local_center, local_axes = planning_tensor(geometry.local_boxes(joints))
    signs = local_center.new_tensor([[x, y, z] for x in (-1, 1)
                               for y in (-1, 1) for z in (-1, 1)])
    corners = local_center[:, :, None] + torch.einsum(
        'rbij,bkj->rbki', local_axes, signs[None] * geometry.half.to(local_center)[:, None])

    rejection_counts = dict(tested_after_original_checks=0, room_collision_free=0,
                            doorway_line_free=0, both_room_checks_passed=0)

    def accept(roots, yaw, owners):
        roots, yaw = planning_tensor((roots, yaw))
        rotation = _axis_rotation(yaw, 2, roots.dtype)
        world = torch.einsum('rij,rbkj->rbki', rotation, corners[owners])
        world += roots[:, None, None]
        clear = room.clear(world, margin=pose_collision_margin(
            world, sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)).all(-1)
        connected = segment_query.clear(roots[:, :2], center[:2])
        accepted = clear & connected
        rejection_counts['tested_after_original_checks'] += len(roots)
        rejection_counts['room_collision_free'] += int(clear.sum().item())
        rejection_counts['doorway_line_free'] += int(connected.sum().item())
        rejection_counts['both_room_checks_passed'] += int(accepted.sum().item())
        return accepted

    try:
        return sample_door_resets(
            seeds, joints, geometry, obstacles, widths, side, offset_xy, height,
            pose_transform=scene_pose_transform(center, door_yaw),
            extra_acceptance=accept,
            max_candidates=65536,
        )
    except RuntimeError as error:
        if 'No collision-free door reset after' not in str(error):
            raise
        # Diagnostics only: retain the original proposal order, predicates,
        # predicates and error. No fallback or alternative proposal.
        message = f'{error}; reset_seeds={seeds.detach().cpu().tolist()}; room_filter_counts={rejection_counts}'
        if isinstance(error, NoCollisionFreeDoorReset):
            error.args = (message,)
            raise
        raise RuntimeError(message) from error


def sample_grouped_room_resets(seeds, joints, geometry, obstacles, widths, sides,
                               offset_xy, height, records, grids, rooms):
    """Batch the existing sampler across identical room/door coordinate frames."""
    groups = {}
    for row, record in enumerate(records):
        key = (id(rooms[row]), id(grids[row]), tuple(record['center']),
               record['yaw_rad'], sides[row])
        groups.setdefault(key, []).append(row)
    result = torch.empty((len(seeds), 4), device=seeds.device)
    for owners in groups.values():
        rows = torch.tensor(owners, device=seeds.device, dtype=torch.long)
        first = owners[0]
        record = records[first]
        result[rows] = sample_room_reset(
            seeds[rows], joints[rows], geometry, tuple(value[rows] for value in obstacles),
            widths[rows], sides[first], offset_xy, height,
            center=record['center'], door_yaw=record['yaw_rad'],
            grid=grids[first], room=rooms[first],
        )
    return result
