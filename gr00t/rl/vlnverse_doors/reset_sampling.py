"""Original Doorman proposals, rigidly placed in a room and rejection filtered."""

import torch

from gr00t.rl.robot_control.kinematics import _axis_rotation
from gr00t.rl.envs.door.reset_sampling import sample_door_resets, NoCollisionFreeDoorReset
from gr00t.rl.robot_control.initialization_safety import RobotInitializationSafety, scene_segment_query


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


def sample_room_reset(seeds, joints, geometry, obstacles, widths, side, offset_xy,
                      height, *, center, door_yaw, grid, room, rejected=None, rejected_valid=None):
    """Reject room collisions and a wall/obstacle between the root and doorway.

    All doors use the same predicates. No spawn lists, approach anchors, heading
    overrides or fallback positions participate in sampling. The proposal RNG,
    half disk and visibility checks belong to Doorman. Room rejection permits
    additional rounds of the same proposal stream without weakening any check.
    """
    segment_query = scene_segment_query(grid, joints.device)
    safety = RobotInitializationSafety.from_model(
        geometry, joints, lambda owners, world, margin: room.clear(world, margin=margin))

    rejection_counts = dict(tested_after_original_checks=0, room_collision_free=0,
                            doorway_line_free=0, both_room_checks_passed=0)

    def accept(roots, yaw, owners):
        clear = safety.room_clear(roots, yaw, owners)
        connected = segment_query.clear(roots[:, :2], center[:2])
        accepted = clear & connected
        if rejected is not None:
            from gr00t.rl.envs.door.reset_sampling import reset_candidate_is_new
            accepted &= reset_candidate_is_new(roots,yaw,owners,rejected,rejected_valid)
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
                               offset_xy, height, records, grids, rooms, *, rejected=None, rejected_valid=None):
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
            rejected=None if rejected is None else rejected[rows],
            rejected_valid=None if rejected_valid is None else rejected_valid[rows],
        )
    return result
