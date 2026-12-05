"""Room acceptance filters the original proposal stream; it never relocates it."""
import math

import numpy as np
import pytest
import torch

from gr00t.rl.envs.door.reset_sampling import camera_candidates, reset_uniform, sample_door_resets
from gr00t.rl.scene.collision_grid import CollisionGrid
from gr00t.rl.vlnverse_doors.reset_sampling import sample_room_reset, sample_grouped_room_resets, scene_pose_transform


class Geometry:
    nonfoot=torch.tensor([True])
    half = torch.tensor([[.05, .05, .05]])

    def local_boxes(self, joints):
        count = len(joints)
        return torch.zeros(count, 1, 3), torch.eye(3).expand(count, 1, 3, 3)

    def collision_free(self, roots, yaw, owners, local, obstacles):
        return torch.ones(len(roots), dtype=torch.bool)


class EmptyRoom:
    def clear(self, corners, margin):
        return torch.ones(corners.shape[:-2], dtype=torch.bool)


def test_grouped_reset_preserves_each_seed_pose_and_batches_room_queries():
    class CountingRoom(EmptyRoom):
        def __init__(self):
            self.calls = 0

        def clear(self, corners, margin):
            self.calls += 1
            return super().clear(corners, margin)

    seeds = torch.tensor([1700, 200001, 1715, 1701, 1716])
    joints = torch.zeros(5, 1)
    widths = torch.tensor([.8, 1., 1.2, .9, 1.1])
    records = [dict(center=[0., 0., 0.], yaw_rad=.47),
               dict(center=[1., -.5, .009], yaw_rad=-math.pi / 2)]
    first, second = CountingRoom(), CountingRoom()
    grids = [CollisionGrid([-5, -5], [5, 5], .02), CollisionGrid([-5, -5], [5, 5], .02)]
    owners = [0, 1, 0, 1, 0]
    sides = [1., -1., 1., -1., 1.]
    rooms = [first, second]
    expected = torch.cat([
        sample_room_reset(seeds[i:i+1], joints[i:i+1], Geometry(), (), widths[i:i+1],
                          sides[i], (.46, 0.), .545,
                          center=records[owner]['center'], door_yaw=records[owner]['yaw_rad'],
                          grid=grids[owner], room=rooms[owner])
        for i, owner in enumerate(owners)
    ])
    first.calls = second.calls = 0
    actual = sample_grouped_room_resets(
        seeds, joints, Geometry(), (), widths, sides, (.46, 0.), .545,
        [records[o] for o in owners], [grids[o] for o in owners], [rooms[o] for o in owners])
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert first.calls == second.calls == 1


def arguments(side):
    return (torch.tensor([1700, 1715, 200001]), torch.zeros(3, 1), Geometry(), (),
            torch.tensor([.8, 1., 1.2]), side, (.46, 0.), .545)


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('yaw', [0., .47, math.pi / 2])
def test_empty_room_keeps_original_selected_pose_and_heading(side, yaw):
    args = arguments(side)
    baseline = sample_door_resets(*args)
    center = [1., -.5, .009]
    actual = sample_room_reset(*args, center=center, door_yaw=yaw,
                               grid=CollisionGrid([-5, -5], [5, 5], .02), room=EmptyRoom())
    position, heading = scene_pose_transform(center, yaw)(baseline[:, :3], baseline[:, 3])
    torch.testing.assert_close(actual[:, :3], position, atol=0., rtol=0.)
    torch.testing.assert_close(actual[:, 3], heading, atol=0., rtol=0.)


def test_rejection_continues_original_rng_round_without_fallback():
    args = arguments(1.)
    calls = []

    def accept(roots, yaw, owners):
        calls.append(roots.clone())
        return torch.full((len(roots),), len(calls) > 1, dtype=torch.bool)

    actual = sample_door_resets(*args, extra_acceptance=accept)
    uniform = reset_uniform(args[0], 192, 524287, 1).reshape(-1, 64, 3)
    roots, yaw, visible = camera_candidates(uniform, args[4], args[5], args[6], args[7])
    first = visible.long().argmax(-1)
    rows = torch.arange(3)
    expected = torch.cat([roots[rows, first], yaw[rows, first, None]], -1)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert len(calls) == 2


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('yaw', [0., .47, math.pi / 2])
def test_wall_rejects_separated_spawns_and_whole_body_intersections(side, yaw):
    from gr00t.rl.vlnverse_doors.room_geometry import RoomGeometry
    import cv2

    normal = np.array([math.cos(yaw), math.sin(yaw)])
    tangent = np.array([-normal[1], normal[0]])
    ends = side * .9 * normal + np.array([[-4.], [4.]]) * tangent
    wall = np.array([[*ends[0], .1], [*ends[1], .1], [*ends[1], 1.2], [*ends[0], 1.2]])
    room = RoomGeometry(wall[[[0, 1, 2], [0, 2, 3]]].astype(np.float32), 'cpu')
    grid = CollisionGrid([-5, -5], [5, 5], .02)
    cv2.line(grid.occupied, tuple(grid.pixels(ends[0])), tuple(grid.pixels(ends[1])), 1, 1)
    pose = sample_room_reset(*arguments(side), center=[0., 0., 0.], door_yaw=yaw, grid=grid, room=room)
    signed = pose[:, :2] @ torch.tensor(side * normal, dtype=torch.float32)
    assert (signed < .9).all()  # A free position beyond the wall is rejected too.
    assert (signed >= 0.).all()
    for point in pose[:, :2].numpy():
        assert grid.line_free(point, [0., 0.], 0.)
    # The rotated body, rather than just its root point, clears the wall.
    signs = torch.tensor([[x, y, z] for x in (-.05, .05) for y in (-.05, .05) for z in (-.05, .05)])
    c, s = pose[:, 3].cos(), pose[:, 3].sin()
    rotation = torch.zeros(3, 3, 3)
    rotation[:, 0, 0] = rotation[:, 1, 1] = c
    rotation[:, 0, 1] = -s; rotation[:, 1, 0] = s; rotation[:, 2, 2] = 1.
    corners = torch.einsum('rij,kj->rki', rotation, signs) + pose[:, None, :3]
    assert room.clear(corners, margin=0.).all()


def test_exhausted_room_rejection_raises_instead_of_accepting_static_fallback():
    class BlockedRoom:
        def clear(self, corners, margin):
            return torch.zeros(corners.shape[:-2], dtype=torch.bool)

    with pytest.raises(RuntimeError, match='65536 candidates'):
        sample_room_reset(*arguments(1.), center=[0., 0., 0.], door_yaw=0.,
                          grid=CollisionGrid([-4, -4], [4, 4], .02), room=BlockedRoom())


def test_extended_budget_continues_original_stream_after_eight_rejected_rounds():
    args = arguments(1.)
    calls = []

    def accept(roots, yaw, owners):
        calls.append(roots.clone())
        return torch.full((len(roots),), len(calls) > 8, dtype=torch.bool)

    with pytest.raises(RuntimeError, match='512 candidates'):
        sample_door_resets(*args, extra_acceptance=accept)
    calls.clear()
    actual = sample_door_resets(*args, extra_acceptance=accept, max_candidates=8192)
    uniform = reset_uniform(args[0], 192, 524287, 8).reshape(-1, 64, 3)
    roots, yaw, visible = camera_candidates(uniform, args[4], args[5], args[6], args[7])
    first = visible.long().argmax(-1)
    expected = torch.cat([roots[torch.arange(3), first], yaw[torch.arange(3), first, None]], -1)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert len(calls) == 9


def test_initial_door_connectivity_does_not_inflate_the_position_segment():
    from gr00t.rl.robot_control.initialization_safety import scene_segment_query
    def door_line_free(grid,start,end):
        return bool(scene_segment_query(grid,"cpu").clear(torch.tensor([start]),torch.tensor([end]))[0])
    grid = CollisionGrid([-2, -2], [2, 2], .02)
    x, y = grid.pixels([0., .04])
    grid.occupied[y, x] = 1
    assert door_line_free(grid, [-1., 0.], [1., 0.])
    x, y = grid.pixels([0., 0.])
    grid.occupied[y, x] = 1
    assert not door_line_free(grid, [-1., 0.], [1., 0.])


def test_buried_door_leaf_base_does_not_lower_robot_through_world_ground():
    # Actual0220 room has floor Z=0 but door-leaf base Z=-90.645mm.
    roots = torch.tensor([[1.0, 0.2, 0.545], [2.0, -0.3, 0.545]])
    yaw = torch.tensor([0.1, -0.2])
    center = (-2.446757799237643, -3.6091645519829885, -0.09064504514092342)
    placed, heading = scene_pose_transform(center, 0.0)(roots, yaw)
    assert torch.equal(placed[:, 2], roots[:, 2])
    assert torch.allclose(placed[:, :2], roots[:, :2] + roots.new_tensor(center[:2]))
    assert torch.equal(heading, yaw)


def test_room_retry_excludes_previous_failed_draw_without_bypassing_safety():
    args=arguments(1.)
    grid=CollisionGrid([-5,-5],[5,5],.02);room=EmptyRoom()
    original=sample_room_reset(*args,center=[0.,0.,0.],door_yaw=0.,grid=grid,room=room)
    retry=sample_room_reset(*args,center=[0.,0.,0.],door_yaw=0.,grid=grid,room=room,
        rejected=original[:,None],rejected_valid=torch.ones(len(original),1,dtype=torch.bool))
    assert not torch.isclose(original,retry,atol=1e-5,rtol=0).all(-1).any()
