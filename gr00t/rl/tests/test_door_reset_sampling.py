import math

import numpy as np
import pytest
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.envs.door.reset_sampling import (
    RobotResetGeometry, camera_candidates, collider_boxes, pack_door_reset_obstacles,
    reset_uniform, sample_door_resets,
)
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.utils.b2z1_asset import ROBOT_USD


@pytest.fixture(scope="module")
def model():
    stage = Usd.Stage.Open(str(ROBOT_USD))
    names = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    return RobotResetGeometry(names, "cuda" if torch.cuda.is_available() else "cpu"), names


def joints(model, count):
    geometry, names = model
    values = torch.zeros(count, len(names), device=geometry.half.device)
    for i, name in enumerate(names):
        if "thigh" in name:
            values[:, i] = .8
        elif "calf" in name:
            values[:, i] = -1.5
        elif name in [f"joint{j}" for j in range(1, 7)]:
            values[:, i] = [-1.57, 1.75, -.785, -.93, 0., 0.][int(name[-1]) - 1]
    return values


def door_obstacles(count, device):
    stage = Usd.Stage.CreateInMemory()
    env = UsdGeom.Xform.Define(stage, "/World/envs/env_0").GetPrim()
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_0/door").GetPrim()
    for name, center, half in (
        ("panel", (0., 0., 1.), (.02, .5, 1.)),
        ("left", (-.02, 5.25, 1.4), (.05, 4.75, 1.4)),
        ("right", (-.02, -5.25, 1.4), (.05, 4.75, 1.4)),
        ("handle", (.07, .35, .9), (.10, .08, .02)),
    ):
        cube = UsdGeom.Cube.Define(stage, f"{root.GetPath()}/{name}")
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3d(*half))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    parts = collider_boxes(stage, root, relative_to=env)
    return pack_door_reset_obstacles([(parts, 1.)] * count, device)


def test_room_reset_accepts_float32_proposals_with_real_float64_robot_boxes(model):
    from gr00t.rl.scene.collision_grid import CollisionGrid
    from gr00t.rl.vlnverse_doors.reset_sampling import sample_room_reset

    geometry, _ = model
    q = joints(model, 3)
    assert q.dtype == torch.float32
    assert geometry.local_boxes(q)[1].dtype == torch.float64
    obstacles, widths = door_obstacles(3, q.device)
    checked = []

    class Room:
        def clear(self, corners, margin):
            checked.append(corners.dtype)
            return torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)

    pose = sample_room_reset(torch.arange(3, device=q.device) + 1700,
        q, geometry, obstacles, widths, 1., (.46, 0.), .545,
        center=[0., 0., 0.], door_yaw=.47,
        grid=CollisionGrid([-5, -5], [5, 5], .02), room=Room())
    assert checked and set(checked) == {torch.float64}
    assert pose.dtype == torch.float32 and torch.isfinite(pose).all()
    from gr00t.rl.vlnverse_doors.native_approach import robot_corners
    quaternion = q.new_tensor([0., 0., 0., 1.]).expand(3, -1)
    corners = robot_corners(geometry, q, pose[:, :3], quaternion)
    assert corners.dtype == torch.float64 and torch.isfinite(corners).all()


def test_fk_includes_actual_randomized_arm_and_all_colliders(model):
    geometry, names = model
    positions = joints(model, 8)
    ids = [names.index(f"joint{i}") for i in range(1, 7)]
    positions[:, ids] += (reset_uniform(torch.arange(8, device=positions.device), 6, 13) - .5) * .5
    transforms = geometry.body_transforms(positions)
    zeros = positions.new_zeros((8, 3))
    quaternion = positions.new_tensor([0., 0., 0., 1.]).expand(8, 4)
    expected, rotation, _ = b2z1_gripper_pose_and_jacobian(
        zeros.double(), quaternion.double(), positions[:, ids].double())
    actual = transforms[:, geometry.names.index("gripper_link")]
    torch.testing.assert_close(actual[:, :3, 3], expected, atol=3e-6, rtol=0)
    torch.testing.assert_close(actual[:, :3, :3], rotation, atol=3e-6, rtol=0)
    stage=Usd.Stage.Open(str(ROBOT_USD))
    authored=[part for body in Usd.PrimRange(stage.GetDefaultPrim())
              if body.HasAPI(UsdPhysics.RigidBodyAPI)
              for part in collider_boxes(stage,body,relative_to=body)]
    assert len(geometry.half)==len(authored)
    assert {geometry.names[i] for i in geometry.body_indices.tolist()} >= {
        "base_link", "link00", "link02", "link03", "link04", "link06",
        "gripperMover", "FL_foot", "FR_foot", "RL_foot", "RR_foot",
    }


@pytest.mark.parametrize("side", [-1., 1.])
def test_selected_resets_cover_current_side_and_satisfy_constraints(model, side):
    geometry, _ = model
    count = 256
    seeds = torch.arange(count, device=geometry.half.device) + 100000
    q = joints(model, count)
    ids = [model[1].index(f"joint{i}") for i in range(1, 7)]
    q[:, ids] += (reset_uniform(seeds, 6, 65537) - .5) * .5
    obstacles, widths = door_obstacles(count, seeds.device)
    pose = sample_door_resets(seeds, q, geometry, obstacles, widths, side, (.46, 0), .545)
    camera = pose[:, :2] + .46 * torch.stack((pose[:, 3].cos(), pose[:, 3].sin()), -1)
    assert ((camera.norm(dim=-1) <= 3.000001) & (camera[:, 0] * side >= 0)).all()
    assert (pose[:, 0] * side >= 0).all()
    assert (camera[:, 1].abs() > 2).any()
    assert (camera[:, 0].abs() < .75).any()
    assert (camera.norm(dim=-1) > 2.8).any()
    assert geometry.collision_free(pose[:, :3], pose[:, 3], torch.arange(count, device=seeds.device),
                                   geometry.local_boxes(q), obstacles).all()
    bearings = []
    for y in (-.5, .5):
        delta = torch.stack((-camera[:, 0], y - camera[:, 1]), -1)
        angle = torch.atan2(delta[:, 1], delta[:, 0]) - pose[:, 3]
        bearings.append(torch.atan2(angle.sin(), angle.cos()))
    arc = torch.atan2((bearings[1] - bearings[0]).sin(), (bearings[1] - bearings[0]).cos())
    center = bearings[0] + arc / 2
    assert (torch.atan2(center.sin(), center.cos()).abs() <= math.pi / 3 + arc.abs() / 2 + 1e-6).all()


def test_camera_endpoint_intersection_does_not_require_center_in_view():
    radius = math.hypot(1, .6)
    u = torch.tensor([[[radius / 3, math.atan2(.6, 1) / math.pi + .5, (math.pi - math.radians(80)) / (2 * math.pi)]]])
    root, yaw, valid = camera_candidates(u, torch.tensor([1.]), 1., (.46, 0), .545)
    assert valid.item()
    center_angle = math.atan2(-.6, -1) + math.radians(80)
    assert abs(center_angle) > math.pi / 3


def test_gpu_rng_is_batch_and_row_order_independent():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = torch.tensor([100000, 100007, 200003], device=device)
    batch = reset_uniform(seeds, 192, 65537)
    torch.testing.assert_close(batch[1:2], reset_uniform(seeds[1:2], 192, 65537), atol=0, rtol=0)
    torch.testing.assert_close(batch.flip(0), reset_uniform(seeds.flip(0), 192, 65537), atol=0, rtol=0)
    assert (batch >= 0).all() and (batch < 1).all()


@pytest.mark.parametrize("side", [-1., 1.])
def test_camera_radius_is_uniform_not_area_weighted(side):
    uniform = torch.full((1, 1000, 3), .5)
    uniform[0, :, 0] = (torch.arange(1000) + .5) / 1000
    root, yaw, _ = camera_candidates(uniform, torch.tensor([1.]), side, (.46, 0), .545)
    camera = root[..., :2] + .46 * torch.stack((yaw.cos(), yaw.sin()), -1)
    radius = camera.norm(dim=-1)
    torch.testing.assert_close(radius, uniform[..., 0] * 3)
    assert radius.mean().item() == pytest.approx(1.5)
    assert (radius < 1.5).sum().item() == 500


def test_obstacle_bounds_include_capsule_hemispheres():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
    capsule = UsdGeom.Capsule.Define(stage, "/Root/Handle")
    capsule.CreateRadiusAttr(.1)
    capsule.CreateHeightAttr(.4)
    capsule.CreateAxisAttr("Y")
    UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
    parts = collider_boxes(stage, root)
    np.testing.assert_allclose(parts[0][3], [.1, .3, .1])


@pytest.mark.parametrize('side', [-1., 1.])
def test_reset_rejects_correct_side_positions_below_controller_minimum(side):
    from gr00t.rl.envs.door.reset_sampling import MIN_DOOR_RESET_SIDE_DISTANCE_M
    # Zero camera offset isolates the root-side clearance from visibility.
    uniform = torch.tensor([[[.214/3, .5, .5 if side < 0 else 0.],
                             [.26/3, .5, .5 if side < 0 else 0.]]])
    roots, _, valid = camera_candidates(uniform, torch.tensor([1.]), side, (0.,0.), .545)
    assert (side*roots[0,0,0]) < MIN_DOOR_RESET_SIDE_DISTANCE_M
    assert valid.tolist() == [[False, True]]
