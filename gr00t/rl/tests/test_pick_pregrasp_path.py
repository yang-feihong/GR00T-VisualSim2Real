"""Generation without post-plan gates; insertion uses the accepted, measured pose."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.motion_math import _euler_xyz_quat
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick import pregrasp_path, rule_grasp
from gr00t.rl.tests.test_pick_grasp_rules import boxes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def pocket(reference):
    return {
        key: reference.new_tensor(value)
        for key, value in {"front_x": 0.10, "back_x": 0.0, "fixed_plane_z": -0.02}.items()
    }


@pytest.mark.parametrize("device", DEVICES)
def test_generation_detours_without_an_inverse_solver(monkeypatch, device):
    from gr00t.rl.auto_open import pose_planning

    start = torch.tensor([[0, 0, 0.5], [0, 0, 0.5]], device=device)
    end = start + start.new_tensor([0.6, 0, 0])
    q = start.new_tensor([[1, 0, 0, 0]]).expand(2, -1)
    state = dict(ee_pos=start, ee_orn=q)

    class Scene:
        supports_query_mask = True

        def __init__(self, blocked):
            self.blocked = blocked

        def select(self, rows):
            return Scene(self.blocked[rows])

    def clearance(scene, p, q, **kwargs):
        distance = (p - p.new_tensor([0.3, 0, 0.5])).norm(dim=-1) - 0.08
        return torch.where(scene.blocked[:, None], distance, 1.0)

    def forbidden(*args, **kwargs):
        pytest.fail("Inverse solving must not veto the generated pregrasp path")

    monkeypatch.setattr(pose_planning, "solve_pose_grid", forbidden)
    scene = Scene(torch.tensor([True, False], device=device))
    collision = SimpleNamespace(gripper_clearance=clearance)
    p, orn, lengths, found, _ = pregrasp_path.plan_pregrasp_path(
        state, end, q, None, collision, scene
    )
    assert found.all()
    assert lengths[0] > 2 and lengths[1] == 2
    torch.testing.assert_close(p[:, 0], start)
    torch.testing.assert_close(p[:, -1], end)
    for row in range(2):
        n = int(lengths[row])
        for edge in range(n - 1):
            assert pregrasp_path.check_edges(
                {k: v[row : row + 1] for k, v in state.items()},
                p[row : row + 1, edge],
                orn[row : row + 1, edge],
                p[row : row + 1, edge + 1],
                orn[row : row + 1, edge + 1],
                None,
                collision,
                scene.select(torch.tensor([row], device=device)),
            ).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("top", [True, False])
@pytest.mark.parametrize("force_top_down", [False, True])
def test_pregrasp_generation_has_no_grip_or_post_path_rejection(
    monkeypatch, device, top, force_top_down
):
    root = torch.zeros(1, 13, device=device)
    root[:, 3] = 1
    state = dict(
        root_states=root,
        object_state=root.clone(),
        ee_pos=root.new_tensor([[0.1, 0.1, 0.6]]),
        ee_orn=root[:, 3:7],
    )
    state["object_state"][:, :3] = root.new_tensor([0.6, 0, 0.45 if top else 1.05])
    points = boxes([[0.06, 0.06, 0.06]], device)
    mask = torch.ones(1, 8, device=device, dtype=torch.bool)
    monkeypatch.setattr(rule_grasp, "gripper_pocket_geometry", lambda *a: pocket(root))

    def generated(local, end, end_q, *args, **kwargs):
        # A planner diagnostic is deliberately false. There is no post-plan
        # valid bit with which to reject the produced trajectory.
        return (
            torch.stack((local["ee_pos"], end), 1),
            torch.stack((local["ee_orn"], end_q), 1),
            torch.tensor([2], device=device),
            torch.tensor([False], device=device),
            end.new_tensor([[0.0, 1.0]]),
        )

    monkeypatch.setattr(rule_grasp, "plan_pregrasp_path", generated)
    path, report = rule_grasp.plan_rule_grasp(
        state,
        points,
        mask,
        root.new_zeros(1),
        None,
        None,
        None,
        0.02,
        capacity=2,
        force_top_down=force_top_down,
    )
    assert path[2].tolist() == [2]  # no capacity-based rejection either
    assert not report["transit_collision_free_route_found"].any()
    assert "grasp_goal_world_m" not in report  # insertion endpoint is not computed yet
    torch.testing.assert_close(path[0][:, -1], report["pregrasp_position_world_m"])
    state_at_end = {**state, "ee_pos": path[0][:, -1]}
    lower, _ = rule_grasp.object_bounds_in_tool(
        state_at_end, path[1][:, -1], points, mask, relative_to_ee=True
    )
    torch.testing.assert_close(lower[:, 0] - 0.10, root.new_tensor([0.08]))
    axis = _quat_rotate(path[1][:, -1], root.new_tensor([1, 0, 0]))
    torch.testing.assert_close(
        axis[:, 2], root.new_tensor([-1.0 if top or force_top_down else 0.0]), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("top", [True, False])
def test_insertion_length_uses_latest_object_and_actual_ee(monkeypatch, device, top):
    from gr00t.rl.tests.test_pick_insertion_feedback import planar_profiles

    planar_profiles(monkeypatch, device)
    root = torch.zeros(1, 13, device=device)
    root[:, 3] = 1
    q = _euler_xyz_quat(root.new_tensor([[torch.pi / 2, torch.pi / 2 if top else 0, 0.4]]))
    axis = _quat_rotate(q, root.new_tensor([1, 0, 0]))
    state = dict(
        root_states=root,
        object_state=root.clone(),
        ee_pos=root.new_tensor([[0.2, 0.1, 0.6]]),
        ee_orn=q,
    )
    state["object_state"][:, :3] = state["ee_pos"] + 0.20 * axis
    points = boxes([[0.06, 0.06, 0.06]], device)
    mask = torch.ones(1, 8, device=device, dtype=torch.bool)
    monkeypatch.setattr(rule_grasp, "gripper_pocket_geometry", lambda *a: pocket(root))
    path, report = rule_grasp.plan_axial_insertion(state, points, mask, 0.02, capacity=512)
    assert report["depth_samples_m"].shape == (1, 50)
    assert report["depth_search_found"].all()
    # The object moves farther away and the measured EE advances slightly.
    latest = {
        **state,
        "ee_pos": state["ee_pos"] + 0.01 * axis,
        "object_state": state["object_state"].clone(),
    }
    latest["object_state"][:, :3] += 0.03 * axis
    changed, detail = rule_grasp.plan_axial_insertion(latest, points, mask, 0.02, capacity=512)
    torch.testing.assert_close(
        detail["insertion_distance_m"], report["insertion_distance_m"] + 0.02
    )
    n = int(changed[2][0])
    p, orn = changed[0][:, :n], changed[1][:, :n]
    torch.testing.assert_close(p[:, 0], latest["ee_pos"])
    offsets = p - latest["ee_pos"][:, None]
    along = (offsets * axis[:, None]).sum(-1)
    # This first path is lateral alignment; axial motion is a subsequent event.
    assert along.abs().max() < 1e-6
    torch.testing.assert_close(orn, q[:, None].expand(-1, n, -1))


@pytest.mark.parametrize("device", DEVICES)
def test_low_top_pregrasp_stages_above_ground_without_changing_orientation(monkeypatch, device):
    ground = torch.tensor([0.0, 3.0], device=device)
    root = torch.zeros(2, 13, device=device)
    root[:, 2], root[:, 3] = ground + 0.51, 1
    objects = root.clone()
    objects[:, :3] = root.new_tensor([0.6, 0, 0.01])
    objects[:, 2] += ground
    q = _euler_xyz_quat(root.new_tensor([[0.2, 1.2, 0.4]])).expand(2, -1)
    state = dict(
        root_states=root,
        object_state=objects,
        ee_orn=q,
        ee_pos=root.new_tensor([[0.3, 0, 0.5]]).expand(2, -1).clone(),
    )
    state["ee_pos"][:, 2] += ground
    points = boxes([[0.02, 0.02, 0.02]] * 2, device)
    mask = torch.ones(2, 8, dtype=torch.bool, device=device)
    monkeypatch.setattr(rule_grasp, "gripper_pocket_geometry", lambda *a: pocket(root))

    def generated(local, end, end_q, *args, **kwargs):
        return (
            torch.stack((local["ee_pos"], end), 1),
            torch.stack((local["ee_orn"], end_q), 1),
            torch.full((2,), 2, device=device),
            torch.ones(2, dtype=torch.bool, device=device),
            end.new_tensor([[0.0, 1.0]]).expand(2, -1),
        )

    monkeypatch.setattr(rule_grasp, "plan_pregrasp_path", generated)
    path, report = rule_grasp.plan_rule_grasp(state, points, mask, ground, None, None, None, 0.02)
    torch.testing.assert_close(
        report["pregrasp_position_world_m"][:, 2] - ground, ground.new_full((2,), 0.30)
    )
    assert (report["pregrasp_tip_standoff_m"] > 0.08).all()
    axis = _quat_rotate(path[1][:, -1], root.new_tensor([1, 0, 0]))
    torch.testing.assert_close(axis[:, 2], ground.new_full((2,), -1.0))
    assert report["ee_additional_roll_rad"].eq(0).all()
    assert report["ee_additional_yaw_rad"].eq(0).all()
