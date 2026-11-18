import math
import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor

from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory, wrapped_angle
from gr00t.rl.auto_open.base_trajectory import frame_traversal_waypoints, panel_station_waypoints
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_math import track_base_pose


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_fixed_forward_route_allows_early_stop_and_endpoint_updates(device):
    bank = BasePoseTrajectory(1, device)
    rows = torch.tensor([0], device=device)
    start = torch.tensor([[0., .4, 0.]], device=device)
    forward = torch.tensor([[1., 0.]], device=device)
    route = panel_station_waypoints(
        start, torch.zeros(1, 2, device=device), forward,
        torch.tensor([[2., 0.]], device=device), torch.zeros(1, device=device),
    )
    bank.install(rows, start, route, .02)
    prefix = bank.first_segment_end[rows].clone()
    target = torch.tensor([[.3, 0.]], device=device)
    bank.index[:] = prefix + 61
    pose, velocity, prefix_done, at_target = bank.sample_forward_target(rows, target, forward, prefix)
    assert prefix_done.all() and at_target.all()
    torch.testing.assert_close(pose[:, :2], target)
    assert not velocity.any()
    assert bank.index.item() == int(prefix[0]) + 61 < bank.length.item() - 1
    target[:, 0] = .6
    previous = pose.clone()
    pose, velocity, _, at_target = bank.sample_forward_target(rows, target, forward, prefix)
    assert not at_target.any()
    assert bank.index.item() == int(prefix[0]) + 62
    assert (pose[:, :2] - previous[:, :2]).abs().max() <= .005001
    assert velocity[0, 0] > 0


@pytest.mark.parametrize("device", DEVICES)
def test_forward_target_does_not_clip_or_stop_lateral_prefix(device):
    bank = BasePoseTrajectory(1, device)
    rows = torch.tensor([0], device=device)
    start = torch.tensor([[0., .4, 0.]], device=device)
    forward = torch.tensor([[1., 0.]], device=device)
    route = panel_station_waypoints(
        start, torch.zeros(1, 2, device=device), forward,
        torch.tensor([[2., 0.]], device=device), torch.zeros(1, device=device),
    )
    bank.install(rows, start, route, .02)
    _, velocity, prefix_done, at_target = bank.sample_forward_target(
        rows, torch.zeros(1, 2, device=device), forward, torch.tensor([80], device=device)
    )
    assert not prefix_done.any() and not at_target.any()
    assert velocity[0, 1] < 0 and bank.index.item() == 1


@pytest.mark.parametrize("device", DEVICES)
def test_runtime_progress_counter_matches_trajectory_index_dtype(device):
    owner = SimpleNamespace(
        stage_steps=torch.zeros(2, dtype=torch.int32, device=device),
        through_trajectory=BasePoseTrajectory(2, device),
    )
    source = ast.parse(textwrap.dedent(inspect.getsource(TensorDoorFSM.__init__)))
    assignment = next(
        node
        for node in ast.walk(source)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "through_path_previous_index"
            for target in node.targets
        )
    )
    counter = eval(
        compile(ast.Expression(assignment.value), "<runtime-init>", "eval"),
        {"torch": torch, "self": owner},
    )
    rows = torch.tensor([1, 0], device=device)
    counter[rows] = owner.through_trajectory.index[rows]
    assert counter.dtype == owner.through_trajectory.index.dtype


@pytest.mark.parametrize("device", DEVICES)
def test_speed_limits_shortest_yaw_and_batch_independence(device):
    start = torch.tensor([[1.0, 2.0, math.radians(179.0)], [0.0, 0.0, 0.0]], device=device)
    waypoints = torch.tensor(
        [
            [[0.8, 2.0, math.radians(179.0)], [2.0, 3.0, math.radians(-179.0)]],
            [[-0.2, 0.0, 0.0], [0.5, 0.5, 1.0]],
        ],
        device=device,
    )
    bank = BasePoseTrajectory(2, device)
    bank.install(torch.arange(2, device=device), start, waypoints, 0.02)
    for row in range(2):
        n = bank.length[row]
        delta = bank.poses[row, 1:n] - bank.poses[row, : n - 1]
        assert torch.linalg.vector_norm(delta[:, :2], dim=-1).max() <= 0.25 * 0.02 + 1e-6
        assert wrapped_angle(delta[:, 2]).abs().max() <= 0.40 * 0.02 + 1e-6
        torch.testing.assert_close(bank.poses[row, n - 1], waypoints[row, -1], atol=0, rtol=0)
        assert not bank.velocities[row, n - 1 :].any()
        single = BasePoseTrajectory(1, device)
        single.install(
            torch.tensor([0], device=device), start[row : row + 1], waypoints[row : row + 1], 0.02
        )
        assert torch.equal(bank.poses[row], single.poses[0])
        assert torch.equal(bank.velocities[row], single.velocities[0])


def test_sampling_advances_every_frame_and_holds_the_endpoint():
    bank = BasePoseTrajectory(1, "cpu", capacity=512)
    bank.install(
        torch.tensor([0]),
        torch.zeros(1, 3),
        torch.tensor([[[0.1, 0.0, 1.0], [1.0, 0.0, 1.0]]]),
        0.02,
    )
    for frame in range(20):
        pose, _, _ = bank.sample(torch.tensor([0]))
        torch.testing.assert_close(pose, bank.poses[:, frame])
        assert bank.index.item() == frame + 1
    bank.index[:] = bank.length - 1
    pose, velocity, complete = bank.sample(torch.tensor([0]))
    assert complete.item() and not velocity.any()
    torch.testing.assert_close(pose, torch.tensor([[1.0, 0.0, 1.0]]))


def test_through_route_uses_actual_depth_without_retreating():
    start = torch.tensor([[0.4, -0.7, 2.0]])
    route = frame_traversal_waypoints(
        start,
        torch.zeros(1, 2),
        torch.tensor([[-1.0, 0.0]]),
        torch.tensor([[-1.4, 0.0, math.pi]]),
    )
    torch.testing.assert_close(route[0, 0], planning_tensor(torch.tensor([0.4, 0.0, math.pi])))
    assert route[0, 1, 0] < 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pull", [False, True])
def test_through_lateral_offset_moves_alignment_and_entire_straight_segment(device, pull):
    frame = torch.tensor([[2., 3.], [-4., 5.]], device=device)
    forward = torch.tensor([[1., 0.], [-1., 0.]], device=device)
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    offset = torch.tensor([.07, -.06], device=device)
    yaw = torch.tensor([0., math.pi], device=device)
    start = torch.cat((frame - .6 * forward + .8 * lateral, (yaw + .3)[:, None]), -1)
    finish = torch.cat((frame + 1.4 * forward + offset[:, None] * lateral, yaw[:, None]), -1)
    anchor = torch.tensor([[.3, -.07], [.3, .07]], device=device) if pull else None
    route = frame_traversal_waypoints(
        start, frame, forward, finish, body_anchor_xy=anchor,
        frame_half_width=torch.full((2,), .5, device=device) if pull else None,
    )
    torch.testing.assert_close(((route[:, -2:, :2] - frame[:, None]) * lateral[:, None]).sum(-1),
                               planning_tensor(offset[:, None].expand(-1, 2)), atol=1e-6, rtol=0)
    bank = BasePoseTrajectory(2, device)
    rows = torch.arange(2, device=device)
    bank.install(rows, start, route, .02, body_anchor_xy=anchor, prefix_segments=2 if pull else 1)
    for i in range(2):
        straight = bank.poses[i, bank.first_segment_end[i]:bank.length[i], :2]
        actual = ((straight - frame[i]) * lateral[i]).sum(-1)
        torch.testing.assert_close(actual, offset[i].expand_as(actual), atol=2e-6, rtol=0)
    if pull:
        shoulder_entry = route[:, 0, :2] + torch.stack((
            start[:, 2].cos()*anchor[:, 0] - start[:, 2].sin()*anchor[:, 1],
            start[:, 2].sin()*anchor[:, 0] + start[:, 2].cos()*anchor[:, 1],
        ), -1)
        side = ((shoulder_entry - frame) * lateral).sum(-1)
        torch.testing.assert_close(side, torch.full_like(side, .5), atol=1e-6, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_panel_station_is_one_lateral_then_forward_trajectory(device):
    start = torch.tensor([[-1., .4, 0.], [1., -.4, math.pi]], device=device)
    forward = torch.tensor([[1., 0.], [-1., 0.]], device=device)
    finish = torch.tensor([[-.4, 0.], [.4, 0.]], device=device)
    yaw = torch.tensor([0., math.pi], device=device)
    route = panel_station_waypoints(start, torch.zeros(2, 2, device=device), forward, finish, yaw)
    torch.testing.assert_close(route[:, 0, :2], planning_tensor(torch.tensor([[-1., 0.], [1., 0.]], device=device)))
    bank = BasePoseTrajectory(2, device)
    rows = torch.arange(2, device=device)
    bank.install(rows, start, route, .02)
    torch.testing.assert_close(bank.poses[:, 0, :2], start[:, :2])
    torch.testing.assert_close(wrapped_angle(bank.poses[:, 0, 2] - start[:, 2]), torch.zeros(2, device=device))
    lateral_end = bank.first_segment_end.clone()
    bank.index[:] = lateral_end
    pose, velocity, complete = bank.sample(rows)
    assert not complete.any()
    assert (velocity[:, :2] * forward).sum(-1).min() > 0
    bank.index[:] = bank.length - 1
    pose, velocity, complete = bank.sample(rows)
    assert complete.all()
    torch.testing.assert_close(pose[:, :2], finish)


@pytest.mark.parametrize("device", DEVICES)
def test_through_reference_never_moves_backward_from_any_entry_depth(device):
    start = torch.tensor([[.2, .3, 2.], [-.2, -.3, -2.]], device=device)
    forward = torch.tensor([[-1., 0.], [1., 0.]], device=device)
    finish = torch.tensor([[-1.4, 0., math.pi], [1.4, 0., 0.]], device=device)
    route = frame_traversal_waypoints(start, torch.zeros(2, 2, device=device), forward, finish)
    bank = BasePoseTrajectory(2, device)
    bank.install(torch.arange(2, device=device), start, route, .02)
    delta = bank.poses[:, 1:, :2] - bank.poses[:, :-1, :2]
    assert (delta * forward[:, None]).sum(-1).min() >= -1e-7


def test_tracking_feedforward_preserves_nominal_velocity():
    root = torch.zeros(1, 13)
    root[:, 3] = 1.0
    root[:, 7] = 0.25
    root[:, 12] = 0.4
    command, _, _ = track_base_pose(
        root,
        torch.zeros(1, 2),
        torch.zeros(1),
        torch.zeros(1, 2),
        torch.zeros(1),
        minimum_speed_toward_target_only=False,
        reference_velocity_world=torch.tensor([[0.25, 0.0, 0.4]]),
    )
    torch.testing.assert_close(command, torch.tensor([[0.25, 0.0, 0.4]]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pull_door", [False, True])
def test_through_builds_start_only_when_motion_is_released(device, pull_door):
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.pull_door = pull_door
    fsm.device = torch.device(device)
    fsm.Stage = SimpleNamespace(PASS_THROUGH_DOORWAY=1, SUCCESS=2)
    fsm.stage = torch.ones(1, dtype=torch.int64, device=device)
    fsm.through_trajectory = BasePoseTrajectory(1, device)
    fsm.through_motion_ready = torch.zeros(1, dtype=torch.bool, device=device)
    fsm.through_stop_latched = torch.zeros_like(fsm.through_motion_ready)
    fsm.through_command_xy = torch.tensor([[-1.4, 0.]], device=device)
    fsm.through_command_yaw = torch.tensor([math.pi], device=device)
    from gr00t.rl.auto_open.doorway_clearance import DoorwayProjection
    fsm.hinge_idx = 0
    fsm.through_lateral_offset = torch.tensor([.04], device=device)
    fsm.through_command_xy[:, 1] = -.04
    fsm.passage_lateral_direction = torch.ones(1, device=device)
    fsm.passage_frame_room = torch.full((1,), .3, device=device)
    fsm.passage_sampling_radius = torch.full((1,), .05, device=device)
    fsm.doorway_projection = DoorwayProjection(
        torch.ones(1, 1, device=device), torch.zeros(1, 1, device=device),
        torch.tensor([.14], device=device), torch.tensor([.64], device=device))
    fsm.initial_door_root = torch.zeros(1, 3, device=device)
    fsm.door_forward = torch.tensor([[-1., 0., 0.]], device=device)
    fsm.dt = .02
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), -.1, device=device)
    fsm.base_target = lambda *args, **kwargs: (None, torch.ones(1, device=device), torch.zeros(1, device=device))
    arm_targets = []
    fsm.arm_joint_target = lambda rows, target, buffers: arm_targets.append(target.clone())
    fsm.gripper_target = lambda *args: None
    fsm.middle_arm_joint_target = torch.zeros(1, 6, device=device)
    fsm.through_retracted_joint_target = torch.zeros_like(fsm.middle_arm_joint_target)
    fsm.through_middle_started = torch.zeros(1, dtype=torch.bool, device=device)
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6, device=device))
    fsm.q_closed = torch.zeros(1, device=device)
    fsm.pending_station_distance = torch.zeros(1, device=device)
    fsm.pending_yaw_error = torch.zeros(1, device=device)
    root = torch.zeros(1, 13, device=device)
    root[:, :4] = torch.tensor([[.2, .3, .5, 1.]], device=device)
    state = {"root_states": root, "dof_pos": torch.arange(6, device=device)[None].float()*.1+.3}
    state["door_joint_position"] = torch.acos(torch.tensor([[.02]], device=device))
    fsm.front_shoulder_body_indices = torch.tensor([0, 1], device=device)
    fsm.hinge_world = torch.zeros(1, 3, device=device)
    fsm.door_normal = -fsm.door_forward
    fsm.pull_wall_front = torch.zeros(1, device=device)
    state["robot_body_state_w"] = torch.tensor(
        [[[.48, .15, .5], [.48, .45, .5]]], device=device
    )
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    assert fsm.through_trajectory.length.item() == 0
    assert fsm.through_trajectory.index.item() == 0
    if pull_door:
        torch.testing.assert_close(arm_targets[-1], state["dof_pos"])
    root[:, :2] = torch.tensor([[.25, .2]], device=device)
    fsm.through_motion_ready[:] = True
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    # Motion readiness requests stage planning; command tracking never invents a route.
    assert fsm.through_trajectory.length.item() == 0
    start = torch.cat((root[:, :2], torch.zeros(1, 1, device=device)), -1)
    goal = torch.cat((fsm.through_command_xy, fsm.through_command_yaw[:, None]), -1)
    fsm.through_trajectory.install(torch.tensor([0], device=device), start, goal[:, None], .02)
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    torch.testing.assert_close(fsm.through_lateral_offset, torch.tensor([.04], device=device))
    torch.testing.assert_close(fsm.through_trajectory.poses[:, 0, :2], root[:, :2])
    assert fsm.through_trajectory.index.item() == 1
    expected = state["dof_pos"].clone()
    torch.testing.assert_close(arm_targets[-1], expected)
    state["dof_pos"] += .05
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    torch.testing.assert_close(arm_targets[-1], expected)
    boundary = fsm.through_trajectory.first_segment_end.clone()
    fsm.through_trajectory.index[:] = boundary - 1
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    torch.testing.assert_close(arm_targets[-1], expected)
    assert torch.equal(fsm.through_trajectory.index, boundary)
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    torch.testing.assert_close(arm_targets[-1], expected)
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), .94, device=device)
    fsm.command_pass_through_doorway(state, SimpleNamespace())
    torch.testing.assert_close(arm_targets[-1], fsm.middle_arm_joint_target)


@pytest.mark.parametrize("device", DEVICES)
def test_through_preserves_shoulder_wall_distance_at_every_alignment_sample(device):
    headings = torch.tensor([0., math.pi/2, math.pi, -math.pi/2], device=device).repeat_interleave(6)
    turns = torch.tensor([-.95, -.6, -.2, .2, .6, .95], device=device).repeat(4)
    forward = torch.stack((headings.cos(), headings.sin()), -1)
    lateral = torch.stack((-headings.sin(), headings.cos()), -1)
    frame = torch.tensor([3., -2.], device=device).expand(24, -1)
    xy = frame - .6 * forward + turns.sign()[:, None] * .7 * lateral
    start = torch.cat((xy, wrapped_angle(headings + turns)[:, None]), -1)
    anchor = torch.stack((torch.full_like(turns, .28), turns.sign() * .17), -1)
    finish = torch.cat((frame + 1.334 * forward, headings[:, None]), -1)
    route = frame_traversal_waypoints(start, frame, forward, finish, body_anchor_xy=anchor)
    bank = BasePoseTrajectory(24, device)
    bank.install(torch.arange(24, device=device), start, route, .02, body_anchor_xy=anchor)
    for row in range(24):
        n = int(bank.length[row])
        pose = bank.poses[row, :n]
        c, s = pose[:, 2].cos(), pose[:, 2].sin()
        shoulder = pose[:, :2] + torch.stack(
            (c*anchor[row, 0]-s*anchor[row, 1], s*anchor[row, 0]+c*anchor[row, 1]), -1
        )
        prefix_end = int(bank.first_segment_end[row])
        distance = ((shoulder[:prefix_end+1]-frame[row])*forward[row]).sum(-1)
        torch.testing.assert_close(distance, distance[:1].expand_as(distance), atol=2e-6, rtol=0)
        torch.testing.assert_close(pose[0, :2], start[row, :2], atol=1e-6, rtol=0)
        assert wrapped_angle(pose[0, 2]-start[row, 2]).abs() < 1e-6
        torch.testing.assert_close(pose[-1], finish[row], atol=1e-6, rtol=0)
        torch.testing.assert_close(pose[prefix_end, :2], command_tensor(route[row, 0, :2]), atol=2e-6, rtol=0)
        assert wrapped_angle(pose[prefix_end, 2]-route[row, 0, 2]).abs() < 1e-6
        # The trunk must compensate for yaw; preserving trunk depth would fail this case.
        assert abs(((pose[prefix_end, :2]-pose[0, :2])*forward[row]).sum()) > .005
        delta = pose[1:] - pose[:-1]
        assert torch.linalg.vector_norm(delta[:, :2], dim=-1).max() <= .005002
        assert wrapped_angle(delta[:, 2]).abs().max() <= .008002
        assert ((delta[prefix_end:, :2])*forward[row]).sum(-1).min() >= -1e-6
        single = BasePoseTrajectory(1, device)
        single.install(torch.tensor([0], device=device), start[row:row+1], route[row:row+1],
                       .02, body_anchor_xy=anchor[row:row+1])
        if device == "cuda":
            assert torch.equal(bank.poses[row], single.poses[0])
        else:
            torch.testing.assert_close(bank.poses[row], single.poses[0], atol=1e-6, rtol=0)


def test_through_shoulder_anchor_handles_yaw_wrap_and_zero_alignment():
    start = torch.tensor([[.5, .4, -math.pi+.02], [.5, 0., math.pi]])
    frame = torch.zeros(2, 2)
    forward = torch.tensor([[-1., 0.], [-1., 0.]])
    finish = torch.tensor([[-1.4, 0., math.pi], [-1.4, 0., math.pi]])
    anchor = torch.tensor([[.28, -.17], [.28, .17]])
    route = frame_traversal_waypoints(start, frame, forward, finish, body_anchor_xy=anchor)
    bank = BasePoseTrajectory(2, "cpu")
    bank.install(torch.arange(2), start, route, .02, body_anchor_xy=anchor)
    torch.testing.assert_close(bank.poses[:, 0, :2], start[:, :2], atol=1e-6, rtol=0)
    assert wrapped_angle(bank.poses[:, 0, 2]-start[:, 2]).abs().max() < 1e-6
    assert wrapped_angle(bank.poses[0, 1:, 2]-bank.poses[0, :-1, 2]).abs().max() <= .008001


@pytest.mark.parametrize("device", DEVICES)
def test_pull_through_turns_only_inside_frame_opening(device):
    start = torch.tensor([[-.6, 1., -.6], [-.6, -1., .6], [-.6, 0., -.3]], device=device)
    anchor = torch.tensor([[.3285, -.072], [.3285, .072], [.3285, -.072]], device=device)
    frame = torch.zeros(3, 2, device=device)
    forward = torch.tensor([[1., 0.]], device=device).expand(3, -1)
    finish = torch.tensor([[1.4, 0., 0.]], device=device).expand(3, -1)
    half_width = torch.full((3,), .45, device=device)
    route = frame_traversal_waypoints(
        start, frame, forward, finish, body_anchor_xy=anchor, frame_half_width=half_width,
    )
    bank = BasePoseTrajectory(3, device)
    bank.install(torch.arange(3, device=device), start, route, .02,
                 body_anchor_xy=anchor, prefix_segments=2)
    pose = bank.poses
    shoulder = pose[..., :2] + torch.stack((
        pose[..., 2].cos()*anchor[:, None, 0] - pose[..., 2].sin()*anchor[:, None, 1],
        pose[..., 2].sin()*anchor[:, None, 0] + pose[..., 2].cos()*anchor[:, None, 1],
    ), -1)
    changed_yaw = wrapped_angle(pose[..., 2] - start[:, None, 2]).abs() > 1e-6
    assert torch.all(shoulder[..., 1].abs()[changed_yaw] <= .450002)
    prefix = torch.arange(bank.capacity, device=device)[None] <= bank.first_segment_end[:, None]
    torch.testing.assert_close(
        shoulder[..., 0][prefix], shoulder[:, :1, 0].expand_as(prefix)[prefix], atol=2e-6, rtol=0,
    )
    torch.testing.assert_close(route[:2, 0, 2], planning_tensor(start[:2, 2]))
    torch.testing.assert_close(route[2, 0], planning_tensor(start[2]), atol=1e-6, rtol=0)
    delta = pose[:, 1:] - pose[:, :-1]
    assert torch.linalg.vector_norm(delta[..., :2], dim=-1).max() <= .005002
    assert wrapped_angle(delta[..., 2]).abs().max() <= .008002
