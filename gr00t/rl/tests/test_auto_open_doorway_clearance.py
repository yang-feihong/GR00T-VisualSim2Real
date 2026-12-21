import math

import pytest
import torch

from gr00t.rl.auto_open.doorway_clearance import (
    DoorwayProjection, THROUGH_PROJECTION_CLEARANCE_M, DOOR_OPEN_ANGLE_RAD, door_open,
)
from gr00t.rl.auto_open.doorway_clearance import constrain_traversal_line
from gr00t.rl.auto_open.doorway_clearance import shared_passage_targets


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_push_station_and_traversal_share_frame_limited_line(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    frame = torch.tensor([[2., 3.], [-4., 5.], [1., -2.]], device=device)
    forward = torch.tensor([[1., 0.], [-1., 0.], [0., 1.]], device=device)
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    panel = frame - .7 * forward
    through = frame + 1.4 * forward
    requested = torch.tensor([.1, -.4, 0.], device=device)
    shifted_panel, shifted_through, effective = shared_passage_targets(
        panel, through, frame, forward, torch.full((3,), .5, device=device),
        torch.tensor([[-.2, .25]], device=device).expand(3, -1), requested,
    )
    expected = torch.tensor([.1, -.25, 0.], device=device)
    torch.testing.assert_close(effective, expected)
    for target in (shifted_panel, shifted_through):
        torch.testing.assert_close(((target - frame) * lateral).sum(-1), expected)
    torch.testing.assert_close(((shifted_panel - panel) * forward).sum(-1), torch.zeros(3, device=device))
    torch.testing.assert_close(((shifted_through - through) * forward).sum(-1), torch.zeros(3, device=device))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_traversal_line_offset_is_limited_by_frame_space_on_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    frame = torch.tensor([[2., 3.], [-4., 5.], [1., -2.]], device=device)
    forward = torch.tensor([[1., 0.], [-1., 0.], [0., 1.]], device=device)
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    requested = torch.tensor([.1, -.4, .0], device=device)
    target = frame + 1.4 * forward + requested[:, None] * lateral
    bounds = torch.tensor([[-.2, .25]], device=device).expand(3, -1)
    result, effective = constrain_traversal_line(
        target, frame, forward, torch.full((3,), .5, device=device), bounds,
    )
    torch.testing.assert_close(effective, torch.tensor([.1, -.25, .0], device=device))
    torch.testing.assert_close(((result-frame)*forward).sum(-1), torch.full((3,), 1.4, device=device))
    assert (effective + bounds[:, 0] >= -.5).all()
    assert (effective + bounds[:, 1] <= .5).all()


def test_door_projection_uses_shifted_traversal_line():
    corners = torch.tensor([[[0., 0., 0.], [0., 1., 0.], [.04, 0., 0.], [.04, 1., 0.]]])
    hinge = torch.zeros(1, 3)
    tangent = torch.tensor([[0., 1., 0.]])
    center = torch.tensor([[0., .5, 0.]])
    forward = torch.tensor([[1., 0., 0.]])
    bounds = torch.tensor([[-.2, .2]])
    nominal = DoorwayProjection.from_world(corners, hinge, tangent, torch.ones(1), center, forward, bounds)
    shifted = DoorwayProjection.from_world(corners, hinge, tangent, torch.ones(1), center, forward, bounds,
                                          lateral_offset=torch.tensor([-.1]))
    torch.testing.assert_close(shifted.robot_lower, nominal.robot_lower - .1)
    torch.testing.assert_close(shifted.robot_upper, nominal.robot_upper - .1)
    assert shifted.required_angle().item() > nominal.required_angle().item()


@pytest.mark.parametrize('direction', [-1., 1.])
def test_passage_randomness_shrinks_with_actual_panel_and_frame_clearance(direction):
    # Centered robot interval [.1,.6]; panel projects to x=cos(angle).
    offset = torch.tensor([-.04, .04, -.04, .04])
    shift = direction * offset
    projection = DoorwayProjection(torch.ones(4, 1), torch.zeros(4, 1),
                                  .1 + shift, .6 + shift)
    angle = torch.acos(torch.tensor([-.2, .02, -.2, .05]))
    result = projection.passage_offset(
        angle, torch.arange(4), offset, torch.full((4,), direction),
        torch.tensor([.3, .3, .07, .3]), torch.full((4,), .05))
    # 10+ cm: unchanged; 8 cm door gap: radius 3 cm; 7 cm frame gap:
    # radius 2 cm; 5 cm gap: no random offset.
    torch.testing.assert_close(result, torch.tensor([-.04, .024, -.016, 0.]), atol=1e-7, rtol=1e-5)


def install_doorway(fsm, count, device='cpu'):
    """One-meter opening with a centered 45.4 cm quadruped."""
    fsm.hinge_upper_limit_rad = torch.full((count,), math.pi / 2, device=device)
    if not hasattr(fsm, 'pull_door'):
        fsm.pull_door = True
    fsm.doorway_projection = DoorwayProjection(
        torch.tensor([[0., 0., 1., 1.]], device=device).expand(count, -1),
        torch.tensor([[-.02, .02, -.02, .02]], device=device).expand(count, -1),
        torch.full((count,), .273, device=device), torch.full((count,), .727, device=device),
    )
    fsm.through_goal_hinge = fsm.doorway_projection.required_angle()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_width_dependent_projection_gate_includes_panel_thickness(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    width = torch.tensor([.8, 1.1], device=device, dtype=torch.float64)
    cosine = width[:, None] * torch.tensor([[0., 0., 1., 1.]], device=device)
    sine = torch.tensor([[-.02, .02, -.02, .02]], device=device).expand(2, -1)
    projection = DoorwayProjection(cosine, sine, width/2-.227, width/2+.227)
    rows = torch.arange(2, device=device)
    angle = projection.required_angle()
    assert angle[0] > angle[1]
    assert torch.all(angle <= DOOR_OPEN_ANGLE_RAD)
    assert torch.all(door_open(projection.gap(angle, rows), angle))
    assert not torch.any(door_open(projection.gap(angle-.001, rows), angle-.001))
    # The narrow opening reaches the angular alternative before the 10 cm gap.
    assert projection.gap(angle, rows)[0] < THROUGH_PROJECTION_CLEARANCE_M
    at_ninety = projection.gap(torch.full_like(width, math.pi/2), rows)
    torch.testing.assert_close(at_ninety, width/2-.227-.02)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_projection_is_invariant_to_hinge_side_and_world_offset(sign):
    corners = torch.tensor([[[0., 0., 0.], [0., 1., 0.], [.04, 0., 0.], [.04, 1., 0.]]])
    hinge = torch.tensor([[.02, 0., 0.]])
    tangent = torch.tensor([[0., 1., 0.]])
    center = torch.tensor([[.02, .5, 0.]])
    forward = torch.tensor([[-1., 0., 0.]])
    bounds = torch.tensor([[-.227, .227]])
    original = DoorwayProjection.from_world(corners, hinge, tangent, torch.ones(1), center, forward, bounds)
    offset = torch.tensor([[8., -8., 0.]])
    corners[..., 1] *= sign
    hinge[:, 1] *= sign
    center[:, 1] *= sign
    tangent[:, 1] *= sign
    mirrored = DoorwayProjection.from_world(corners+offset[:, None], hinge+offset, tangent,
                                            torch.full((1,), sign), center+offset, forward, bounds)
    angle = torch.tensor([math.radians(82)])
    torch.testing.assert_close(original.gap(angle, torch.tensor([0])),
                               mirrored.gap(angle, torch.tensor([0])), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('pull_door', [False, True])
def test_angle_handoff_is_shared_even_when_projection_margin_is_below_10cm(pull_door):
    from types import SimpleNamespace
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM

    fsm = SimpleNamespace(hinge_idx=0, pull_door=pull_door)
    install_doorway(fsm, 1)
    fsm.doorway_projection.robot_lower[:] = 0.08
    fsm.doorway_projection.robot_upper[:] = 0.92
    state = {"door_joint_position": torch.tensor([[math.radians(89.0)]])}
    fsm._doorway_gap = lambda state, rows: TensorDoorFSM._doorway_gap(fsm, state, rows)
    assert TensorDoorFSM._doorway_open(fsm, state, torch.tensor([0])).item()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('pull_door', [False, True])
def test_handoff_and_planning_accept_clearance_or_85_degrees(device, pull_door):
    from types import SimpleNamespace
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.auto_open.doorway_clearance import DOOR_OPEN_ANGLE_RAD
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    fsm = SimpleNamespace(hinge_idx=0, pull_door=pull_door)
    fsm._doorway_gap = lambda state, rows: torch.tensor([.02, .02, .10], device=device)[rows]
    state = {'door_joint_position': torch.tensor([[DOOR_OPEN_ANGLE_RAD],
             [math.radians(84.9)], [math.radians(50.)]], device=device)}
    assert TensorDoorFSM._doorway_open(fsm, state, torch.arange(3, device=device)).tolist() == [True, False, True]
    install_doorway(fsm, 1, device)
    fsm.doorway_projection.robot_lower[:] = .08
    fsm.doorway_projection.robot_upper[:] = .92
    torch.testing.assert_close(fsm.doorway_projection.required_angle(),
                               torch.tensor([DOOR_OPEN_ANGLE_RAD], device=device))


@pytest.mark.parametrize('pull_door', [False, True])
def test_open_handoff_wins_over_an_expired_no_progress_counter(pull_door):
    from types import SimpleNamespace
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(PUSH_PANEL_OPEN=1, STOW_ARM_AFTER_PUSH=2, ADVANCE_TO_NEXT_PUSH_STATION=3)
    fsm.stage = torch.ones(3, dtype=torch.long)
    fsm.mask = lambda stage: fsm.stage == stage
    fsm.pull_door, fsm.hinge_idx = pull_door, 0
    angle = torch.deg2rad(torch.tensor([85., 84.9, 50.]))
    fsm._doorway_gap = lambda state, rows: torch.tensor([.02, .02, .10])[rows]
    fsm.push_max_observed_angular_speed = torch.zeros(3)
    fsm.hinge_upper_limit_rad = torch.full((3,), math.pi / 2)
    fsm.push_max_angular_speed = torch.full((3,), math.radians(30.))
    fsm.push_overspeed_steps = torch.zeros(3, dtype=torch.long)
    fsm.push_last_progress_hinge = angle.clone()
    fsm.push_command_hinge_angle = angle + math.radians(4.)
    fsm.push_no_progress_steps = torch.full((3,), 300, dtype=torch.long)
    failed = []
    fsm.fail = lambda rows, code: failed.extend(rows.tolist())
    acceptance = []
    fsm.record_acceptance = lambda stage, rows, conditions: acceptance.append(conditions)
    through = fsm.advance_push_panel_open(dict(door_joint_position=angle[:, None],
                                             door_joint_velocity=torch.zeros(3, 1)))
    assert through.tolist() == [0, 2]
    assert failed == [1]
    assert list(acceptance[0]) == ['doorway_clearance_or_85deg']
    assert acceptance[0]['doorway_clearance_or_85deg'][0].tolist() == [True, False, True]
