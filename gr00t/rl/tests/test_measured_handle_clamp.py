"""Measured handle bearing must not depend on a nominal jaw contact face."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.grasp_geometry import measured_handle_clamp


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_seed15_clamp_is_recognized_from_handle_normal_forces(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    # Original seed15 post-state 782. Subtract a common origin before casting
    # to float32 so the regression is independent of far-world quantization.
    points = torch.tensor([[[.00634765625, -.0599365234375, 1.01142680645],
                            [.00830078125, -.01141357421875, 1.03244817257]]], device=device)
    forces = torch.tensor([[[-6.7911396, -1.9089673, -13.2863302],
                            [-.25263137, -3.608481, 47.596672]]], device=device)
    held, bilateral, norms = measured_handle_clamp(points, forces)
    assert held.item() and bilateral.item()
    assert (norms >= 1).all()
    # A global translation or a different grasp orientation cannot change
    # whether the same two contacts apply opposed bearing.
    rotation = points.new_tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    assert measured_handle_clamp(points @ rotation + .5, forces @ rotation)[0].item()


def test_clamp_rejects_missing_same_direction_outward_and_invalid_contacts():
    points = torch.tensor([[[0., 0., 0.], [0., 0., .02]]]).repeat(6, 1, 1)
    forces = torch.tensor([[[0., 0., -2.], [0., 0., 2.]]]).repeat(6, 1, 1)
    forces[1, 0] = 0.                 # One finger is not bearing.
    forces[2, 0, 2] = 2.             # Both push in the same direction.
    forces[3] *= -1.                 # Opposed, but away from the pocket.
    points[4, 0] = float('nan')
    forces[5, 1] = float('nan')
    assert measured_handle_clamp(points, forces)[0].tolist() == [True] + [False] * 5


def test_oblique_clamp_does_not_require_parallel_ideal_pad_normals():
    points = torch.tensor([[[0., 0., 0.], [0., 0., .02]]])
    # Opposed bearing on irregular handle surfaces, cosine -0.5. The old
    # ideal-face cosine threshold -0.7 would reject this real clamp.
    forces = torch.tensor([[[1., 0., -1.], [0., 1., 1.]]])
    assert measured_handle_clamp(points, forces)[0].item()


def test_takeover_grasp_detection_never_queries_nearest_mesh_face(monkeypatch):
    monkeypatch.setattr('gr00t.rl.auto_open.handle_constraints.fingertip_axis_coverage',
        lambda f,s,r:(torch.zeros(len(r),dtype=torch.bool),torch.zeros(len(r),2,2)))
    from gr00t.rl.auto_open.joint_grasp_execution import handle_grasp_state
    monkeypatch.setattr('gr00t.rl.auto_open.grasp_capture.closed_handle_capture',
        lambda model, lever, rows, *args: torch.zeros(len(rows), dtype=torch.bool))
    points = torch.tensor([[[0., 0., 0.], [0., 0., .02]]])
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0., 0., 0.]]),
        gripper_position=torch.tensor([[-.285]]),
        handle_finger_contact_forces_w=torch.tensor([[[0., 0., -15.], [0., 0., 48.]]]))
    # No mesh query API at all: physical detection must not need one. Even a
    # contact outside the fitted lever span is valid on the actual handle body.
    fsm = SimpleNamespace(_handle_contacts=lambda *args: (
        torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2), points),
        joint_grasp_model=object(), q_closed=torch.zeros(1),
        joint_grasp_lever=SimpleNamespace(update=lambda state: None))
    held, bilateral, _ = handle_grasp_state(fsm, state, torch.tensor([0]))
    assert held.item() and bilateral.item()
