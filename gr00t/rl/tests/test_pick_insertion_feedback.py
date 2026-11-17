"""Static depth support, lateral relief and physical-height feedback contracts."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick import insertion
from gr00t.rl.pick.closing import BilateralClosingFeedback
from gr00t.rl.pick.command_compensation import LowTargetCommandCompensation
from gr00t.rl.pick.pocket import ContactProfiles
from gr00t.rl.tests.test_pick_grasp_rules import boxes


def planar_profiles(monkeypatch, device="cpu"):
    profiles = ContactProfiles.__new__(ContactProfiles)
    profiles.maps = {}
    x = torch.linspace(-0.1, 0.12, 441, device=device)
    y = torch.linspace(-0.05, 0.05, 201, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    for name, z in [("fixed", -0.01), ("moving", 0.01)]:
        field = torch.zeros(1, 5, 201, 441, device=device)
        field[:, 0] = z
        field[:, 3] = 1 if name == "fixed" else -1
        field[:, 4] = ((xx >= 0.045) & (xx <= 0.10) & (yy.abs() <= 0.04)).float()
        profiles.maps[name] = field
    monkeypatch.setattr(insertion, "gripper_contact_profiles", lambda *a: profiles)
    return profiles








def test_first_contact_relief_keeps_far_finger_closing(monkeypatch):
    from gr00t.rl.pick import closing
    monkeypatch.setattr(closing,"moving_gap_rates",lambda s,p,m,a:(torch.full_like(a,.04),torch.ones_like(a)))

    monkeypatch.setattr(closing, "jaw_gaps", lambda *a: torch.tensor([[0.0, 0.015], [0.015, 0.0]]))
    f = BilateralClosingFeedback(2, "cpu")
    rows = torch.arange(2)
    f.begin(rows, torch.tensor([0.5, 0.5]))
    s = {
        "ee_pos": torch.zeros(2, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1),
        "object_state": torch.zeros(2, 13),
        "object_finger_forces": torch.zeros(2, 2, 3),
    }
    s["object_finger_forces"][0, 0, 2] = 1
    s["object_finger_forces"][1, 1, 2] = 1
    offset, command = f.update(
        rows, s, None, None, torch.tensor([0.5, 0.5]), 0.02
    )
    assert offset[0, 2].abs() < 1e-7 and offset[1, 2] > 0
    assert (command > -.5).all()


def test_below_30cm_feedback_accepts_persistent_height_error_and_translated_ground():
    f = LowTargetCommandCompensation(3, "cpu")
    f.ground_z[:] = torch.tensor([0, 3, 0.0])
    ref = torch.tensor([[0, 0, 0.25], [0, 0, 3.25], [0, 0, 0.31]])
    actual = ref + torch.tensor([0, 0, 0.065])
    rows = torch.arange(3)
    yes = torch.ones(3, dtype=torch.bool)
    for _ in range(350):
        command = f.apply(rows, ref, actual, adapt=yes, retain=yes, reset=~yes, dt=0.02)
        actual = command + torch.tensor([0, 0, 0.065])
    assert (actual[:2, 2] - ref[:2, 2]).abs().max() < 0.003
    assert f.bias[2] == 0
    torch.testing.assert_close(ref, torch.tensor([[0, 0, 0.25], [0, 0, 3.25], [0, 0, 0.31]]))


def test_debug_grasp_terminal_keeps_normal_lift_graph_outside_debug(monkeypatch):
    from gr00t.rl.pick.stages import configure_debug_terminal
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, _ = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    with pytest.raises(ValueError):
        configure_debug_terminal(fsm, "GRASP_OBJECT", debug=False)
    assert configure_debug_terminal(fsm, "GRASP_OBJECT", debug=True) == "GRASP_OBJECT"
    assert fsm.stage_specs[fsm.Stage.GRASP_OBJECT].successors[0] == fsm.Stage.SUCCESS
    assert fsm.stage_specs[fsm.Stage.MOVE_TO_GRASP].successors[0] == fsm.Stage.AXIAL_INSERT


def test_measured_position_limits_lateral_command_lead(monkeypatch):
    from gr00t.rl.pick import closing
    monkeypatch.setattr(closing,"moving_gap_rates",lambda s,p,m,a:(torch.full_like(a,.04),torch.ones_like(a)))

    def gaps(local, points, mask, angle):
        x=local['ee_pos'][:,2]
        return torch.stack((.03-x, .001+.04*(angle-.5)+x),-1)
    monkeypatch.setattr(closing, "jaw_gaps", gaps)
    feedback = BilateralClosingFeedback(1, "cpu")
    rows = torch.tensor([0])
    feedback.begin(rows, torch.tensor([0.5]))
    state = {
        "ee_pos": torch.zeros(1, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]),
        "object_state": torch.zeros(1, 13),
        "object_finger_forces": torch.zeros(1, 2, 3),
    }
    for _ in range(100):
        offset, command = feedback.update(
            rows,
            state,
            None,
            None,
            torch.tensor([0.5]),
            0.02,
            reference_position=state["ee_pos"],
        )
    assert 0 < offset[0, 2] <= 0.012001
    # A delayed arm must not accumulate a large shift or close unbalanced jaws.
    assert command[0] >= -0.512001


def test_bilateral_1N_touch_holds_without_mass_dependent_force_target(monkeypatch):
    from gr00t.rl.pick import closing
    monkeypatch.setattr(closing,"moving_gap_rates",lambda s,p,m,a:(torch.full_like(a,.04),torch.ones_like(a)))

    monkeypatch.setattr(closing, "jaw_gaps", lambda *a: torch.zeros(1, 2))
    feedback = BilateralClosingFeedback(1, "cpu")
    rows = torch.tensor([0])
    feedback.begin(rows, torch.tensor([0.5]))
    state = {
        "ee_pos": torch.zeros(1, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]),
        "object_state": torch.zeros(1, 13),
        "object_finger_forces": torch.zeros(1, 2, 3),
    }
    state["object_finger_forces"][..., 2] = 1.0
    _, first = feedback.update(
        rows, state, None, None, torch.tensor([0.5]), 0.02
    )
    torch.testing.assert_close(first, torch.tensor([-0.5]))
    state["object_finger_forces"][..., 2] = 7.5
    _, second = feedback.update(
        rows, state, None, None, torch.tensor([0.5]), 0.02
    )
    torch.testing.assert_close(second, first)
