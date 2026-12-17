"""Contact closure keeps the timed reference separate from measured jaw travel."""

import pytest
import torch

from gr00t.rl.pick.closing import BilateralClosingFeedback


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
    assert not offset.any()  # A stationary jaw must not translate the wrist.
    offset, command = f.update(
        rows, s, None, None, torch.tensor([0.49, 0.49]), 0.02
    )
    assert offset[0].norm() < 1e-7 and offset[1].norm() > 0
    assert (command > -.5).all()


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
    for tick in range(100):
        offset, command = feedback.update(
            rows,
            state,
            None,
            None,
            torch.tensor([0.5 - .0036 * tick]),
            0.02,
            reference_position=state["ee_pos"],
        )
    assert 0 < offset[0].norm() <= 0.012001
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
    torch.testing.assert_close(first, torch.tensor([-.5 + .18 * .02]))
    state["object_finger_forces"][..., 2] = 7.5
    _, second = feedback.update(
        rows, state, None, None, torch.tensor([0.5]), 0.02
    )
    torch.testing.assert_close(second, first + .18 * .02)
