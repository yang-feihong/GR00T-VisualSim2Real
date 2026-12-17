"""Shared feedback keeps axial alignment references caller-owned."""
import torch


def test_axial_alignment_preserves_reference_without_legacy_feedback(monkeypatch):
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.pick.stages import PickStage
    from gr00t.rl.tests.test_pick_lift_retry import setup_lift

    env, _, state, fsm, _ = setup_lift(monkeypatch)
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.axial_phase.fill_(1)
    fsm.axial_motion_started.fill_(False)
    goal = state["ee_pos"].clone()
    goal[:, 2] = 0.20
    state["ee_pos"][:] = goal + goal.new_tensor([0.006, 0.0, 0.008])
    fsm.arm_path.install_tensor(
        fsm.rows, goal[:, None], state["ee_orn"][:, None], torch.ones(1, dtype=torch.long)
    )
    original = goal.clone()
    fsm.command(state, TensorCommandBuffers.from_env(env))
    assert fsm.motion_feedback.offset.norm() > 0
    torch.testing.assert_close(fsm.last_ee_command_world, original + fsm.motion_feedback.offset)
    torch.testing.assert_close(fsm.cartesian_execution.origin + fsm.cartesian_execution.reference,
                               original.double(), atol=1e-8, rtol=0)
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], original)
    assert not fsm.axial_motion_started.any()
