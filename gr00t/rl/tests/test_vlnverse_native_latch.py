"""The source frame stays intact while handle position controls latch release."""
import math
import torch

from gr00t.rl.vlnverse_doors.native_latch import NativeLatch


def test_handle_release_does_not_relock_an_already_open_door():
    latch=NativeLatch()
    zero=torch.zeros(1)
    state=latch.step(zero,zero,zero)
    assert state['locked'].item()
    state=latch.step(zero,zero,torch.tensor([math.radians(35.)]))
    assert not state['locked'].item()
    assert state['bolt_retraction_m'].item()>.02
    state=latch.step(torch.tensor([math.radians(10.)]),zero,zero)
    assert not state['locked'].item()
    state=latch.step(zero,zero,zero)
    assert state['locked'].item()


def test_opening_and_closing_velocity_both_receive_opposing_damping():
    latch=NativeLatch()
    opened=torch.tensor([.1,.1])
    velocity=torch.tensor([.2,-.2])
    state=latch.step(opened,velocity,torch.tensor([math.radians(35.)]*2))
    torch.testing.assert_close(state['hinge_effort_nm'],torch.tensor([-.1,.1]))
    assert not state['locked'].any()


def test_locked_bolt_produces_restoring_torque_without_pose_teleport():
    latch=NativeLatch()
    state=latch.step(torch.tensor([.01]),torch.tensor([0.]),torch.tensor([0.]))
    assert state['locked'].item()
    torch.testing.assert_close(state['hinge_effort_nm'],torch.tensor([-50.]))
