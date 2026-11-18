"""Loss means sustained disappearance of target contact, not relative drift."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.tests.test_pick_tensor_fsm import batch


@pytest.mark.parametrize('stage', [PickStage.LIFT_OBJECT, PickStage.TRANSFER_PRESET,
                                  PickStage.MOVE_TO_PLACE])
def test_drift_and_weak_or_one_sided_contact_do_not_mean_detachment(monkeypatch, stage):
    env, controls, state = batch(monkeypatch, count=3)
    fsm = TensorPickFSM(env, controls)
    fsm.stage.fill_(int(stage))
    fsm.transfer = SimpleNamespace(joint_goal=torch.ones(3, 6))
    # Large relative drift, including contact far below the 1 N grasp threshold.
    fsm.grasp_object_relative.fill_(1.)
    state['object_finger_forces'][:] = 0
    state['object_finger_forces'][0, :, 2] = 2
    state['object_finger_forces'][1, 0, 2] = .01
    state['object_finger_forces'][2, 1, 2] = .01
    for _ in range(20):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(stage)] * 3
    assert fsm.drop_steps.tolist() == [0, 0, 0]
    assert not fsm.workflow_retries.any()


def test_detachment_requires_ten_consecutive_ticks_and_is_independent_per_row(monkeypatch):
    env, controls, state = batch(monkeypatch, count=2)
    fsm = TensorPickFSM(env, controls)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    # No displacement is required when physical target contact is gone.
    fsm.grasp_object_relative[:] = state['object_state'][:, :3] - state['ee_pos']
    state['object_finger_forces'].zero_()
    for _ in range(9):
        fsm.advance(state)
    assert fsm.drop_steps.tolist() == [9, 9]
    assert fsm.stage.eq(int(PickStage.LIFT_OBJECT)).all()
    state['object_finger_forces'][1, 0, 2] = .01
    events = fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT), int(PickStage.LIFT_OBJECT)]
    assert events['recover_dropped_object_plan'].tolist() == [0]
    assert int(fsm.drop_steps[1]) == 0
    assert fsm.workflow_retries.tolist() == [1, 0]
