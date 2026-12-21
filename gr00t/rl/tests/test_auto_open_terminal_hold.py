"""Runtime must not consume the recorder's reset confirmation as terminal hold."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector


def _runtime(count=1):
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.Stage = SimpleNamespace(PASS_THROUGH_DOORWAY=1, SUCCESS=2)
    fsm.stage = torch.ones(count, dtype=torch.int64)
    fsm.stage_steps = torch.zeros(count, dtype=torch.int32)
    fsm.mask = lambda stage: fsm.stage == stage
    fsm.hinge_idx = 0
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6), gripper_joint_ids=torch.tensor([6]))
    for name in (
        "through_entry_stable_steps", "through_settle_steps", "through_middle_ready_steps",
        "through_no_progress_steps", "through_path_previous_index",
    ):
        setattr(fsm, name, torch.zeros(count, dtype=torch.int32))
    fsm.through_trajectory = SimpleNamespace(index=torch.zeros(count, dtype=torch.int32),
                                           length=torch.ones(count,dtype=torch.int32))
    fsm.through_arm_only = torch.zeros(count,dtype=torch.bool)
    fsm.through_motion_ready = torch.ones(count, dtype=torch.bool)
    fsm.base_arrival_confirmed = torch.ones(count, dtype=torch.bool)
    fsm.through_min_base_height = torch.full((count,), 0.3)
    fsm.pending_station_distance = torch.zeros(count)
    fsm.through_best_station_error = torch.ones(count)
    fsm.middle_arm_joint_target = torch.zeros((count, 6))
    fsm.control_joint_velocity = torch.zeros((count, 7))
    fsm.record_acceptance = lambda *args, **kwargs: None
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), 1.1)
    fsm.fail = lambda rows, code: None
    root = torch.zeros((count, 13))
    root[:, 2:4] = torch.tensor([0.5, 1.0])
    state = {
        "root_states": root,
        "door_joint_position": torch.full((count, 3), 1.6),
        "door_joint_velocity": torch.zeros((count, 3)),
        "dof_pos": torch.zeros((count, 7)),
    }
    return fsm, state


@pytest.mark.parametrize("stable_frames_before_stop", [0, 5, 6, 9, 10])
def test_runtime_waits_for_fifty_recorded_inactive_frames(stable_frames_before_stop):
    fsm, state = _runtime()
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.controller = SimpleNamespace(middle_arm_joint_target=np.zeros(6))
    collector.arm_indices = np.arange(6)
    collector._clear_middle_preset_mode()
    snapshot = {"dof_pos": np.full(6, 0.1), "arm_velocity": np.zeros(6)}
    assert collector._mode_flags(snapshot, np.zeros(6), joint_mode=True) == (False, True)
    fsm.base_arrival_confirmed[:] = False
    state["dof_pos"][:, :6] = 0.1
    fsm.advance_pass_through_doorway(state)
    state["dof_pos"][:] = 0.0
    snapshot["dof_pos"][:] = 0.0
    recorded_hold = 0
    for frame in range(100):
        # Collection labels the pre-step snapshot, runtime observes the post-step state.
        inactive, reset = collector._mode_flags(snapshot, np.zeros(6), joint_mode=True)
        stopped = frame >= stable_frames_before_stop
        recorded_hold = recorded_hold + 1 if stopped and inactive and not reset else 0
        fsm.base_arrival_confirmed[:] = stopped
        completed = fsm.advance_pass_through_doorway(state)
        if len(completed):
            assert recorded_hold >= 50
            break
    else:
        pytest.fail("runtime never completed despite a valid terminal hold")


def test_terminal_hold_resets_on_motion_without_restarting_confirmed_arm_mode():
    fsm, state = _runtime(2)
    for _ in range(30):
        fsm.advance_pass_through_doorway(state)
    assert fsm.through_middle_ready_steps.tolist() == [10, 10]
    state["root_states"][0, 7] = 0.1
    fsm.advance_pass_through_doorway(state)
    assert fsm.through_settle_steps[0] == 0
    assert fsm.through_settle_steps[1] > 0
    assert fsm.through_middle_ready_steps.tolist() == [10, 10]
    state["root_states"][0, 7] = 0.0
    for _ in range(50):
        fsm.advance_pass_through_doorway(state)
    assert fsm.stage[0] == fsm.Stage.PASS_THROUGH_DOORWAY
    fsm.advance_pass_through_doorway(state)
    assert fsm.stage[0] == fsm.Stage.SUCCESS


def test_endpoint_arrival_waiting_for_door_is_not_navigation_stall():
    fsm, state = _runtime()
    failures = []
    fsm.fail = lambda rows, code: failures.extend((int(row), code) for row in rows)
    # The base has arrived at the planned endpoint and waits for door stability.
    fsm.pending_station_distance[:] = .02
    fsm.through_best_station_error[:] = .02
    state['door_joint_velocity'][:] = .5
    for _ in range(200):
        assert not len(fsm.advance_pass_through_doorway(state))
    assert not failures
    assert not fsm.through_no_progress_steps.any()
    assert not fsm.through_settle_steps.any()
    state['door_joint_velocity'][:] = 0
    for _ in range(51):
        fsm.advance_pass_through_doorway(state)
    assert fsm.stage.item() == fsm.Stage.SUCCESS


def test_unarrived_navigation_still_fails_after_150_frames_without_progress():
    fsm, state = _runtime()
    fsm.base_arrival_confirmed[:] = False
    fsm.pending_station_distance[:] = .2
    fsm.through_best_station_error[:] = .2
    failures = []
    fsm.fail = lambda rows, code: failures.extend((int(row), code) for row in rows)
    for _ in range(150):
        fsm.advance_pass_through_doorway(state)
    assert not failures
    fsm.advance_pass_through_doorway(state)
    assert failures == [(0, 32)]


def test_through_entry_does_not_wait_for_door_but_terminal_hold_still_does():
    fsm, state = _runtime()
    fsm.through_motion_ready[:] = False
    state["door_joint_velocity"][:] = 0.5
    for _ in range(9):
        fsm.advance_pass_through_doorway(state)
    assert not fsm.through_motion_ready.any()
    fsm.advance_pass_through_doorway(state)
    assert fsm.through_motion_ready.all()
    assert fsm.through_settle_steps.item() == 0


def test_final_acceptance_requires_each_arm_joint_within_middle_tolerance():
    fsm,state=_runtime(3)
    # No extra coupled route is required, but a command is not proof of arrival.
    # Small tracking error is allowed; either sign of large error is rejected.
    state['dof_pos'][0,0]=.049
    state['dof_pos'][1,4]=.051
    state['dof_pos'][2,5]=-.3
    for _ in range(100):
        fsm.advance_pass_through_doorway(state)
    assert fsm.stage.tolist()==[fsm.Stage.SUCCESS,fsm.Stage.PASS_THROUGH_DOORWAY,
                                fsm.Stage.PASS_THROUGH_DOORWAY]
    state['dof_pos'][1:,:6]=.01
    for _ in range(60):
        fsm.advance_pass_through_doorway(state)
    assert (fsm.stage==fsm.Stage.SUCCESS).all()


def test_final_acceptance_rechecks_clearance_after_the_control_step():
    fsm,state=_runtime()
    for _ in range(59):
        fsm.advance_pass_through_doorway(state)
    # Endpoint arrival cannot hide a post-step crossing-clearance loss.
    fsm._tail_clearance=lambda s,r:torch.full((len(r),),-.01)
    diagnostics={}
    fsm.record_acceptance=lambda stage,rows,criteria,**kw:diagnostics.update(criteria)
    assert not len(fsm.advance_pass_through_doorway(state))
    assert not diagnostics['tail_clearance_reached'][0].any()
    assert fsm.stage.item()==fsm.Stage.PASS_THROUGH_DOORWAY
    assert not fsm.through_settle_steps.any()


def test_takeover_crossing_uses_dog_geometry_even_when_arm_remains_behind():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.through_collision_body_indices=torch.tensor([0,1])
    fsm.through_collision_points=torch.zeros(2,8,3)
    fsm.through_dog_collider_mask=torch.tensor([True,False])
    fsm.through_plane_origin=torch.zeros(2,3)
    fsm.door_forward=torch.tensor([[1.,0.,0.]]).repeat(2,1)
    body=torch.zeros(2,2,13);body[:,:,3]=1.
    body[:,:,0]=torch.tensor([[.2,-.3],[-.1,.4]])
    state={'robot_body_state_w':body}
    rows=torch.tensor([0,1])
    torch.testing.assert_close(fsm._dog_tail_clearance(state,rows),torch.tensor([.2,-.1]))
    torch.testing.assert_close(fsm._tail_clearance(state,rows),torch.tensor([-.3,-.1]))


def test_terminal_acceptance_waits_for_entire_route_and_measured_endpoint_arrival():
    fsm,state = _runtime(3)
    # Whole-robot crossing and a stable middle never substitute for route completion.
    fsm.through_trajectory.length[:] = 10
    fsm.through_trajectory.index[:] = torch.tensor([8,9,9])
    fsm.base_arrival_confirmed[:] = torch.tensor([True,False,True])
    for _ in range(60):
        fsm.advance_pass_through_doorway(state)
    assert fsm.stage.tolist() == [fsm.Stage.PASS_THROUGH_DOORWAY,
                                  fsm.Stage.PASS_THROUGH_DOORWAY,fsm.Stage.SUCCESS]


def test_already_crossed_takeover_needs_no_base_route_or_station_arrival():
    fsm,state = _runtime()
    fsm.through_arm_only[:] = True
    fsm.through_trajectory.length.zero_()
    fsm.base_arrival_confirmed[:] = False
    fsm.pending_station_distance[:] = .5
    fsm.through_best_station_error[:] = .5
    state['door_joint_velocity'][:] = .5
    for _ in range(200):
        fsm.advance_pass_through_doorway(state)
    assert not fsm.through_no_progress_steps.any()
    state['door_joint_velocity'][:] = 0.
    for _ in range(51):
        fsm.advance_pass_through_doorway(state)
    assert fsm.stage.item() == fsm.Stage.SUCCESS
