"""The source frame stays intact while handle position controls latch release."""
import math
import torch

from gr00t.rl.scene.door_physics import NativeLatch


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


def test_locked_bolt_has_no_retired_spring_torque():
    latch=NativeLatch()
    state=latch.step(torch.tensor([.001]),torch.tensor([0.]),torch.tensor([0.]))
    assert state['locked'].item()
    torch.testing.assert_close(state['hinge_effort_nm'],torch.tensor([0.]))


def test_applied_lock_snapshot_preserves_group_order_and_does_not_advance_physics():
    from gr00t.rl.scene.door_physics import DoorPhysics
    from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly
    physics = DoorPhysics([])
    assert physics.locked_state([], 3) is None
    a, b = NativeLatch(), NativeLatch()
    a.locked = torch.tensor([False, True])
    b.locked = torch.tensor([False])
    physics.groups = [(None, a, 0, 1, None), (None, b, 0, 1, None)]
    assembly = SceneAssembly.__new__(SceneAssembly)
    assembly._door_physics = physics
    rows = [torch.tensor([2, 0]), torch.tensor([1])]
    snapshot = assembly.door_latch_locked(rows, 3)
    assert snapshot.tolist() == [True, False, False]
    snapshot[:] = True
    assert a.locked.tolist() == [False, True]
    assert assembly.door_latch_locked(rows, 3).tolist() == [True, False, False]


def test_collector_records_applied_lock_even_after_handle_returns_and_gap_reads_zero():
    from types import SimpleNamespace
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.controller = SimpleNamespace(latch_joint_idx=0)
    latch = NativeLatch()
    zero = torch.zeros(1)
    latch.step(zero, zero, zero)
    latch.step(zero, zero, torch.tensor([math.radians(35.)]))
    state = latch.step(torch.tensor([math.radians(.7016816)]), zero, zero)
    sample = {'door_joint_position': torch.zeros(1, 1),
              'door_latch_locked': state['locked']}
    assert collector._door_latch_label(sample) == 'unlocked'
    assert collector._latch_state_source == 'native_physics_locked_state'
    collector.events = {}
    collector.actions = [None]
    collector.audit = {'door_edge_gap_m': [0.], 'robot_clear_of_door': [False]}
    collector._record_events(sample)
    assert collector.events == {'handle_unlocked': 0}
    state = latch.step(zero, zero, zero)
    sample['door_latch_locked'] = state['locked']
    assert collector._door_latch_label(sample) == 'locked'


def test_native_lock_not_initialized_never_falls_back_to_position_label():
    import pytest
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    with pytest.raises(RuntimeError, match='physics initialization'):
        collector._door_latch_label({'door_latch_locked': None})
