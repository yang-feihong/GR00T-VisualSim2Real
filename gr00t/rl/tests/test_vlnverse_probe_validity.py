import math

import pytest
import numpy as np

from gr00t.rl.vlnverse_doors.probe_validity import mechanism_trace_is_numerically_valid
from gr00t.rl.vlnverse_doors.probe_validity import reference_motion_checks
from gr00t.rl.vlnverse_doors.probe_validity import batch_numerical_prefix


def test_shared_scene_explosion_invalidates_only_later_completion_prefixes():
    joints=np.zeros((8,2,2));joints[4,1,1]=20.
    prefix=batch_numerical_prefix(joints,0,1)
    assert prefix.tolist()==[True,True,True,True,False,False,False,False]
    assert prefix[2]  # A door completed before the neighbour diverged.
    assert not prefix[6]  # Its own valid trace cannot excuse an invalid scene.


def test_post_completion_neighbour_is_still_checked_for_other_active_doors():
    joints=np.zeros((8,2,2));joints[5:,0,0]=4.
    prefix=batch_numerical_prefix(joints,0,1)
    assert prefix[3]
    assert not prefix[7]


def test_nonfinite_world_pose_also_invalidates_shared_scene_prefix():
    joints=np.zeros((5,2,2));poses=np.zeros((5,2,14));poses[2,1,7]=np.nan
    assert batch_numerical_prefix(joints,0,1,poses).tolist()==[True,True,False,False,False]


def test_normal_opening_and_small_constraint_noise_are_valid():
    assert mechanism_trace_is_numerically_valid(
        [0.0, -0.0001, math.radians(45), math.radians(90.01)],
        [0.0, 0.0001, math.radians(35), math.radians(35)],
    )


@pytest.mark.parametrize(
    ('hinge', 'handle'),
    [
        ([0.0, 540.3367919921875], [0.0, math.radians(45)]),
        ([0.0, math.radians(90)], [0.0, 1e8]),
        ([0.0, float('nan')], [0.0, 0.5]),
        ([0.0, 1.0], [0.0, float('inf')]),
        ([], []),
        ([0.0, 1.0], [0.0]),
    ],
)
def test_invalid_probe_cannot_be_reused_or_counted_as_opening(hinge, handle):
    assert not mechanism_trace_is_numerically_valid(hinge, handle)


def world_fixture(sign=1):
    hinge=np.r_[np.zeros(200),np.linspace(0,math.pi/2,1400),np.full(1400,math.pi/2)]
    handle=np.r_[np.zeros(200),np.full(2800,math.radians(35))]
    roots=np.zeros((len(hinge),3));rootq=np.tile([1.,0,0,0],(len(hinge),1))
    panelq=np.column_stack((np.cos(hinge/2),np.zeros(len(hinge)),np.zeros(len(hinge)),sign*np.sin(hinge/2)))
    return [hinge,handle,roots,rootq,roots.copy(),panelq,sign,.005]


@pytest.mark.parametrize('sign',[-1,1])
def test_world_gate_accepts_first_crossing_in_both_intrinsic_directions(sign):
    checks,metrics=reference_motion_checks(*world_fixture(sign))
    assert all(checks.values())
    assert 80.<=metrics['world_final_opening_deg']<81.
    assert metrics['first_reference_reach_frame']<2999


def test_joint_ninety_cannot_hide_rotating_anchor_and_wrong_world_angle():
    values=world_fixture();yaw=np.linspace(0,math.radians(30),3000)
    values[3][:,0]=np.cos(yaw/2);values[3][:,3]=np.sin(yaw/2)
    actual=values[0]+yaw;values[5][:,0]=np.cos(actual/2);values[5][:,3]=np.sin(actual/2)
    checks,_=reference_motion_checks(*values)
    assert not checks['fixed_anchor_rotation']
    assert not checks['world_angle_matches_joint']


def test_brief_crossing_followed_by_return_is_success():
    values=world_fixture();values[0][-500:]=math.radians(25)
    values[5][-500:,0]=math.cos(math.radians(25)/2);values[5][-500:,3]=math.sin(math.radians(25)/2)
    checks,_=reference_motion_checks(*values)
    assert all(checks.values())
    assert 'reference_angle_sustained' not in checks
    assert 'reference_final_motion_settled' not in checks


def test_finite_excursion_outside_physical_joint_limits_is_not_accepted():
    values=world_fixture();values[0][10]=math.radians(-5)
    values[1][100]=math.radians(60)
    checks,_=reference_motion_checks(*values)
    assert not checks['hinge_stays_within_limits']
    assert not checks['handle_stays_within_limits']


def test_initialization_transient_cannot_move_the_panel_off_its_hinge():
    values=world_fixture();values[4][20,0]=.02
    checks,_=reference_motion_checks(*values)
    assert not checks['panel_hinge_position']


def test_one_fast_sample_at_threshold_is_enough_without_any_hold():
    values=world_fixture()
    for i in range(6):values[i]=values[i][:202].copy()
    values[0][-1]=math.radians(80.)
    values[5][-1]=[math.cos(math.radians(80)/2),0,0,math.sin(math.radians(80)/2)]
    checks,metrics=reference_motion_checks(*values)
    assert all(checks.values())
    assert metrics['first_reference_reach_frame']==201


def test_motion_or_numeric_error_after_success_cannot_invalidate_completed_door():
    values=world_fixture()
    for i in range(6):values[i][-1]=float('nan')
    checks,metrics=reference_motion_checks(*values)
    assert all(checks.values())
    assert metrics['evaluated_frames']<len(values[0])


def test_stopping_below_eighty_is_not_reference_success():
    values=world_fixture();values[0][:]=math.radians(79.)
    values[5][:]=[math.cos(math.radians(79)/2),0,0,math.sin(math.radians(79)/2)]
    checks,metrics=reference_motion_checks(*values)
    assert not checks['reference_angle_reached']
    assert metrics['first_reference_reach_frame'] is None
