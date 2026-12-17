"""Blockage measures forward progress, independently of contact and rocking."""
import math

import pytest
import torch

from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback


@pytest.mark.parametrize('dt',[.01,.02,.03])
def test_rocking_creep_and_retreat_do_not_count_as_forward_progress(dt):
    f=CartesianMotionFeedback(7,'cpu');rows=torch.arange(7)
    q=torch.tensor([[1.,0,0,0]]).expand(7,-1)
    actual=torch.zeros(7,3);reference=actual.clone();reference[:,0]=.2
    reference[4,0]=.002  # Within endpoint tolerance; do not diagnose blockage.
    f.begin(rows,actual,q)
    n=math.ceil(1.5/dt)
    for k in range(1,n+1):
        t=k*dt
        actual[1,1]=.01*math.sin(k*.4)  # Sideways rocking.
        actual[2,0]=.001*t             # Slow creep: 1mm/s.
        actual[3,0]=.01*t              # Real forward progress: 10mm/s.
        actual[5,0]=.001*math.sin(k*.4) # Axial rocking, no sustained progress.
        actual[6,0]=-.001*t            # Retreat is not forward progress.
        # Also rotate the wrist continuously on the blocked row.
        measured=q.clone();measured[1,0]=math.cos(t);measured[1,3]=math.sin(t)
        f.command(rows,reference,actual,dt)
        f.observe(rows,actual,reference,dt,measured,q)
    assert f.stalled.tolist()==[True,True,True,False,False,True,True]
    assert f.axial_blocked.tolist()==[True,True,True,False,False,True,True]
    assert f.still_steps[1]<n  # The old 3D gate alone would miss this blockage.


def test_slow_normal_progress_can_continue_until_inside_endpoint_tolerance():
    f=CartesianMotionFeedback(1,'cpu');rows=torch.tensor([0])
    q=torch.tensor([[1.,0,0,0]]);actual=torch.zeros(1,3)
    f.begin(rows,actual,q)
    for k in range(1,151):
        actual[:,0]=k*.0001  # 5mm/s; >3mm in every 1.5s window.
        reference=actual+torch.tensor([[.005,0,0]])
        assert not f.observe(rows,actual,reference,.02,q,q).any()
    # No longer pushing to a meaningfully deeper point.
    reference=actual+torch.tensor([[.002,0,0]])
    for _ in range(100):
        assert not f.observe(rows,actual,reference,.02,q,q).any()


def test_new_attempt_resets_only_its_own_window():
    f=CartesianMotionFeedback(2,'cpu');rows=torch.arange(2)
    q=torch.tensor([[1.,0,0,0]]).expand(2,-1);actual=torch.zeros(2,3)
    reference=actual+torch.tensor([.05,0,0]);f.begin(rows,actual,q)
    for _ in range(75):f.observe(rows,actual,reference,.02,q,q)
    assert f.stalled.all()
    f.begin(rows[:1],actual[:1],q[:1])
    f.observe(rows,actual,reference,.02,q,q)
    assert f.stalled.tolist()==[False,True]
    assert f.progress_steps.tolist()==[1,76]


def test_rolling_window_detects_blockage_after_real_motion_without_extra_full_window():
    f=CartesianMotionFeedback(1,'cpu');rows=torch.tensor([0])
    q=torch.tensor([[1.,0,0,0]]);actual=torch.zeros(1,3);reference=actual+torch.tensor([.2,0,0])
    f.begin(rows,actual,q)
    for k in range(1,101):
        actual[:,0]=k*.0002
        assert not f.observe(rows,actual,reference,.02,q,q).any()
    first=None
    for k in range(1,76):
        actual[:,1]=.005*math.sin(k*.5)
        if f.observe(rows,actual,reference,.02,q,q).all() and first is None:first=k
    assert first is not None and first<=75


def test_fsm_blocked_rocking_insertion_enters_close_at_actual_pose(monkeypatch):
    from gr00t.rl.pick.stages import PickStage
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s=batch(monkeypatch,count=2)
    fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.axial_phase.fill_(2)
    q=torch.tensor([[2**-.5,0,2**-.5,0]]).expand(2,-1).clone()
    s['ee_orn']=q.clone();start=s['ee_pos'].clone();goal=start-torch.tensor([0,0,.05])
    fsm.arm_path.install_tensor(fsm.rows,goal[:,None],q[:,None],torch.ones(2,dtype=torch.long))
    fsm.motion_feedback.begin(fsm.rows,start,q)
    for k in range(1,76):
        s['ee_pos']=start.clone()
        s['ee_pos'][0,0]+=.01*math.sin(k*.4)
        s['ee_pos'][1,2]-=k*.0002
        events=fsm.advance(s)
    assert fsm.stage.tolist()==[int(PickStage.GRASP_OBJECT),int(PickStage.AXIAL_INSERT)]
    assert events['grasp_object_plan'].tolist()==[0]
    assert fsm.failure_code.tolist()==[0,0]
    p,_=fsm.arm_path.current(fsm.rows[:1],advance=False)
    torch.testing.assert_close(p,s['ee_pos'][:1])


def test_planned_axis_defines_progress_even_when_measured_wrist_is_tilted():
    f=CartesianMotionFeedback(2,'cpu');rows=torch.arange(2)
    actual=torch.zeros(2,3);q=torch.tensor([[1.,0,0,0]]).expand(2,-1)
    axis=torch.tensor([[0.,1,0],[0,0,-1.]])
    f.begin(rows,actual,q,axis=axis)
    reference=axis*.05
    for k in range(1,76):
        actual[:,0]=k*.001  # Motion along measured wrist X is only lateral here.
        f.observe(rows,actual,reference,.02,q,q)
    assert f.axial_blocked.all()
    torch.testing.assert_close(f.axis,axis)


def test_axial_height_within_tolerance_does_not_hide_blocked_lateral_error():
    f=CartesianMotionFeedback(2,'cpu');rows=torch.arange(2)
    q=torch.tensor([[2**-.5,0,2**-.5,0]]).expand(2,-1)
    actual=torch.tensor([[.012,0,.001],[.001,0,.001]])
    reference=torch.zeros_like(actual)
    f.begin(rows,actual,q,axis=torch.tensor([[0.,0,-1.]]).expand(2,-1))
    # An integral accumulated earlier in the descent still pushes down, even
    # though nominal height error has fallen to 1mm (recorded basket seed55).
    f.offset[:,2]=-.02
    for k in range(1,76):
        actual[:,1]=.001*math.sin(k*.5)
        f.observe(rows,actual,reference,.02,q,q)
    assert f.axial_blocked.tolist()==[True,False]
    assert f.stalled.tolist()==[True,False]
    assert (reference[0,2]-actual[0,2]).abs()<.004
    assert (reference[0]-actual[0]).norm()>.004


@pytest.mark.parametrize('basket',[False,True])
@pytest.mark.parametrize('axis',[[0.,0.,-1.],[1.,0.,0.],[.6,.8,0.]])
def test_axial_arrival_closes_despite_lateral_error_and_unfinished_reference(monkeypatch,basket,axis):
    from gr00t.rl.pick.stages import PickStage
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s=batch(monkeypatch,count=5)
    fsm=TensorPickFSM(env,controllers)
    if basket:
        # Exercise the same arrival gate in a translated, yawed native frame.
        fsm.height_invariant_rows=lambda rows:torch.ones_like(rows,dtype=torch.bool)
        fsm.motion_frame.following=fsm.height_invariant_rows
        env.get_goal_reference_origin=lambda:torch.tensor([[1.,2.,0.]]).expand(5,-1)
        yaw=.7
        env.get_goal_reference_quat=lambda:torch.tensor([[math.cos(yaw/2),0,0,math.sin(yaw/2)]]).expand(5,-1)
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT));fsm.axial_phase.fill_(2)
    direction=torch.tensor(axis).expand(5,-1)
    lateral=torch.cross(direction,torch.tensor([[0.,1.,1.]]).expand(5,-1),dim=-1)
    lateral=lateral/lateral.norm(dim=-1,keepdim=True)
    goal=torch.tensor([[.4,0,.7]]).expand(5,-1).clone()
    # At endpoint, overshot (seed75), just inside tolerance, still short, opening.
    remaining=torch.tensor([0.,-.006,.003,.006,-.006])
    actual=goal-direction*remaining[:,None]+lateral*.009
    s['ee_pos']=fsm.motion_frame.point(fsm.rows,actual,to_world=True)
    fsm.arm_path.install_tensor(
        fsm.rows,fsm.motion_frame.point(fsm.rows,goal,to_world=True)[:,None].expand(-1,1000,-1),
        s['ee_orn'][:,None].expand(-1,1000,-1),
        torch.full((5,),1000,dtype=torch.long))
    fsm.axial_translation_axis[:]=direction
    fsm.axial_phase[4]=1
    fsm.remember_world_command(fsm.rows, s['ee_pos'], s['ee_orn'])
    events=fsm.advance(s)
    assert fsm.stage.tolist()==[int(PickStage.GRASP_OBJECT)]*3+[int(PickStage.AXIAL_INSERT)]*2
    assert events['grasp_object_plan'].tolist()==[0,1,2]
    assert not fsm.failure_code.any()
    # Closing holds the measured pose; it must not chase the lateral target.
    p,_=fsm.arm_path.current(fsm.rows[:3],advance=False)
    torch.testing.assert_close(p,s['ee_pos'][:3])
