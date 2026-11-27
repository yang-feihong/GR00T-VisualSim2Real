from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.grasp_feedback import CoupledGraspFeedback
from gr00t.rl.auto_open.joint_grasp import rotate,_quat_conjugate


def fixture():
    d=torch.float64
    fixed=torch.tensor([[[.08,-.02,0.],[.12,-.02,0.],[.10,.02,0.]]],dtype=d)
    def moving(a):
        return torch.stack(((a/2).cos(),a*0,(a/2).sin(),a*0),-1)
    model=SimpleNamespace(fixed_triangles=fixed,moving_triangles=fixed.clone(),
        pivot=torch.tensor([0.,0.,.02],dtype=d),moving_pose=moving)
    state=dict(ee_pos=torch.zeros(1,3,dtype=d),ee_orn=torch.tensor([[1.,0.,0.,0.]],dtype=d),
        gripper_position=torch.tensor([[-.4]],dtype=d),_grasp_route_complete=torch.tensor([False]))
    state['ee_goal_cart_world']=state['ee_pos'].clone()
    state['ee_goal_orn_quat_world']=state['ee_orn'].clone()
    feedback=CoupledGraspFeedback(1,'cpu')
    return feedback,model,state


def proposal(feedback,model,state,present,p=None,q=None,forces=None):
    p=state['ee_pos'].new_tensor([[.002,.001,.003]]) if p is None else p
    q=state['ee_orn'] if q is None else q
    points=state['ee_pos'][:,None].expand(-1,2,-1).clone()
    points[:,1]=state['ee_pos']+rotate(state['ee_orn'],rotate(model.moving_pose(state['gripper_position'][:,0]),p.new_tensor([[.1,0.,0.]]))+model.pivot)
    force=p.new_tensor([[2.,2.]]) if forces is None else forces
    result=feedback.propose(torch.tensor([0]),state,p,q,p.new_tensor([-.396]),torch.tensor([True]),
        p.new_tensor([0.]),p.new_tensor([-1.]),torch.tensor([present]),force,points,model,.02)
    return result,points


def test_fixed_side_freezes_only_closure_axis():
    f,m,s=fixture();(p,q,a,valid),_=proposal(f,m,s,[True,False])
    torch.testing.assert_close(p,s['ee_pos'].new_tensor([[.002,.001,0.]]))
    assert a.item()>-.4 and valid.item()


def test_feedback_entry_keeps_previous_command_despite_tracking_error():
    f,m,s=fixture()
    s['ee_goal_cart_world'][:] = torch.tensor([[.005, -.003, .002]])
    previous = s['ee_goal_cart_world'].clone()
    proposal(f,m,s,[False,False],p=previous)
    torch.testing.assert_close(f.position, previous)
    assert not torch.equal(f.position, s['ee_pos'])


def test_moving_side_couples_closure_and_orientation_without_stopping_insertion():
    f,m,s=fixture();angle=torch.tensor([.02],dtype=torch.float64)
    orientation=m.moving_pose(angle)
    (p,q,a,valid),points=proposal(f,m,s,[False,True],q=orientation)
    actual=s['gripper_position'][:,0]
    local=rotate(_quat_conjugate(m.moving_pose(actual)),points[:,1]-m.pivot)
    future=p+rotate(q,rotate(m.moving_pose(a),local)+m.pivot)
    torch.testing.assert_close(future[:,2],points[:,1,2],atol=1e-10,rtol=0)
    torch.testing.assert_close(p[:,:2],p.new_tensor([[.002,.001]]))
    assert -.4<a.item()<=-.396 and valid.item()


def test_bilateral_holds_aperture_and_closure_coordinate():
    f,m,s=fixture();(p,q,a,valid),_=proposal(f,m,s,[True,True])
    assert a.item()==-.4
    torch.testing.assert_close(p,p.new_tensor([[.002,.001,0.]]))


def test_bilateral_does_not_reanchor_held_command_to_tracking_error():
    f,m,s=fixture()
    f.initialized[:]=True;f.closing[:]=True
    f.position[:]=s['ee_goal_cart_world'];f.orientation[:]=s['ee_goal_orn_quat_world']
    f.angle[:]=s['gripper_position'][:,0]
    previous=f.position.clone()
    s['ee_pos'][:,2]=.0008
    s['_grasp_route_complete'][:]=True
    (p,q,a,valid),_=proposal(f,m,s,[True,True],p=previous)
    # No new pose/aperture motion needs material-point compensation. A
    # physical tracking error must not become a new command or unload a hold.
    torch.testing.assert_close(p,previous,atol=1e-12,rtol=0)
    torch.testing.assert_close(a,f.angle,atol=1e-12,rtol=0)
    assert valid.item()


def test_bilateral_rotation_compensates_from_previous_command():
    f,m,s=fixture();f.initialized[:]=True;f.closing[:]=True
    f.position[:]=s['ee_goal_cart_world'];f.orientation[:]=s['ee_goal_orn_quat_world']
    f.angle[:]=s['gripper_position'][:,0]
    previous=f.position.clone();previous_q=f.orientation.clone()
    s['ee_pos'][:,2]=.0008
    fixed_local=s['ee_pos'].new_tensor([[.1,0.,0.]])
    points=s['ee_pos'][:,None]+s['ee_pos'].new_tensor([[[.1,0.,0.],[.1,0.,.06]]])
    desired_q=m.moving_pose(s['ee_pos'].new_tensor([.02]))
    p,q,a,valid=f.propose(torch.tensor([0]),s,previous,desired_q,f.angle.clone(),
        torch.tensor([True]),torch.tensor([0.]),torch.tensor([-1.]),torch.tensor([[True,True]]),
        torch.tensor([[2.,2.]]),points,m,.02)
    before=previous+rotate(previous_q,fixed_local)
    after=p+rotate(q,fixed_local)
    torch.testing.assert_close(after[:,2],before[:,2],atol=1e-10,rtol=0)
    assert (p-previous).norm().item()<=.012*.02+1e-9
    assert valid.item()


def test_rejected_adjustment_retains_previous_target_without_reopening():
    f,m,s=fixture();rows=torch.tensor([0])
    (p,q,a,_),_=proposal(f,m,s,[False,True])
    f.commit(rows,p,q,a,p,torch.tensor([True]))
    saved=(f.position.clone(),f.angle.clone())
    (p,q,a,_),_=proposal(f,m,s,[True,False])
    f.commit(rows,p,q,a,p,torch.tensor([False]))
    torch.testing.assert_close(f.position,saved[0]);torch.testing.assert_close(f.angle,saved[1])
    # A later nominal aperture behind the accepted feedback cannot reopen it.
    (p,q,a,_),_=proposal(f,m,s,[False,False])
    assert a.item()>=saved[1].item()


def test_excessive_force_rejects_adjustment_instead_of_opening():
    f,m,s=fixture();(_,_,a,valid),_=proposal(f,m,s,[True,False],forces=torch.tensor([[60.,0.]]))
    assert not valid.item() and a.item()>=-.4


def test_fixed_contact_rotation_compensates_only_closure_axis():
    f,m,s=fixture()
    # A fixed material point with an axial lever arm: pitch creates a
    # closure-axis displacement even though the fixed finger has no joint.
    points=torch.tensor([[[.1,0.,0.],[.1,0.,.06]]],dtype=torch.float64)
    q=m.moving_pose(torch.tensor([.02],dtype=torch.float64))
    p=s['ee_pos'].new_tensor([[.002,.001,.003]])
    result=f.propose(torch.tensor([0]),s,p,q,p.new_tensor([-.396]),torch.tensor([True]),
        p.new_tensor([0.]),p.new_tensor([-1.]),torch.tensor([[True,False]]),
        p.new_tensor([[2.,0.]]),points,m,.02)
    target,q,a,valid=result
    future=target+rotate(q,points[:,0])
    torch.testing.assert_close(future[:,2],points[:,0,2],atol=1e-10,rtol=0)
    torch.testing.assert_close(target[:,:2],p[:,:2])
    assert target[:,2].abs().item()<=.012*.02+1e-9
    assert valid.item()


def test_low_level_targets_cannot_reopen_under_monotone_closure_feedback():
    from legged_gym.envs.manip_loco.gripper_control import advance_gripper_actuator_targets
    actuator=torch.tensor([[-.4]])
    previous=actuator.clone();hold=torch.tensor([False])
    forces=[torch.tensor([[20.,0.]]),torch.tensor([[0.,20.]]),torch.tensor([[20.,20.]])]
    for i in range(60):
        semantic=torch.tensor([[min(0.,-.4+i*.01)]])
        actuator,hold=advance_gripper_actuator_targets(semantic,previous,actuator,hold,forces[i%3])
        assert (actuator>=previous).all()
        previous=actuator.clone()


def test_closing_lead_is_bounded_when_measured_jaw_cannot_follow():
    f,m,s=fixture();rows=torch.tensor([0])
    for _ in range(20):
        (p,q,a,valid),_=proposal(f,m,s,[True,False])
        assert valid.item()
        f.commit(rows,p,q,a,p.new_tensor([[.002,.001,.003]]),torch.tensor([True]))
    assert -.4<=f.angle.item()<=-.4+.012+1e-12


def test_moving_contact_catches_up_actuator_lag_without_reopening_or_new_closure():
    f,m,s=fixture();rows=torch.tensor([0])
    f.initialized[rows]=True
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn']
    f.angle[rows]=-.394  # Already issued; actual is still -.4.
    (p,q,a,valid),points=proposal(f,m,s,[False,True])
    assert valid.item()
    assert a.item()==f.angle.item()  # No new closure until compensation catches up.
    assert f.pause_route.item()
    assert 0.<p[0,2].item()<=.012*.02+1e-12
    torch.testing.assert_close(p[:,:2],p.new_tensor([[.002,.001]]))
    # Let the wrist follow while the aperture remains temporarily behind.
    s['ee_pos']=p.clone()
    f.commit(rows,p,q,a,p.new_tensor([[.002,.001,.003]]),valid)
    (p2,q2,a2,valid2),_=proposal(f,m,s,[False,True])
    assert valid2.item() and a2.item()>=a.item()
    assert abs((p2-p)[0,2].item())<=.012*.02+1e-12


def test_safe_full_coupled_step_is_not_overridden_when_actual_jaw_is_ahead():
    f,m,s=fixture();rows=torch.tensor([0])
    f.initialized[rows]=True
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn']
    f.angle[rows]=-.404  # Actual -.4 is slightly ahead of the last command.
    (p,q,a,valid),points=proposal(f,m,s,[False,True])
    assert valid.item() and a.item()>f.angle.item()
    assert abs(p[0,2].item())<=.012*.02+1e-12
    local=rotate(_quat_conjugate(m.moving_pose(s['gripper_position'][:,0])),points[:,1]-m.pivot)
    future=p+rotate(q,rotate(m.moving_pose(a),local)+m.pivot)
    torch.testing.assert_close(future[:,2],points[:,1,2],atol=1e-10,rtol=0)


def test_lost_contact_drains_transient_offset_before_advancing_closure():
    f,m,s=fixture();rows=torch.tensor([0]);nominal=s['ee_pos'].new_tensor([[.002,.001,.003]])
    f.initialized[rows]=True;f.closing[rows]=True;f.angle[rows]=-.4
    f.orientation[rows]=s['ee_orn'];f.position[rows]=nominal+nominal.new_tensor([[0.,0.,.00124]])
    f.offset[rows]=f.position[rows]-nominal
    steps=0
    while f.offset[0,2].abs()>1e-8:
        previous=f.position.clone()
        (p,q,a,valid),_=proposal(f,m,s,[False,False],p=nominal)
        assert valid.item() and a.item()==-.4 and f.pause_route.item()
        assert (p-previous)[0,2].abs()<=.012*.02+1e-12
        assert (p-nominal)[0,2].abs()<f.offset[0,2].abs()
        f.commit(rows,p,q,a,nominal,valid);steps+=1
        assert steps<10
    (_,_,a,valid),_=proposal(f,m,s,[False,False],p=nominal)
    assert valid.item() and a.item()>-.4 and not f.pause_route.item()
