from types import SimpleNamespace
import torch
import pytest
from gr00t.rl.auto_open.grasp_feedback import CoupledGraspFeedback
from gr00t.rl.auto_open.joint_grasp import rotate,_quat_conjugate


@pytest.fixture(autouse=True)
def abstract_scene_adapter(monkeypatch):
    from gr00t.rl.tests.joint_grasp_test_support import install_abstract_hand_scene_adapter
    install_abstract_hand_scene_adapter(monkeypatch)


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
    f,m,s=fixture();(p,q,a,changed,valid),_=proposal(f,m,s,[True,False])
    torch.testing.assert_close(p,s['ee_pos'].new_tensor([[.002,.001,0.]]))
    assert a.item()>-.4 and valid.item() and changed.item()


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
    (p,q,a,changed,valid),points=proposal(f,m,s,[False,True],q=orientation)
    actual=s['gripper_position'][:,0]
    local=rotate(_quat_conjugate(m.moving_pose(actual)),points[:,1]-m.pivot)
    future=p+rotate(q,rotate(m.moving_pose(a),local)+m.pivot)
    torch.testing.assert_close(future[:,2],points[:,1,2],atol=1e-10,rtol=0)
    torch.testing.assert_close(p[:,:2],p.new_tensor([[.002,.001]]))
    assert -.4<a.item()<=-.396 and valid.item()


def test_bilateral_holds_aperture_and_closure_coordinate():
    f,m,s=fixture();(p,q,a,changed,valid),_=proposal(f,m,s,[True,True])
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
    (p,q,a,changed,valid),_=proposal(f,m,s,[True,True],p=previous)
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
    p,q,a,_,valid=f.propose(torch.tensor([0]),s,previous,desired_q,f.angle.clone(),
        torch.tensor([True]),torch.tensor([0.]),torch.tensor([-1.]),torch.tensor([[True,True]]),
        torch.tensor([[2.,2.]]),points,m,.02)
    before=previous+rotate(previous_q,fixed_local)
    after=p+rotate(q,fixed_local)
    torch.testing.assert_close(after[:,2],before[:,2],atol=1e-10,rtol=0)
    assert (p-previous).norm().item()<=.012*.02+1e-9
    assert valid.item()


def test_rejected_adjustment_retains_previous_target_without_reopening():
    f,m,s=fixture();rows=torch.tensor([0])
    (p,q,a,_,_),_=proposal(f,m,s,[False,True])
    f.commit(rows,p,q,a,p,torch.tensor([True]),.02)
    saved=(f.position.clone(),f.angle.clone())
    (p,q,a,_,_),_=proposal(f,m,s,[True,False])
    f.commit(rows,p,q,a,p,torch.tensor([False]),.02)
    torch.testing.assert_close(f.position,saved[0]);torch.testing.assert_close(f.angle,saved[1])
    # A later nominal aperture behind the accepted feedback cannot reopen it.
    (p,q,a,_,_),_=proposal(f,m,s,[False,False])
    assert a.item()>=saved[1].item()


def test_excessive_force_rejects_adjustment_instead_of_opening():
    f,m,s=fixture();(_,_,a,_,valid),_=proposal(f,m,s,[True,False],forces=torch.tensor([[60.,0.]]))
    assert not valid.item() and a.item()>=-.4


def test_short_segment_preserves_pair_identity_and_one_second_clock(monkeypatch):
    import gr00t.rl.auto_open.grasp_feedback as module
    from gr00t.rl.robot_control import pose_planning
    f,m,s=fixture();rows=torch.tensor([0])
    monkeypatch.setattr(module,'world_boxes',lambda model,p,q,a:p[:,None,None].expand(-1,1,8,-1))
    def inverse(p,q,**kwargs):
        return SimpleNamespace(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',inverse)
    def pairs(rows,corners,margin):
        return (corners[:,0,0,0]>.001)[:,None],torch.ones(len(rows),1,dtype=torch.bool)
    scene=SimpleNamespace(update=lambda state:None,clear_pairs=pairs)
    lever=SimpleNamespace(update=lambda state:None,gaps=lambda rows,model,p,q,a,**kwargs:
        (p.new_full((len(p),),.002),p.new_full((len(p),),.002),torch.zeros_like(p),torch.zeros_like(p)))
    fsm=SimpleNamespace(joint_grasp_scene=scene,joint_grasp_model=m,joint_grasp_lever=lever,
        grasp_feedback_joint_ids=torch.arange(6),grasp_feedback_joint_limits=torch.tensor([[-3.,3.]]*6))
    s['root_states']=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]],dtype=torch.float64)
    s['dof_pos']=torch.zeros(1,6,dtype=torch.float64)
    f.observe(fsm,s,rows)
    p=torch.tensor([[.003,0.,0.]],dtype=torch.float64)
    assert f.safe_segment(fsm,s,rows,p,s['ee_orn'],s['gripper_position'][:,0],.02).item()
    # After separating, the initial pair cannot be contacted again, even
    # while the original one-second allowance has time remaining.
    s['ee_pos']=p
    assert not f.safe_segment(fsm,s,rows,p*0,s['ee_orn'],s['gripper_position'][:,0],.02).item()
    f.begin(rows);s['ee_pos']=p*0
    f.observe(fsm,s,rows);f.elapsed[rows]=1.
    assert not f.safe_segment(fsm,s,rows,p*0,s['ee_orn'],s['gripper_position'][:,0],.02).item()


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
    target,q,a,_,valid=result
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
        (p,q,a,_,valid),_=proposal(f,m,s,[True,False])
        assert valid.item()
        f.commit(rows,p,q,a,p.new_tensor([[.002,.001,.003]]),torch.tensor([True]),.02)
    assert -.4<=f.angle.item()<=-.4+.012+1e-12


def test_moving_contact_catches_up_actuator_lag_without_reopening_or_new_closure():
    f,m,s=fixture();rows=torch.tensor([0])
    f.initialized[rows]=True
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn']
    f.angle[rows]=-.394  # Already issued; actual is still -.4.
    (p,q,a,_,valid),points=proposal(f,m,s,[False,True])
    assert valid.item()
    assert a.item()==f.angle.item()  # No new closure until compensation catches up.
    assert f.pause_route.item()
    assert 0.<p[0,2].item()<=.012*.02+1e-12
    torch.testing.assert_close(p[:,:2],p.new_tensor([[.002,.001]]))
    # Let the wrist follow while the aperture remains temporarily behind.
    s['ee_pos']=p.clone()
    f.commit(rows,p,q,a,p.new_tensor([[.002,.001,.003]]),valid,.02)
    (p2,q2,a2,_,valid2),_=proposal(f,m,s,[False,True])
    assert valid2.item() and a2.item()>=a.item()
    assert abs((p2-p)[0,2].item())<=.012*.02+1e-12


def test_safe_full_coupled_step_is_not_overridden_when_actual_jaw_is_ahead():
    f,m,s=fixture();rows=torch.tensor([0])
    f.initialized[rows]=True
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn']
    f.angle[rows]=-.404  # Actual -.4 is slightly ahead of the last command.
    (p,q,a,_,valid),points=proposal(f,m,s,[False,True])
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
        (p,q,a,_,valid),_=proposal(f,m,s,[False,False],p=nominal)
        assert valid.item() and a.item()==-.4 and f.pause_route.item()
        assert (p-previous)[0,2].abs()<=.012*.02+1e-12
        assert (p-nominal)[0,2].abs()<f.offset[0,2].abs()
        f.commit(rows,p,q,a,nominal,valid,.02);steps+=1
        assert steps<10
    (_,_,a,_,valid),_=proposal(f,m,s,[False,False],p=nominal)
    assert valid.item() and a.item()>-.4 and not f.pause_route.item()


def test_feedback_step_backtracks_only_unresolved_rows_and_publishes_certified_target():
    f=CoupledGraspFeedback(4,'cpu')
    rows=torch.tensor([3,0,2])
    f.position[rows]=0
    f.orientation[rows,0]=1
    f.angle[rows]=-.4
    p=torch.tensor([[.001,0.,0.]]*3,dtype=torch.float64)
    q=f.orientation[rows].clone()
    a=torch.tensor([-.396]*3,dtype=torch.float64)
    calls=[]
    def certificate(fsm,state,owners,position,orientation,aperture,dt):
        calls.append((owners.clone(),position.clone(),aperture.clone()))
        # Different environment geometry admits the full step, a quarter,
        # and no step respectively. The complete certificate is rerun each time.
        limit=torch.tensor([.0003,0.,0.,.002],dtype=torch.float64)[owners]
        return position[:,0]<=limit
    f.safe_segment=certificate
    accepted=f.certify(None,{},rows,p,q,a,.02)
    assert accepted.tolist()==[True,True,False]
    assert [owners.tolist() for owners,_,_ in calls]==[[3,0,2],[0,2],[0,2]]+[[2]]*6
    torch.testing.assert_close(p[1],torch.tensor([.00025,0.,0.],dtype=torch.float64),atol=1e-10,rtol=0)
    torch.testing.assert_close(a[1],torch.tensor(-.399,dtype=torch.float64),atol=2e-8,rtol=0)
    assert (a>=f.angle[rows]).all()
    assert f.pause_route.tolist()==[True,False,False,False]
    # Certification never commits failed candidates or affects unrelated rows.
    torch.testing.assert_close(f.position,torch.zeros_like(f.position))


def test_shortened_feedback_cannot_bypass_a_failing_full_segment_certificate():
    f,m,s=fixture();rows=torch.tensor([0])
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn'];f.angle[rows]=-.4
    p=s['ee_pos'].new_tensor([[.001,0.,0.]])
    q=s['ee_orn'].clone();a=p.new_tensor([-.396])
    calls=[]
    def blocked(*args):
        calls.append(args)
        return torch.tensor([False])
    f.safe_segment=blocked
    accepted=f.certify(None,s,rows,p,q,a,.02)
    assert not accepted.any() and len(calls)==9
    f.commit(rows,p,q,a,p,accepted,.02)
    assert f.angle.item()==-.4
    torch.testing.assert_close(f.position,s['ee_pos'])


def test_feedback_can_reach_a_small_feasible_step_near_the_contact_boundary():
    f,m,s=fixture();rows=torch.tensor([0])
    f.position[rows]=s['ee_pos'];f.orientation[rows]=s['ee_orn'];f.angle[rows]=-.4
    p=s['ee_pos'].new_tensor([[.001,0.,0.]])
    q=s['ee_orn'].clone();a=p.new_tensor([-.396])
    f.safe_segment=lambda fsm,state,rows,p,q,a,dt:p[:,0]<=.00002
    assert f.certify(None,s,rows,p,q,a,.02).item()
    torch.testing.assert_close(p[:,0],torch.tensor([.001/64],dtype=torch.float64),atol=1e-12,rtol=0)
    assert a.item()>=-.4 and f.pause_route.item()


def test_geometric_closure_recovery_holds_aperture_and_last_command_origin():
    f,m,s=fixture();rows=torch.tensor([0]);f.initialized[:]=True;f.closing[:]=True
    f.position[:]=torch.tensor([[0.,0.,.001]],dtype=torch.float64)
    f.orientation[:]=s['ee_orn'];f.angle[:]=-.4;f.offset[:]=f.position
    previous=f.position.clone();previous_a=f.angle.clone()
    s['ee_pos'][:,2]=.02  # Measurement is not the next command's origin.
    fsm=SimpleNamespace(joint_grasp_model=m,q_open=torch.tensor([-1.]),
        _handle_contacts=lambda state,owners:(torch.zeros(len(owners),2,dtype=torch.bool),None,None))
    calls=[]
    def certificate(fsm,state,owners,p,q,a,dt):
        calls.append((p.clone(),a.clone()))
        f.last_segment_gaps[owners]=torch.tensor([[0.,-.0006]],dtype=torch.float64)
        return (p[:,2]>previous[0,2]+.00005)&((a-previous_a).abs()<1e-12)
    f.safe_segment=certificate
    p=previous.clone();q=f.orientation.clone();a=previous_a+.0036
    accepted=f.certify(fsm,s,rows,p,q,a,.02,nominal=torch.zeros_like(p))
    assert accepted.item() and len(calls)==10
    assert (p-previous).norm().item()<=.012*.02+1e-9
    assert p[0,2]>previous[0,2] and p[0,2]<.002
    torch.testing.assert_close(a,previous_a,rtol=0,atol=0)
    assert f.geometric_recovery.item() and f.geometric_recovery_steps.item()==1
    assert f.pause_route.item()
    f.commit(rows,p,q,a,torch.zeros_like(p),accepted,.02)
    # Losing force contact must not erase the clearance correction on the
    # next tick and oscillate back to the blocked nominal target.
    (next_p,_,_,_,_),_=proposal(f,m,s,[False,False],p=torch.zeros_like(p))
    torch.testing.assert_close(next_p,p,rtol=0,atol=1e-12)
    assert not f.recenter_steps.any()
    proposal(f,m,s,[True,False],p=torch.zeros_like(p))
    assert not f.geometric_recovery.any()


def test_geometric_recovery_does_not_override_contacts_or_rejected_certificates():
    for touching in (True,False):
        f,m,s=fixture();rows=torch.tensor([0]);f.closing[:]=True
        f.orientation[:]=s['ee_orn'];f.angle[:]=-.4
        fsm=SimpleNamespace(joint_grasp_model=m,q_open=torch.tensor([-1.]),
            _handle_contacts=lambda state,owners:(torch.full((len(owners),2),touching,dtype=torch.bool),None,None))
        calls=[]
        def reject(fsm,state,owners,p,q,a,dt):
            calls.append(p.clone());f.last_segment_gaps[owners]=torch.tensor([[0.,-.0006]],dtype=torch.float64)
            return torch.zeros(len(owners),dtype=torch.bool)
        f.safe_segment=reject;p=f.position.clone();q=f.orientation.clone();a=f.angle+.0036
        assert not f.certify(fsm,s,rows,p,q,a,.02).item()
        assert len(calls)==(9 if touching else 17)
        assert not f.geometric_recovery.any() and not f.geometric_recovery_steps.any()
        assert not f.position.any() and f.angle.item()==-.4


def test_geometric_recovery_keeps_existing_sixty_mm_offset_bound():
    f,m,s=fixture();rows=torch.tensor([0]);f.closing[:]=True
    f.position[:,2]=.06;f.offset[:]=f.position;f.orientation[:]=s['ee_orn'];f.angle[:]=-.4
    fsm=SimpleNamespace(joint_grasp_model=m,q_open=torch.tensor([-1.]),
        _handle_contacts=lambda state,owners:(torch.zeros(len(owners),2,dtype=torch.bool),None,None))
    calls=[]
    def certificate(fsm,state,owners,p,q,a,dt):
        calls.append(p.clone());f.last_segment_gaps[owners]=torch.tensor([[0.,-.0006]],dtype=torch.float64)
        return (p[:,2]>.06)&((a+.4).abs()<1e-12)
    f.safe_segment=certificate;p=f.position.clone();q=f.orientation.clone();a=f.angle+.0036
    assert not f.certify(fsm,s,rows,p,q,a,.02,nominal=torch.zeros_like(p)).item()
    assert all(v[0,2]<=.06 for v in calls)


def test_geometric_recovery_can_fit_between_two_constrained_jaws():
    f,m,s=fixture();rows=torch.tensor([0]);f.closing[:]=True
    f.orientation[:]=s['ee_orn'];f.angle[:]=-.4
    fsm=SimpleNamespace(joint_grasp_model=m,q_open=torch.tensor([-1.]),
        _handle_contacts=lambda state,owners:(torch.zeros(len(owners),2,dtype=torch.bool),None,None))
    previous=f.position.clone();aperture=f.angle.clone()
    def narrow_certificate(fsm,state,owners,p,q,a,dt):
        f.last_segment_gaps[owners]=torch.tensor([[0.,-.0006]],dtype=torch.float64)
        displacement=p[:,2]-previous[owners,2]
        return (displacement>1.e-5)&(displacement<2.e-5)&((a-aperture[owners]).abs()<1e-12)
    f.safe_segment=narrow_certificate
    p=previous.clone();q=f.orientation.clone();a=aperture+.0036
    assert f.certify(fsm,s,rows,p,q,a,.02,nominal=previous).item()
    assert 1.e-5<float(p[0,2]-previous[0,2])<2.e-5
    torch.testing.assert_close(a,aperture,rtol=0,atol=0)
    assert f.geometric_recovery_steps.item()==1 and f.pause_route.item()


def test_feedback_large_room_pairs_are_bounded_without_resetting_contact_clock(monkeypatch):
    import gr00t.rl.auto_open.grasp_feedback as module
    from gr00t.rl.robot_control import pose_planning
    _,model,state=fixture();count=3
    state={k:v.expand(count,*v.shape[1:]).clone()for k,v in state.items()}
    feedback=CoupledGraspFeedback(count,'cpu');rows=torch.arange(count)
    state['root_states']=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]],dtype=torch.float64).expand(count,-1)
    state['dof_pos']=torch.zeros(count,6,dtype=torch.float64)
    monkeypatch.setattr(module,'world_boxes',lambda model,p,q,a:p[:,None,None].expand(-1,1,8,-1))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda p,q,**kwargs:
        SimpleNamespace(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p)))
    queries=[]
    def pairs(owners,corners,margin):
        result=torch.ones(len(owners),2_100_003,dtype=torch.bool)
        x=corners[:,0,0,0]
        result[:,0]=~(((owners!=1)&(x<=.001))|((owners==1)&(x>.002)))
        queries.append(len(owners))
        return result,torch.ones(len(owners),1,dtype=torch.bool)
    scene=SimpleNamespace(update=lambda state:None,clear_pairs=pairs)
    lever=SimpleNamespace(update=lambda state:None,gaps=lambda rows,model,p,q,a,**kwargs:
        (p.new_full((len(p),),.002),p.new_full((len(p),),.002),torch.zeros_like(p),torch.zeros_like(p)))
    fsm=SimpleNamespace(joint_grasp_scene=scene,joint_grasp_model=model,joint_grasp_lever=lever,
        grasp_feedback_joint_ids=torch.arange(6),grasp_feedback_joint_limits=torch.tensor([[-3.,3.]]*6))
    feedback.observe(fsm,state,rows);feedback.elapsed[2]=1.;queries.clear()
    goal=state['ee_pos'].clone();goal[:,0]=.003
    result=feedback.safe_segment(fsm,state,rows,goal,state['ee_orn'],state['gripper_position'][:,0],.02)
    assert result.tolist()==[True,False,False]
    assert max(queries)==1
