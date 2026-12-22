from types import SimpleNamespace as NS
import torch
import pytest

@pytest.mark.parametrize('empty_pitches',[0,1])
def test_one_failed_initial_path_stops_all_other_pitches(monkeypatch,empty_pitches):
    from gr00t.rl.auto_open import joint_grasp_precheck as pc
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    calls=[];n=5;capacity=4
    g={'handle_center_local':torch.zeros(n,3),'handle_axis_local':torch.tensor([[0.,1.,0.]]).expand(n,-1),'handle_free_axis_local':torch.tensor([[1.,0.,0.]]).expand(n,-1),'handle_radius':torch.ones(n),'handle_half_length':torch.ones(n),'door_normal':torch.tensor([[1.,0.,0.]]).expand(n,-1)}
    planner=NS(gpu_stage_constants={'geometry':g,'quat':torch.tensor([[[1.,0.,0.,0.]]]).expand(n,5,-1)},arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-3.,3.]]*6),joint_grasp_lever=None,_record_stats=lambda *args,**kw:None)
    fsm=NS(grasp_path=NS(capacity=capacity),handle_body_idx=0,q_open=torch.zeros(n),q_closed=torch.zeros(n),env=NS(dt=.02),panel_body_idx=0)
    state={'door_body_state_w':torch.zeros(n,1,13)};state['door_body_state_w'][:,:,3]=1
    rows=torch.tensor([4,1])
    def plan(state,rr,*args,**kw):
        calls.append(rr.clone());attempted=0 if len(calls)<=empty_pitches else 1
        assert not any(k in kw for k in ('roadmap_only','route_work','detour_allowance'))
        return JointGraspPlan(torch.zeros(len(rr),capacity,3),torch.tensor([[[1.,0.,0.,0.]]]).expand(len(rr),capacity,-1),torch.zeros(len(rr),capacity),torch.ones(len(rr),dtype=torch.long),torch.zeros(len(rr),dtype=torch.bool),{'attempted_routes':torch.full((len(rr),),attempted,dtype=torch.long),'optimization_evaluations':torch.full((len(rr),),attempted*20,dtype=torch.long)})
    monkeypatch.setattr(pc,'plan_joint_grasp',plan)
    result=pc._search_grasp(planner,fsm,state,rows,None,None)
    assert len(calls)==empty_pitches+1
    assert all(torch.equal(rr,rows) for rr in calls)
    assert result['diagnostics']['attempted_routes'].sum(-1).tolist()==[1,1]
    assert not result['plan'].valid.any()


def test_full_admission_rejection_does_not_restart_optimization(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp_precheck as pc,grasp_certification as cert
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    calls=[];n=2;capacity=4
    plan=JointGraspPlan(torch.zeros(n,capacity,3),torch.zeros(n,capacity,4),torch.zeros(n,capacity),torch.ones(n,dtype=torch.long),torch.ones(n,dtype=torch.bool),{})
    def search(*args):
        calls.append(1)
        return {'plan':plan,'valid':torch.ones(n,5,dtype=torch.bool),'diagnostics':{'attempted_routes':torch.tensor([[1,0,0,0,0]]*n),'optimization_evaluations':torch.tensor([[20,0,0,0,0]]*n)}}
    monkeypatch.setattr(pc,'_search_grasp',search)
    monkeypatch.setattr(cert,'certify_grasp',lambda *args:torch.zeros(n,dtype=torch.bool))
    scene=NS(update=lambda state:None);lever=NS(update=lambda state:None)
    planner=NS(joint_grasp_scene=scene,joint_grasp_lever=lever,joint_grasp_model=None,grasp_search_model=None)
    bodies=torch.zeros(5,3,13);bodies[:,:,3]=1
    state=dict(door_body_state_w=bodies,door_joint_position=torch.zeros(5,2))
    fsm=NS(panel_body_idx=1,handle_body_idx=2,handle_joint_idx=1,
        handle_joint_axis_panel_local=torch.tensor([[1.,0.,0.]]).expand(5,-1))
    result=pc.qualify_grasp(planner,fsm,state,torch.tensor([4,1]))
    assert len(calls)==1
    assert result['diagnostics']['optimization_evaluations'].tolist()==[20,20]
    assert result['diagnostics']['route_attempts_total'].tolist()==[1,1]
    assert not result['plan'].valid.any()




def test_low_level_planner_keeps_single_route_configuration(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp as module, joint_grasp_endpoint as endpoint
    from gr00t.rl.auto_open import grasp_kinematics as kin, ee_initial_route as initial_routes
    from gr00t.rl.robot_control import pose_planning as pose
    n=2;capacity=4;p=torch.zeros(n,3,dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]]).expand(n,-1)
    def endpoints(model,scene,lever,rows,center,orientation,*args):
        assert scene.room is None
        positions=center[:,None].expand(-1,7,-1).clone();positions[...,0]+=.1
        return positions,orientation[:,None].expand(-1,7,-1),p.new_zeros(n,7),torch.ones(n,7,dtype=torch.bool),torch.ones(n,7,dtype=torch.bool),p.new_ones(n,7)
    monkeypatch.setattr(endpoint,'solve_grasp_endpoints',endpoints)
    monkeypatch.setattr(kin,'endpoint_inverse',lambda p,q,*a:(torch.ones(len(p),dtype=torch.bool),p.new_zeros(len(p),6)))
    monkeypatch.setattr(pose,'validate_pose_path',lambda p,*a,**kw:(torch.ones(len(p),dtype=torch.bool),None))
    def sample(start,start_q,end,end_q,initial,opened,closed,*a,**kw):
        return start[:,None].expand(-1,capacity,-1).clone(),start_q[:,None].expand(-1,capacity,-1).clone(),initial[:,None].expand(-1,capacity).clone(),torch.full((len(start),),capacity)
    monkeypatch.setattr(initial_routes,'GRASP_ROUTE_CANDIDATE_COUNT',1)
    monkeypatch.setattr(initial_routes,'initial_grasp_route',sample)
    def blocked(model,obstacles,rr,p,*args,**kwargs):
        assert obstacles is scene and obstacles.room=='external obstacles'
        return torch.zeros(p.shape[:2],dtype=torch.bool),{}
    monkeypatch.setattr(module,'grasp_route_geometry',blocked)
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,
        gripper_command=p.new_zeros(n,1),root_states=p.new_zeros(n,13),dof_pos=p.new_zeros(n,6))
    scene=NS(room='external obstacles')
    result=module.plan_joint_grasp(state,torch.tensor([4,1]),None,scene,p,p,
        p.new_ones(n),p.new_ones(n),p.new_full((n,),-1.),p.new_zeros(n),q,
        torch.arange(6),p.new_tensor([[-3.,3.]]*6),capacity=capacity,state_rows=torch.arange(n),
        door_normal=p.new_tensor([[1.,0.,0.]]).expand(n,-1),panel_body_index=0)
    assert not result.valid.any()
    assert scene.room=='external obstacles'
    assert result.diagnostics['attempted_routes'].tolist()==[1,1]


def test_initial_capture_curve_has_terminal_approach_tangent(monkeypatch):
    from gr00t.rl.auto_open import ee_initial_route as module
    captured=[]
    def knots(p,q,*args,**kwargs):
        captured.append((p,q));return p,q,None,None
    monkeypatch.setattr(module,'retime_grasp_knots',knots)
    start=torch.tensor([[-.3,0.,.85]],dtype=torch.float64);end=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64)
    module.initial_grasp_route(start,q,end,q,torch.tensor([-1.]),torch.tensor([-1.]),torch.tensor([0.]),dt=.02,capacity=1024)
    p,qq=captured[0]
    assert torch.equal(p[:,0],start) and torch.equal(p[:,-1],end)
    last=p[0,-1]-p[0,-2]
    assert last[0]/last.norm()>.98
    assert (qq[:,42:]-q[:,None]).abs().max()<1e-9
    line=start[:,None]+torch.linspace(0,1,65)[None,:,None]*(end-start)[:,None]
    assert (p-line).norm(dim=-1).max()>.02


def test_initial_curve_is_covariant_in_rotated_world_frame(monkeypatch):
    from gr00t.rl.auto_open import ee_initial_route as module
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    monkeypatch.setattr(module,'retime_grasp_knots',lambda p,q,*a,**kw:(p,q))
    start=torch.tensor([[-.3,.02,.8]],dtype=torch.float64);end=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64);angle=torch.tensor(.7,dtype=torch.float64)
    turn=torch.tensor([[angle.cos(),0.,angle.sin(),0.]])
    offset=start.new_tensor([[4.,-3.,2.]])
    kwargs=dict(dt=.02,capacity=1024);aperture=torch.tensor([-1.])
    p,qq=module.initial_grasp_route(start,q,end,q,aperture,aperture,aperture,**kwargs)
    pp,qqq=module.initial_grasp_route(_quat_rotate(turn,start)+offset,_quat_multiply(turn,q),_quat_rotate(turn,end)+offset,_quat_multiply(turn,q),aperture,aperture,aperture,**kwargs)
    assert torch.allclose(pp,_quat_rotate(turn[:,None],p)+offset[:,None],atol=1e-10)
    assert torch.allclose(qqq,_quat_multiply(turn[:,None],qq),atol=1e-10)


def test_initial_curve_retains_existing_publication_limits_and_stationary_start():
    from gr00t.rl.auto_open.ee_initial_route import initial_grasp_route
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    start=torch.tensor([[-.3,0.,.8],[0.,0.,1.]],dtype=torch.float64)
    end=torch.tensor([[0.,0.,1.],[0.,0.,1.]],dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]]*2,dtype=torch.float64)
    p,qq,a,length=initial_grasp_route(start,q,end,q,torch.tensor([-.5,-.5]),torch.tensor([-1.,-1.]),torch.tensor([0.,0.]),dt=.02,capacity=1024)
    assert (length<=1024).all()
    for i in range(2):
        count=int(length[i]);assert torch.allclose(p[i,0],start[i],atol=1e-7)
        assert torch.allclose(p[i,count-1],end[i],atol=1e-7)
        assert (p[i,1:count]-p[i,:count-1]).norm(dim=-1).max()<=.002001
        assert (a[i,1:count]-a[i,:count-1]).abs().max()<=GRIPPER_COMMAND_MAX_SPEED_RAD_S*.02+1e-6
    assert torch.allclose(p[1],end[1].expand_as(p[1]))


@pytest.mark.parametrize('dt',[.01,.02,.04])
def test_joint_grasp_and_release_retimer_uses_ten_cm_per_second(dt):
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    p=torch.tensor([[[0.,0.,1.],[.1,0.,1.]]],dtype=torch.float64)
    q=torch.tensor([[[1.,0.,0.,0.],[1.,0.,0.,0.]]],dtype=torch.float64)
    angles=torch.zeros(1,dtype=torch.float64)
    pp,_,_,length=retime_grasp_knots(p,q,angles,-torch.ones_like(angles),angles,
        dt=dt,capacity=1024,aperture_knots=torch.zeros(1,2,dtype=torch.float64))
    n=int(length[0]);assert 1.-1e-8<=(n-1)*dt<=1.+4*dt
    # The existing three inserted phase cuts independently round to whole ticks.
    assert float((pp[:,1:n]-pp[:,:n-1]).norm(dim=-1).max())<=.10*dt+1e-7
