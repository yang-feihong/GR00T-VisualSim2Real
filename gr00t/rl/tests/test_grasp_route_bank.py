from gr00t.rl.auto_open import gripper_soft_region
"""Parallel initial routes preserve one admitted pair of boundary commands."""
import pytest
import torch
from gr00t.rl.auto_open.ee_initial_route import initial_grasp_route,initial_grasp_route_bank
from gr00t.rl.auto_open.grasp_capture import closure_is_monotone


@pytest.mark.parametrize('candidates',[1,2,4,6])
def test_route_bank_keeps_original_reference_and_all_boundaries(candidates):
    start=torch.tensor([[0.,0.,1.],[1024.125,-512.25,1.1]],dtype=torch.float64)
    end=start+start.new_tensor([[.25,.05,-.1],[.3,-.1,-.2]])
    q=start.new_tensor([[1.,0.,0.,0.],[.9238795,0.,.3826834,0.]])
    q=q/q.norm(dim=-1,keepdim=True)
    eq=start.new_tensor([[.7071068,0.,.7071068,0.],[1.,0.,0.,0.]])
    eq=eq/eq.norm(dim=-1,keepdim=True)
    initial=start.new_zeros(2);opened=initial-1.;closed=initial-.2
    args=(start,q,end,eq,initial,opened,closed)
    original=initial_grasp_route(*args,dt=.02,capacity=1024)
    bank=initial_grasp_route_bank(*args,dt=.02,capacity=1024,candidate_count=candidates)
    for old,new in zip(original,bank):torch.testing.assert_close(new[:,0],old,atol=0,rtol=0)
    p,turn,a,length=bank
    assert p.shape==(2,candidates,1024,3)
    assert (length<=1024).all()
    for owner in range(2):
        for route in range(candidates):
            last=length[owner,route]-1
            assert torch.equal(p[owner,route,0],start[owner].float().double())
            assert torch.equal(p[owner,route,last],end[owner].float().double())
            assert torch.equal(turn[owner,route,0],q[owner].float().double())
            assert torch.equal(turn[owner,route,last],eq[owner].float().double())
    assert closure_is_monotone(a.flatten(0,1),length.flatten()).all()
    assert torch.equal(p,p.float().double())


def test_zero_distance_route_bank_remains_finite():
    p=torch.tensor([[.2,0.,.9]],dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]])
    z=p.new_zeros(1)
    bank=initial_grasp_route_bank(p,q,p,q,z,z-1,z-.2,dt=.02,capacity=1024,candidate_count=6)
    assert all(torch.isfinite(v).all()for v in bank)


def test_parallel_optimizer_keeps_candidate_and_state_owners(monkeypatch):
    from gr00t.rl.tests.joint_grasp_test_support import skip_configuration_search
    skip_configuration_search(monkeypatch)
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import ee_initial_route, ee_gradient_route
    from gr00t.rl.auto_open import joint_grasp, joint_grasp_endpoint, grasp_kinematics
    from gr00t.rl.robot_control import pose_planning

    monkeypatch.setattr(ee_initial_route,'GRASP_ROUTE_CANDIDATE_COUNT',4)
    monkeypatch.setattr(ee_initial_route,'GRASP_ROUTE_EVALUATIONS',10)
    rows=torch.tensor([2,0]);state_rows=torch.tensor([1,3])
    p=torch.tensor([[0.,0.,.8],[.1,.2,.9],[.2,.3,.8],[.4,.1,.8]],dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]]).expand(4,-1).clone()
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,
        gripper_command=p.new_zeros(4,1),root_states=torch.arange(52).reshape(4,13).double(),
        dof_pos=torch.arange(24).reshape(4,6).double())
    end=p[state_rows]+p.new_tensor([.2,.1,.1]);eq=q[state_rows]
    yes=torch.ones(2,1,dtype=torch.bool);angle=p.new_full((2,1),-.2)
    scene=NS(room=object());selected=[]
    def endpoint(model,endpoint_scene,*args):
        assert endpoint_scene.room is None and scene.room is not None
        selected.append(True)
        return end[:,None],eq[:,None],angle,yes.clone(),yes.clone(),angle
    monkeypatch.setattr(joint_grasp_endpoint,'solve_grasp_endpoints',endpoint)
    monkeypatch.setattr(grasp_kinematics,'endpoint_inverse',lambda *args:
        (yes[:,0].clone(),p.new_zeros(2,6)))
    calls=[]
    def optimize(pp,qq,aa,ll,owners,*args,**kw):
        assert owners.tolist()==[2,2,2,2,0,0,0,0]
        assert torch.equal(kw['roots'],state['root_states'][state_rows.repeat_interleave(4)])
        assert torch.equal(kw['joints'],state['dof_pos'][state_rows.repeat_interleave(4)])
        assert kw['iterations']==9
        calls.append((pp.clone(),qq.clone(),aa.clone(),ll.clone()))
        return pp,qq,aa,ll
    monkeypatch.setattr(ee_gradient_route,'optimize_route',optimize)
    probes=[]
    def inverse(pp,*args,**kwargs):
        probes.append(len(pp))
        return (torch.tensor([False,False,True,True,True,False,True,True])
            if len(probes)==1 else torch.ones(len(pp),dtype=torch.bool)),{}
    monkeypatch.setattr(pose_planning,'validate_pose_path',inverse)
    monkeypatch.setattr(joint_grasp,'grasp_route_geometry',lambda m,s,r,pp,*args,**kw:
        (torch.ones(pp.shape[:2],dtype=torch.bool),{}))
    result=joint_grasp.plan_joint_grasp(state,rows,object(),scene,end,
        p.new_tensor([[0.,1.,0.]]).expand(2,-1),p.new_full((2,),.01),p.new_full((2,),.05),
        p.new_full((2,),-1.),p.new_zeros(2),eq,torch.arange(6),p.new_tensor([[-3.,3.]]*6),
        lever=NS(),state_rows=state_rows,door_normal=p.new_tensor([[1.,0.,0.]]).expand(2,-1),panel_body_index=1)
    assert len(selected)==len(calls)==1
    assert result.valid.tolist()==[True,True]
    assert result.diagnostics['attempted_routes'].tolist()==[4,4]
    assert result.diagnostics['optimization_evaluations'].tolist()==[40,40]
    assert result.diagnostics['route_inverse_probe_rejections'].tolist()==[2,1]
    assert result.diagnostics['selected_route'].tolist()==[2,0]
    assert torch.equal(result.positions,calls[0][0][[2,4]])


def test_batched_optimizer_matches_independent_candidate_updates(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import ee_gradient_route as opt,ee_red_box_cover,ee_red_boxes_gpu

    class Cover:
        local_axes=[1.,0.,0.,0.]
        stats={'cell_m':.003}
        angle_step=.01
        points=torch.zeros(1,3)
        @property
        def halves(self):
            return self.select_boxes(self.points.new_zeros(1,1))[2]
        @property
        def weights(self):
            return self.select_boxes(self.points.new_zeros(1,1))[1]

        def select_boxes(self,angles):
            local=angles.new_zeros(*angles.shape,1,3)
            return local,angles.new_ones(*angles.shape,1),torch.full_like(local,.001)
    class Scene:
        def __init__(self,scene,rows):self.rows=rows
        def overlap(self,p,q,local,halves,axes):
            height=p.new_tensor([.81,.78,.84])[self.rows]
            gap=(p[...,2]-height[:,None])[...,None]
            normal=torch.zeros_like(local);normal[...,2]=1
            return gap,normal,torch.zeros_like(local)
    monkeypatch.setattr(ee_red_box_cover,'build_box_cover',lambda model:Cover())
    monkeypatch.setattr(ee_red_boxes_gpu,'PackedRedBoxScene',Scene)
    monkeypatch.setattr(gripper_soft_region,'soft_scene',lambda scene,*args:scene)
    t=torch.linspace(0,1,65,dtype=torch.float64)
    p=torch.stack((.15*t,t*0,.8+t*.03),-1)[None].expand(3,-1,-1).clone()
    p[1,:,2]+=.02
    q=p.new_tensor([1.,0.,0.,0.]).expand(3,65,4).clone()
    a=p.new_full((3,65),-1.);length=torch.full((3,),65,dtype=torch.long)
    rows=torch.tensor([2,0,2]);opened=p.new_full((3,),-1.)
    def run(ix):return opt.optimize_route(p[ix],q[ix],a[ix],length[ix],rows[ix],None,NS(room=None),
        opened[ix],opened[ix],dt=.02,capacity=512,panel_index=1,iterations=4)
    batch=run(torch.arange(3))
    singles=[run(torch.tensor([i]))for i in range(3)]
    for index,value in enumerate(batch):
        torch.testing.assert_close(value,torch.cat([v[index]for v in singles]),atol=1e-7,rtol=1e-7)


def test_primary_connections_keep_scene_and_state_owners_and_skip_optimizer(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import joint_grasp,joint_grasp_endpoint,grasp_kinematics,grasp_connection_search,ee_gradient_route
    rows=torch.tensor([2,0]);state_rows=torch.tensor([1,3]);p=torch.tensor([[0.,0.,.8],[.1,.2,.9],[.2,.3,.8],[.4,.1,.8]],dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]]).expand(4,-1).clone();end=p[state_rows]+p.new_tensor([.1,0.,0.]);eq=q[state_rows]
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,gripper_command=p.new_zeros(4,1),
        root_states=torch.arange(52).reshape(4,13).double(),dof_pos=torch.arange(24).reshape(4,6).double())
    yes=torch.ones(2,1,dtype=torch.bool);a=p.new_full((2,1),-.2)
    monkeypatch.setattr(joint_grasp_endpoint,'solve_grasp_endpoints',lambda *args:(end[:,None],eq[:,None],a,yes.clone(),yes.clone(),a))
    monkeypatch.setattr(grasp_kinematics,'endpoint_inverse',lambda *args:(yes[:,0],p.new_zeros(2,6)))
    def primary(start,start_q,target,target_q,roots,joints,*args,capacity,rows,**kw):
        assert rows.tolist()==[2,0]
        torch.testing.assert_close(start,p[state_rows]);torch.testing.assert_close(roots,state['root_states'][state_rows]);torch.testing.assert_close(joints,state['dof_pos'][state_rows])
        pos=start[:,None].expand(2,capacity,3).clone();pos[:,-1]=target
        angle=start.new_zeros(2,capacity);angle[:,-1]=-.2
        ones=torch.ones(2,dtype=torch.long)
        return pos,start_q[:,None].expand(2,capacity,4).clone(),angle,ones*capacity,yes[:,0],dict(attempts=ones*16,inverse_routes=ones,geometry_routes=ones,inverse_queries=ones,geometry_queries=ones,selected=ones-1)
    monkeypatch.setattr(grasp_connection_search,'search_configuration_connections',primary)
    monkeypatch.setattr(ee_gradient_route,'optimize_route',lambda *args,**kw:(_ for _ in ()).throw(AssertionError('Successful primary paths must not be optimized again')))
    result=joint_grasp.plan_joint_grasp(state,rows,None,NS(room=None),end,p.new_tensor([[0.,1.,0.]]).expand(2,-1),
        p.new_full((2,),.01),p.new_full((2,),.05),p.new_full((2,),-1.),p.new_zeros(2),eq,torch.arange(6),p.new_tensor([[-3.,3.]]*6),
        lever=NS(),state_rows=state_rows,capacity=4,door_normal=p.new_tensor([[1.,0.,0.]]).expand(2,-1),panel_body_index=1)
    assert result.valid.all() and result.diagnostics['optimization_evaluations'].tolist()==[0,0]
    assert result.diagnostics['connection_route_attempts'].tolist()==[16,16]
