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


@pytest.mark.parametrize('route_valid',[True,False])
def test_qualified_endpoint_keeps_state_owners_and_is_planned_once(monkeypatch,route_valid):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import joint_grasp, joint_grasp_endpoint, grasp_kinematics, ee_endpoint_route
    rows=torch.tensor([2,0]);state_rows=torch.tensor([1,3])
    p=torch.tensor([[0.,0.,.8],[.1,.2,.9],[.2,.3,.8],[.4,.1,.8]],dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]]).expand(4,-1).clone()
    roots=p.new_zeros(4,13);roots[:,3]=1
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,
        gripper_command=p.new_zeros(4,1),root_states=roots,
        dof_pos=torch.arange(24).reshape(4,6).double())
    end=p[state_rows]+p.new_tensor([.2,.1,.1]);eq=q[state_rows]
    yes=torch.ones(2,1,dtype=torch.bool);angle=p.new_full((2,1),-.2)
    scene=NS(room=object());selected=[];calls=[]
    def endpoint(model,endpoint_scene,*args):
        assert endpoint_scene.room is None and scene.room is not None
        selected.append(True)
        return end[:,None],eq[:,None],angle,yes.clone(),yes.clone(),angle
    monkeypatch.setattr(joint_grasp_endpoint,'solve_grasp_endpoints',endpoint)
    monkeypatch.setattr(grasp_kinematics,'endpoint_inverse',lambda *args:
        (yes[:,0].clone(),p.new_zeros(2,6)))
    def route(model,route_scene,lever,source,owners,target,target_q,aperture,opened,
              joint_ids,limits,*,state_rows,capacity,**kw):
        assert owners.tolist()==[2,0] and state_rows.tolist()==[1,3]
        assert route_scene is scene
        torch.testing.assert_close(source['root_states'][state_rows],roots[state_rows])
        torch.testing.assert_close(source['dof_pos'][state_rows],state['dof_pos'][state_rows])
        torch.testing.assert_close(target,end)
        pp=source['ee_goal_cart_world'][state_rows,None].expand(-1,capacity,-1).clone()
        qq=target_q[:,None].expand(-1,capacity,-1).clone()
        aa=aperture[:,None].expand(-1,capacity).clone()
        pp[:,-1]=target
        calls.append(pp.clone())
        route_scene._ee_gradient_last_metrics=dict(initial_obstacle_cost=p.new_ones(2),
            final_obstacle_cost=p.new_zeros(2))
        valid=torch.full((2,),route_valid,dtype=torch.bool)
        guide=NS(inverse_witness=p.new_zeros(2,capacity,6),main_objective_evaluations=11,
                 mesh_valid=valid.clone(),inverse_valid=valid.clone())
        return pp,qq,aa,torch.full((2,),capacity),valid,guide
    monkeypatch.setattr(ee_endpoint_route,'plan_endpoint_route',route)
    result=joint_grasp.plan_joint_grasp(state,rows,object(),scene,end,
        p.new_tensor([[0.,1.,0.]]).expand(2,-1),p.new_full((2,),.01),p.new_full((2,),.05),
        p.new_full((2,),-1.),p.new_zeros(2),eq,torch.arange(6),p.new_tensor([[-3.,3.]]*6),
        lever=NS(),state_rows=state_rows,capacity=4,
        door_normal=p.new_tensor([[1.,0.,0.]]).expand(2,-1),panel_body_index=1)
    assert len(selected)==len(calls)==1
    assert result.valid.tolist()==[route_valid]*2
    assert result.diagnostics['attempted_routes'].tolist()==[1,1]
    assert result.diagnostics['optimization_evaluations'].tolist()==[11,11]
    assert torch.equal(result.positions,calls[0])


def test_qualified_endpoint_bypasses_retired_connection_and_refinement_paths(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import joint_grasp,joint_grasp_endpoint,grasp_kinematics
    from gr00t.rl.auto_open import grasp_connection_search,grasp_red_refinement,ee_endpoint_route
    def obsolete(*args,**kw):
        raise AssertionError('Retired connection/refinement path was called')
    monkeypatch.setattr(grasp_connection_search,'search_configuration_connections',obsolete)
    monkeypatch.setattr(grasp_red_refinement,'refine_grasp',obsolete)
    p=torch.tensor([[.1,.2,.9]],dtype=torch.float64)
    q=p.new_tensor([[1.,0.,0.,0.]])
    root=p.new_zeros(1,13);root[:,3]=1
    state=dict(ee_goal_cart_world=p,ee_goal_orn_quat_world=q,gripper_command=p.new_zeros(1,1),
               root_states=root,dof_pos=p.new_zeros(1,6))
    yes=torch.ones(1,1,dtype=torch.bool);angle=p.new_full((1,1),-.2)
    monkeypatch.setattr(joint_grasp_endpoint,'solve_grasp_endpoints',lambda *args:
        (p[:,None],q[:,None],angle,yes.clone(),yes.clone(),angle))
    monkeypatch.setattr(grasp_kinematics,'endpoint_inverse',lambda *args:(yes[:,0],p.new_zeros(1,6)))
    calls=[]
    def route(model,scene,lever,state,owners,target,target_q,aperture,*args,capacity,**kw):
        calls.append(owners.tolist())
        scene._ee_gradient_last_metrics=dict(initial_obstacle_cost=p.new_ones(1),final_obstacle_cost=p.new_zeros(1))
        guide=NS(inverse_witness=p.new_zeros(1,capacity,6),main_objective_evaluations=2,
                 mesh_valid=yes[:,0],inverse_valid=yes[:,0])
        return (target[:,None].expand(-1,capacity,-1),target_q[:,None].expand(-1,capacity,-1),
                aperture[:,None].expand(-1,capacity),torch.full((1,),capacity),yes[:,0],guide)
    monkeypatch.setattr(ee_endpoint_route,'plan_endpoint_route',route)
    result=joint_grasp.plan_joint_grasp(state,torch.tensor([0]),None,NS(room=None),p,
        p.new_tensor([[0.,1.,0.]]),p.new_full((1,),.01),p.new_full((1,),.05),p.new_full((1,),-1.),
        p.new_zeros(1),q,torch.arange(6),p.new_tensor([[-3.,3.]]*6),lever=NS(),capacity=4,
        door_normal=p.new_tensor([[1.,0.,0.]]),panel_body_index=1)
    assert calls==[[0]] and result.valid.all()
    assert result.diagnostics['connection_route_attempts'].tolist()==[0]
    assert result.diagnostics['optimization_evaluations'].tolist()==[2]
