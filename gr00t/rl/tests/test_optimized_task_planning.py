"""Proxy containment, sparse batching and single-attempt full-admission contracts."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull


def test_shared_support_hulls_enclose_different_owner_shapes_and_keep_vertex_order():
    from gr00t.rl.robot_control.convex_proxy import outer_parts
    rng=np.random.default_rng(8)
    points=torch.tensor(rng.normal(size=(3,120,3)),dtype=torch.float64)
    points[1,:,0]*=2;points[2,:,1]+=points[2,:,0]*.5
    spec,vertices=outer_parts([points])
    for owner in range(3):
        hull=ConvexHull(vertices[owner,0,:spec.vertex_sizes[0]].numpy())
        distance=points[owner].numpy()@hull.equations[:,:3].T+hull.equations[:,3]
        assert distance.max()<1e-7
    # Repeated/sparse owner selection preserves the registered hull topology.
    selected=vertices[torch.tensor([2,0,2])]
    torch.testing.assert_close(selected[0],selected[2])
    torch.testing.assert_close(selected[1],vertices[0])


def test_templates_batch_matches_sparse_independent_owners(monkeypatch):
    from gr00t.rl.auto_open.insertion_templates import insertion_templates
    import gr00t.rl.auto_open.insertion_templates as module
    monkeypatch.setattr(module,'solve_pose_targets',lambda p,q,**kw:NS(arm_joint_positions=p.new_zeros((len(p),6))))
    n=3;dtype=torch.float64
    root=torch.zeros(n,13,dtype=dtype);root[:,3]=1
    root[:,:3]=torch.tensor([[0.,0.,.4],[5.,-2.,.6],[-3.,1.,.8]])
    start=root[:,:3]+root.new_tensor([.3,0.,.2]);end=start+root.new_tensor([.1,.04,-.02])
    q=root.new_tensor([1.,0.,0.,0.]).expand(n,-1)
    local=dict(ee_pos=start,ee_orn=q,arm_joint_positions=root.new_zeros(n,6),root_states=root,
        panel_normal=root.new_tensor([1.,0.,0.]).expand(n,-1),panel_tangent=root.new_tensor([0.,1.,0.]).expand(n,-1))
    class Geometry:
        def select(self,owner):return self
        def clearance(self,p,q,maximum_distance):return p.new_full(p.shape[:2],maximum_distance)
    geometry=Geometry();limits=root.new_tensor([[-3.,3.]]*6)
    selected=torch.tensor([2,0,2]);sub={k:v[selected]for k,v in local.items()}
    batched=insertion_templates(sub,end[selected],q[selected],limits,geometry)
    assert batched[0].shape==(3,16,33,3)
    for i,owner in enumerate(selected):
        single=insertion_templates({k:v[owner:owner+1]for k,v in local.items()},end[owner:owner+1],q[owner:owner+1],limits,geometry)
        for key in range(4):torch.testing.assert_close(batched[key][i:i+1],single[key])
    for i,owner in enumerate(selected):
        torch.testing.assert_close(batched[0][i,:,0],start[owner].expand(16,-1))
        torch.testing.assert_close(batched[0][i,:,-1],end[owner].expand(16,-1))


@pytest.mark.parametrize('elapsed_per_search',[0.,3600.])
def test_grasp_full_veto_keeps_rejected_sparse_rows_failed_without_restart(monkeypatch,elapsed_per_search):
    import gr00t.rl.auto_open.joint_grasp_precheck as module
    import gr00t.rl.auto_open.grasp_certification as certificate
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    rows=torch.tensor([4,1,3]);seen=[];now=[0.]
    def search(planner,fsm,state,rr,model,scene):
        seen.append((rr.tolist(),scene.room));now[0]+=elapsed_per_search
        n=len(rr);p=torch.zeros(n,4,3);q=torch.zeros(n,4,4);q[...,0]=1
        valid=torch.ones(n,1,dtype=torch.bool)
        return dict(plan=JointGraspPlan(p,q,torch.zeros(n,4),torch.full((n,),2),valid[:,0].clone(),{}),
            valid=valid.clone(),pose_ok=valid.clone(),joint_checked=valid.clone(),joint_ok=valid.clone(),
            followup_ok=valid.clone(),failed_samples=valid.long()*0,candidate_positions=p[:,:1].clone(),
            candidate_orientations=q[:,:1].clone(),diagnostics={},errors=dict(candidate=torch.empty(0,dtype=torch.long),
            position_error=torch.empty(0),orientation_error=torch.empty(0),positions=torch.empty(0,3),orientations=torch.empty(0,4)))
    monkeypatch.setattr(module,'_search_grasp',search)
    calls=[]
    def certify(planner,fsm,state,rr,bank):
        calls.append(rr.tolist())
        return rr!=1 if len(calls)==1 else torch.ones(len(rr),dtype=torch.bool)
    monkeypatch.setattr(certificate,'certify_grasp',certify)
    scene=NS(update=lambda _:None,room='full_room')
    planner=NS(joint_grasp_scene=scene,joint_grasp_lever=NS(update=lambda _:None),
        joint_grasp_model='original',grasp_search_model='reduced',gpu_stage_constants={'quat':torch.zeros(5,1,4)})
    import time
    with monkeypatch.context() as clock:
        clock.setattr(time,'perf_counter',lambda:now[0])
        result=module.qualify_grasp(planner,NS(),{},rows)
    assert seen==[([4,1,3],'full_room')]
    assert calls==[[4,1,3]] and result['plan'].valid.tolist()==[True,False,True]
    assert scene.room=='full_room' and planner.joint_grasp_model=='original'


def test_directed_shortlist_keeps_owner_support_holes_and_zero_span():
    from gr00t.rl.auto_open.gap_sequence_screen import linear_yaw_shortlist,_yaw_brackets
    axis=torch.arange(180.,271.,15.,dtype=torch.float64)
    support=torch.ones(3,4,len(axis),dtype=torch.bool)
    support[0,:,3]=False
    support[1,:,0]=False
    support[2,0]=False;support[2,0,2]=True
    field=dict(yaw_feasible=support,yaw_deg=axis,angles_deg=torch.tensor(
        [[0.,10.,20.,30.],[5.,15.,25.,30.],[30.,30.,30.,30.]],dtype=torch.float64),
        angle_lengths=torch.tensor([4,4,1]),yaw_direction=torch.tensor([-1.,1.,1.]))
    owner,rank,yaw,change,span,eligible,k=linear_yaw_shortlist(field)
    assert set(owner.tolist())=={0,1,2}
    assert (change*field['yaw_direction'][owner]>=0).all()
    lo,hi,weight=_yaw_brackets(yaw,axis[0],axis[1]-axis[0],len(axis))
    time=torch.arange(4)[None]
    required=time<field['angle_lengths'][owner,None]
    lower=support[owner[:,None],time,lo];upper=support[owner[:,None],time,hi]
    assert ((lower&((weight<=1e-7)|upper))|~required).all()
    assert (change[owner==2]==0).all()
    assert (eligible.sum(-1)<=32).all()
    assert torch.equal(owner.bincount(minlength=3),eligible.sum(-1))


def test_search_continues_pitches_only_until_a_qualified_target_is_found(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_precheck as module
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    n=3;p=torch.zeros(n,3);q=torch.tensor([[1.,0.,0.,0.]]).expand(n,-1)
    geometry=dict(handle_center_local=p,handle_axis_local=p,handle_free_axis_local=p,
        handle_radius=torch.ones(n)*.01,handle_half_length=torch.ones(n)*.1,door_normal=p)
    planner=NS(gpu_stage_constants={'quat':q[:,None].expand(-1,2,-1),'geometry':geometry},
        arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-3.,3.]]*6),
        joint_grasp_lever=None,_record_stats=lambda *a,**kw:None)
    fsm=NS(grasp_path=NS(capacity=4),handle_body_idx=0,panel_body_idx=1,
        q_open=torch.ones(n)*-1,q_closed=torch.zeros(n),env=NS(dt=.02))
    bodies=torch.zeros(n,2,13);bodies[:,:,3]=1
    state={'door_body_state_w':bodies}
    seen=[]
    def propose(state,rr,*args,**kwargs):
        seen.append(rr.tolist())
        n=len(rr)
        valid=torch.tensor([True,False]) if len(seen)==1 else torch.ones(n,dtype=torch.bool)
        return JointGraspPlan(p[:n,None].expand(-1,4,-1),q[:n,None].expand(-1,4,-1),
            torch.zeros(n,4),torch.full((n,),2),valid,{'attempted_routes':valid.long()})
    monkeypatch.setattr(module,'plan_joint_grasp',propose)
    result=module._search_grasp(planner,fsm,state,torch.tensor([2,0]),None,None)
    assert seen==[[2,0],[0]]
    assert result['plan'].valid.tolist()==[True,True]
    assert result['valid'].tolist()==[[True,False],[False,True]]
