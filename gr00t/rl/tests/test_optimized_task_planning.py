"""Proxy containment, sparse batching and single-attempt full-admission contracts."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('bank_width,length_values,last_values',[
    (8,[7,4,8],[-.008,-.04,0.]),
    (4,[3,2,4],[-.04,-.008,0.]),
])
def test_grasp_closure_tail_preserves_prefix_and_reaches_goal_at_bank_end(
        device,bank_width,length_values,last_values):
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    capacity=8
    rows=torch.tensor([4,1,3],device=device)
    lengths=torch.tensor(length_values,device=device)
    last=torch.tensor(last_values,device=device)
    fsm=NS(grasp_path=NS(capacity=capacity),dt=.02,q_closed=torch.zeros(5,device=device))
    positions=torch.arange(3*bank_width*3,device=device,dtype=torch.float32).reshape(3,bank_width,3)
    orientations=torch.zeros(3,bank_width,4,device=device);orientations[...,0]=1
    apertures=last[:,None].expand(-1,bank_width).clone()
    before=[x.clone() for x in (positions,orientations,apertures,lengths)]
    p,q,a,ll=GPUStagePlanningMixin._close_to_goal(
        None,fsm,rows,positions,orientations,apertures,lengths)
    step=GRIPPER_COMMAND_MAX_SPEED_RAD_S*fsm.dt
    torch.testing.assert_close(ll,lengths+((-last).clamp_min(0)/step).ceil().long())
    for owner in range(len(rows)):
        old_length=int(lengths[owner]);new_length=int(ll[owner])
        for result,original in zip((p,q,a),before[:3]):
            torch.testing.assert_close(result[owner,:old_length],original[owner,:old_length])
        torch.testing.assert_close(a[owner,new_length-1:],torch.zeros_like(a[owner,new_length-1:]))
        delta=a[owner,old_length-1:new_length].diff()
        assert (delta>=0).all() and (delta<=step+1e-7).all()
        torch.testing.assert_close(p[owner,old_length-1:],
            before[0][owner,old_length-1].expand(capacity-old_length+1,3))
        torch.testing.assert_close(q[owner,old_length-1:],
            before[1][owner,old_length-1].expand(capacity-old_length+1,4))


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
    monkeypatch.setattr(module,'validate_pose_path',lambda p,q,lengths,*a,**k:
        (torch.ones(len(p),device=p.device,dtype=torch.bool),{}))
    n=3;dtype=torch.float64
    root=torch.zeros(n,13,dtype=dtype);root[:,3]=1
    root[:,:3]=torch.tensor([[0.,0.,.4],[5.,-2.,.6],[-3.,1.,.8]])
    start=root[:,:3]+root.new_tensor([.3,0.,.2]);end=start+root.new_tensor([.1,.04,-.02])
    q=root.new_tensor([1.,0.,0.,0.]).expand(n,-1)
    local=dict(ee_pos=start,ee_orn=q,arm_joint_positions=root.new_zeros(n,6),root_states=root,
        panel_normal=root.new_tensor([1.,0.,0.]).expand(n,-1),panel_tangent=root.new_tensor([0.,1.,0.]).expand(n,-1))
    class Geometry:
        def __init__(self,rows):
            self.rows=rows
            body=root.new_zeros(n,1,13);body[:,:,3]=1
            self.scene=NS(body=body)
            # Distinct hand extents catch lost/repeated owner selection.
            vertices=root.new_tensor([[[-.08,-.02,0.],[.08,.02,.04]]]).expand(n,-1,-1)
            self.vertices=(vertices*(torch.arange(n,dtype=dtype)+1)[:,None,None])[rows,None]
        def select(self,owner):return Geometry(self.rows[owner])
        def clearance(self,p,q,maximum_distance):return p.new_full(p.shape[:2],maximum_distance)
    geometry=Geometry(torch.arange(n));limits=root.new_tensor([[-3.,3.]]*6)
    selected=torch.tensor([2,0,2]);sub={k:v[selected]for k,v in local.items()}
    batched=insertion_templates(sub,end[selected],q[selected],limits,geometry.select(selected))
    assert batched[0].shape==(3,36,33,3)
    for i,owner in enumerate(selected):
        single=insertion_templates({k:v[owner:owner+1]for k,v in local.items()},end[owner:owner+1],q[owner:owner+1],limits,geometry.select(owner[None]))
        for key in range(4):torch.testing.assert_close(batched[key][i:i+1],single[key])
    for i,owner in enumerate(selected):
        torch.testing.assert_close(batched[0][i,:,0],start[owner].expand(36,-1))
        torch.testing.assert_close(batched[0][i,:,-1],end[owner].expand(36,-1))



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


def test_task_route_scores_panel_handle_and_frame_from_exact_triangles():
    """Insertion scoring visits every door slot's triangles; no AABB bounds."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from types import SimpleNamespace
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.auto_open.task_route_geometry import insertion_search_geometry
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/World/envs/env_0/door')
    for name in ('panel', 'handle', 'latch'):
        body = UsdGeom.Xform.Define(stage, str(root.GetPath())+'/'+name)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    # One enabled mesh per slot: rigid panel, rigid handle, static frame.
    for name, x in (('panel/solid', .5), ('handle/solid', .8), ('fixture', 1.1)):
        cube = UsdGeom.Mesh.Define(stage, str(root.GetPath())+'/'+name)
        cube.CreatePointsAttr([(-.02,-.02,-.02),(.02,-.02,-.02),(.02,.02,-.02),(-.02,.02,-.02),
                               (-.02,-.02,.02),(.02,-.02,.02),(.02,.02,.02),(-.02,.02,.02)])
        cube.CreateFaceVertexCountsAttr([4]*6)
        cube.CreateFaceVertexIndicesAttr([0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0])
        cube.AddTranslateOp().Set(Gf.Vec3d(x, 0., .5))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    env = SimpleNamespace(num_envs=1, device='cpu', sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
        door=SimpleNamespace(body_names_for_env=lambda row: ['panel','handle','latch']))
    controllers = [SimpleNamespace(robot_side=1, handle_collider_path='', panel_body_idx=0)]
    pose = torch.zeros(1, 3, 7, dtype=torch.float64); pose[...,3] = 1.
    scene = GraspScene(env, controllers, {'door_body_state_w': pose}, include_handle=True)
    assert not scene.box_groups
    # A small box hand: 8 corners, one convex part, authored carrier topology.
    signs = torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)],
                         dtype=torch.float64)
    hand = signs*.01
    original = SimpleNamespace(original_parts=tuple(hand[None].clone() for _ in range(49)),
        rows=torch.zeros(1, dtype=torch.long), depth_local=torch.zeros(1,3,dtype=torch.float64))
    from gr00t.rl.auto_open.task_route_geometry import reduced_hand_geometry
    reduced = reduced_hand_geometry(original)
    endq = torch.tensor([[1.,0.,0.,0.]], dtype=torch.float64)
    geometry = insertion_search_geometry(reduced, scene, endq, panel_index=0)
    # Every populated slot feeds the exact-triangle scoring pass, frame included.
    populated = sorted(i for i,g in scene.mesh_groups if g.geometries)
    assert sorted(i for i,g in geometry.obstacles.mesh_groups) == populated
    assert scene.static_body_index in populated
    # AABB-era attributes must not survive anywhere on the scoring geometry.
    for dead in ('oc','oa','oh','exact'):
        assert not hasattr(geometry, dead), dead
    q = endq.expand(1,1,4)
    def score(x):
        p = torch.tensor([[[x,0.,.5]]], dtype=torch.float64)
        return geometry.clearance(p, q, .0031)[0,0].item()
    # Far from every obstacle: the capped maximum distance.
    assert score(-1.) == .0031
    # Touching each obstacle's surface (half-extent .02 + hand .01 + 3mm margin)
    # must fail: panel x=.5, handle x=.8, static frame x=1.1. Deep interior is
    # not a surface contact for the triangle query, so probe the boundary band.
    for x in (.5, .8, 1.1):
        assert score(x + .031) == float('-inf'), x
        assert score(x + .05) == .0031, x


def test_task_route_scores_analytic_door_colliders():
    """Assets whose panel/handle/frame are analytic still veto the scoring pass."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from types import SimpleNamespace
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.auto_open.task_route_geometry import (insertion_search_geometry,
        reduced_hand_geometry)
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/World/envs/env_0/door')
    for name in ('panel', 'handle', 'latch'):
        body = UsdGeom.Xform.Define(stage, str(root.GetPath())+'/'+name)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    # No CAD mesh at all: the panel is a Cube, the handle a Capsule and the
    # static frame a Cube, exactly as the analytic-only assets author them.
    panel = UsdGeom.Cube.Define(stage, str(root.GetPath())+'/panel/solid')
    panel.CreateSizeAttr(.04)
    panel.AddTranslateOp().Set(Gf.Vec3d(.5, 0., .5))
    UsdPhysics.CollisionAPI.Apply(panel.GetPrim()).CreateCollisionEnabledAttr(True)
    handle = UsdGeom.Capsule.Define(stage, str(root.GetPath())+'/handle/solid')
    handle.CreateRadiusAttr(.02); handle.CreateHeightAttr(.0); handle.CreateAxisAttr('Z')
    handle.AddTranslateOp().Set(Gf.Vec3d(.8, 0., .5))
    UsdPhysics.CollisionAPI.Apply(handle.GetPrim()).CreateCollisionEnabledAttr(True)
    frame = UsdGeom.Cube.Define(stage, str(root.GetPath())+'/fixture')
    frame.CreateSizeAttr(.04)
    frame.AddTranslateOp().Set(Gf.Vec3d(1.1, 0., .5))
    UsdPhysics.CollisionAPI.Apply(frame.GetPrim()).CreateCollisionEnabledAttr(True)
    env = SimpleNamespace(num_envs=1, device='cpu', sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
        door=SimpleNamespace(body_names_for_env=lambda row: ['panel','handle','latch']))
    controllers = [SimpleNamespace(robot_side=1, handle_collider_path='', panel_body_idx=0)]
    pose = torch.zeros(1, 3, 7, dtype=torch.float64); pose[...,3] = 1.
    scene = GraspScene(env, controllers, {'door_body_state_w': pose}, include_handle=True)
    assert not any(group.geometries for _,group in scene.mesh_groups)
    assert sorted(i for i,_,_,_ in scene.box_groups) == [0, 1, scene.static_body_index]
    signs = torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)],
                         dtype=torch.float64)
    hand = signs*.01
    original = SimpleNamespace(original_parts=tuple(hand[None].clone() for _ in range(49)),
        rows=torch.zeros(1, dtype=torch.long), depth_local=torch.zeros(1,3,dtype=torch.float64))
    endq = torch.tensor([[1.,0.,0.,0.]], dtype=torch.float64)
    geometry = insertion_search_geometry(reduced_hand_geometry(original), scene, endq, panel_index=0)
    # Every analytic slot reaches the scoring walk, static frame included.
    assert not geometry.obstacles.mesh_groups
    assert sorted(i for i,_,_,_ in geometry.obstacles.box_groups) == [0, 1, scene.static_body_index]
    q = endq.expand(1,1,4)
    def score(x):
        p = torch.tensor([[[x,0.,.5]]], dtype=torch.float64)
        return geometry.clearance(p, q, .0031)[0,0].item()
    assert score(-1.) == .0031
    # Analytic SAT is solid, so both the boundary band and the interior veto.
    for x in (.5, .8, 1.1):
        assert score(x + .031) == float('-inf'), x
        assert score(x) == float('-inf'), x
        assert score(x + .05) == .0031, x
