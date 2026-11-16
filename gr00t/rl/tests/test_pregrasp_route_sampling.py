"""Bounded pregrasp sampling is frame-equivariant and keeps collision gates."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.robot_control.ee_pose_nodes import sample_pose_nodes
from gr00t.rl.tests.test_auto_open_pregrasp_routes import jaw_scene
from gr00t.rl.robot_control import ee_planning, pose_planning


@pytest.mark.parametrize('inverse_probe', [False, True])
def test_pregrasp_edges_check_exact_published_reference_samples(monkeypatch, inverse_probe):
    from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU
    start=torch.tensor([[1234.123456789,-987.123456789,.51]],dtype=torch.float64)
    end=start+start.new_tensor([[.091,.013,-.017]])
    q0=start.new_tensor([[1.00000001,0.,0.,0.]])
    q1=start.new_tensor([[.9800665778412416,0.,.19866933079506122,0.]])
    points=torch.stack((start,end),1);quats=torch.stack((q0,q1),1)
    publisher=SimpleNamespace(max_samples=513)
    expected_p,expected_q,lengths,overflow=PullEntryGPU._sample(
        publisher,points,quats,torch.tensor([2]))
    assert not overflow.any()
    checked=[]
    def inverse(p,q,lengths,*args,checked_mask=None,**kwargs):
        count=int(lengths[0])
        assert torch.equal(p[:,:count],expected_p[:,:count])
        assert torch.equal(q[:,:count],expected_q[:,:count])
        checked.append(count)
        return torch.ones(len(p),dtype=torch.bool),{}
    monkeypatch.setattr(pose_planning,'validate_pose_path',inverse)
    scene=SimpleNamespace(gripper_clearance=lambda geometry,p,*args,**kw:
                          p.new_full(p.shape[:-1],.0061))
    state=dict(ee_pos=start,ee_orn=q0,root_states=start.new_zeros(1,13),
               arm_joint_positions=start.new_zeros(1,6))
    accepted=ee_planning.check_edges(state,start,q0,end,q1,None,scene,scene,
        translation_step_m=.002,rotation_step_rad=.025,normalized_linear=True,
        max_samples=513,inverse_probe=inverse_probe)
    assert accepted.all() and checked


@pytest.mark.parametrize("clearance_m", [.006, .012])
def test_lazy_roadmap_routes_around_obstacle_with_bounded_edge_queries(monkeypatch, clearance_m):
    monkeypatch.setattr(pose_planning, 'solve_pose_grid', lambda p,*a,**kw: SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p.new_zeros(*p.shape[:-1],6)))
    monkeypatch.setattr(pose_planning,'validate_pose_path',lambda p,*a,**kw:
                        (torch.ones(len(p),dtype=torch.bool),{}))
    start=torch.tensor([[0.,0.,.5]],dtype=torch.float64);end=start+start.new_tensor([.6,0.,0.])
    q=start.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=start,ee_orn=q,root_states=start.new_zeros(1,13),
               arm_joint_positions=start.new_zeros(1,6))
    def sample(local,target,target_q,limits):
        t,z=torch.meshgrid(torch.linspace(0,1,16,dtype=start.dtype),
                           start.new_tensor([0.,.1,.15,.2]),indexing='ij')
        p=start[:,None]+t.flatten()[None,:,None]*(target-start)[:,None]
        p[:,:,2]+=z.flatten()[None]
        return p,target_q[:,None].expand(-1,64,-1)
    queries=[];real=ee_planning.check_edges
    def checked(*args,**kwargs):
        queries.append((kwargs.get('screen_only',False),len(args[1])));return real(*args,**kwargs)
    monkeypatch.setattr(ee_planning,'check_edges',checked)
    scene=jaw_scene()
    real_query=type(scene).gripper_clearance
    def query(self, geometry, *args, maximum_distance_m, **kwargs):
        assert maximum_distance_m == pytest.approx(clearance_m+.0001)
        return real_query(self, geometry, *args, maximum_distance_m=maximum_distance_m, **kwargs)
    monkeypatch.setattr(type(scene), 'gripper_clearance', query)
    nodes,quats,lengths,found=ee_planning.plan_ee_path(
        state,end,q,start.new_tensor([[-3.,3.]]*6),scene,scene,node_sampler=sample, node_refiner=None,clearance_m=clearance_m)
    assert found.item()
    assert sum(count for screen,count in queries if not screen)<=257
    assert sum(count for screen,count in queries if screen)<=1024
    torch.testing.assert_close(nodes[:,0],start)
    torch.testing.assert_close(nodes[:,lengths.item()-1],end)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU inverse')
def test_joint_corridor_sampling_preserves_rigid_frame_and_input_state():
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    from gr00t.rl.auto_open.stance_table.build import joint_limits
    device='cuda';dtype=torch.float64
    roots=torch.tensor([[0.,0.,.52,1.,0.,0.,0.]],device=device,dtype=dtype)
    joints=torch.tensor([[-1.5,1.4,-.8,-.5,0.,0.]],device=device,dtype=dtype)
    goal=joints+joints.new_tensor([[.2,-.15,-.1,.1,.2,-.3]])
    ep,er,_=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],goal)
    eq=_matrix_to_quaternion_wxyz(er)
    state=dict(root_states=roots,arm_joint_positions=joints)
    before={k:v.clone() for k,v in state.items()}
    p,q=sample_pose_nodes(state,ep,eq,joint_limits())
    assert p.shape==(1,128,3) and q.shape==(1,128,4)
    turn=roots.new_tensor([[.7071067811865476,0.,0.,.7071067811865476]])
    delta=roots.new_tensor([[1.3,-2.1,.17]])
    moved=roots.clone();moved[:,:3]=_quat_rotate(turn,roots[:,:3])+delta
    moved[:,3:7]=_quat_multiply(turn,roots[:,3:7])
    pp,qq=sample_pose_nodes(dict(root_states=moved,arm_joint_positions=joints),
        _quat_rotate(turn,ep)+delta,_quat_multiply(turn,eq),joint_limits())
    torch.testing.assert_close(pp,_quat_rotate(turn[:,None],p)+delta[:,None],atol=1e-6,rtol=1e-6)
    assert ((qq*_quat_multiply(turn[:,None],q)).sum(-1).abs()>1-1e-6).all()
    for k,v in before.items():torch.testing.assert_close(state[k],v,atol=0,rtol=0)


@pytest.mark.parametrize("bad_x", [.05, .038])
def test_sparse_inverse_probe_keeps_dense_acceptance_gate(monkeypatch, bad_x):
    scene = jaw_scene()
    start = torch.tensor([[0., 1., .5]], dtype=torch.float64)
    end = start + start.new_tensor([.1, 0., 0.])
    q = start.new_tensor([[1., 0., 0., 0.]])
    state = dict(ee_pos=start, ee_orn=q, root_states=start.new_zeros(1,13),
                 arm_joint_positions=start.new_zeros(1,6))
    queried = []
    queried_x = []
    def reachable(p, q, lengths, *args, checked_mask=None, **kwargs):
        active = torch.arange(p.shape[1])[None] < lengths[:,None]
        query = active if checked_mask is None else active & checked_mask
        queried.append(int(query.sum()))
        queried_x.extend(p[...,0][query].tolist())
        bad = (p[...,0]-bad_x).abs() < .0005
        return ~(query & bad).any(-1), {}
    monkeypatch.setattr(pose_planning, 'validate_pose_path', reachable)
    options = dict(translation_step_m=.002, rotation_step_rad=.025,
                   normalized_linear=True, max_samples=513)
    assert not ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                      inverse_probe=True,**options).item()
    if bad_x == .05:
        assert sum(queried) < 51
    else:
        assert len(queried) >= 2
    assert not ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                      inverse_probe=False,**options).item()
    queried_x.clear()
    assert not ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
        inverse_probe=True,known_endpoints=torch.ones(1,2,dtype=torch.bool),**options).item()
    assert all(abs(x-.1)>1e-9 for x in queried_x)


def test_roadmap_validates_connections_in_execution_direction(monkeypatch):
    monkeypatch.setattr(pose_planning, 'solve_pose_grid', lambda p,*a,**kw: SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p.new_zeros(*p.shape[:-1],6)))
    start=torch.tensor([[0.,1.,.5]],dtype=torch.float64)
    end=start+start.new_tensor([1.,0.,0.]);q=start.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=start,ee_orn=q,root_states=start.new_zeros(1,13),
               arm_joint_positions=start.new_zeros(1,6))
    def sample(*args):
        p=start[:,None].expand(-1,8,-1).clone()
        p[:,:,0]=start.new_tensor([.7,.3,2.,2.1,2.2,2.3,2.4,2.5])
        return p,q[:,None].expand(-1,8,-1)
    screened_pairs=[]
    def directional_gate(state,p0,q0,p1,q1,*args,**kwargs):
        if kwargs.get('screen_only'):
            screened_pairs.extend(zip(p0[:,0].tolist(),p1[:,0].tolist()))
        delta=p1[:,0]-p0[:,0]
        valid=(delta>0)&(delta<=.5)
        return valid
    monkeypatch.setattr(ee_planning,'check_edges',directional_gate)
    scene=jaw_scene()
    p,_,length,found=ee_planning.plan_ee_path(
        state,end,q,start.new_tensor([[-3.,3.]]*6),scene,scene,node_sampler=sample, node_refiner=None)
    assert found.item()
    assert len(screened_pairs)==len(set(screened_pairs))
    torch.testing.assert_close(p[0,:length.item(),0],start.new_tensor([0.,.3,.7,1.]))


def test_roadmap_can_join_verified_frontiers_beyond_near_neighbours(monkeypatch):
    monkeypatch.setattr(pose_planning, 'solve_pose_grid', lambda p,*a,**kw: SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p.new_zeros(*p.shape[:-1],6)))
    start=torch.tensor([[0.,1.,.5]],dtype=torch.float64)
    end=start+start.new_tensor([.2,0.,0.]);q=start.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=start,ee_orn=q,root_states=start.new_zeros(1,13),
               arm_joint_positions=start.new_zeros(1,6))
    def sample(*args):
        p=start[:,None].expand(-1,20,-1).clone()
        p[:,:,0]=torch.cat((torch.linspace(.02,.04,10,dtype=start.dtype),
                            torch.linspace(.16,.18,10,dtype=start.dtype)))
        return p,q[:,None].expand(-1,20,-1)
    queries=[]
    def gate(state,p0,q0,p1,q1,*args,**kwargs):
        queries.append((kwargs.get('screen_only',False),len(p0)));delta=p1[:,0]-p0[:,0]
        bridge=((p0[:,0]-.04).abs()<1e-8)&((p1[:,0]-.16).abs()<1e-8)
        valid=((delta>0)&(delta<=.04000001))|bridge
        return valid
    monkeypatch.setattr(ee_planning,'check_edges',gate)
    scene=jaw_scene()
    p,_,length,found=ee_planning.plan_ee_path(
        state,end,q,start.new_tensor([[-3.,3.]]*6),scene,scene,node_sampler=sample, node_refiner=None)
    assert found.item()
    actual=p[0,:length.item(),0]
    assert ((actual-.04).abs()<1e-8).any() and ((actual-.16).abs()<1e-8).any()
    assert sum(count for screen,count in queries if not screen)<=257
    assert sum(count for screen,count in queries if screen)<=1024


def test_geometry_screen_does_not_run_ik_or_accept_unchecked_references(monkeypatch):
    start=torch.tensor([[0.,0.,.5]],dtype=torch.float64)
    end=start+start.new_tensor([[.1,0.,0.]])
    q=start.new_tensor([[1.,0.,0.,0.]])
    # This connection is in transit, without an inherited start allowance.
    state=dict(ee_pos=start+start.new_tensor([[0.,0.,1.]]),ee_orn=q,
               root_states=start.new_zeros(1,13),arm_joint_positions=start.new_zeros(1,6))
    requests=[];references=[]
    def inverse(p,q,lengths,*args,checked_mask=None,**kwargs):
        query=checked_mask.clone()
        requests.append(query);references.append((p.clone(),q.clone()))
        bad=(p[...,0]-.048).abs()<1e-12
        return ~(query & bad).any(-1),{}
    monkeypatch.setattr(pose_planning,'validate_pose_path',inverse)
    scene=SimpleNamespace(supports_query_mask=True,gripper_clearance=lambda geometry,p,*a,**kw:
                          p.new_full(p.shape[:-1],.0061))
    options=dict(translation_step_m=.002,rotation_step_rad=.025,normalized_linear=True,
                 max_samples=513,inverse_probe=True,known_endpoints=torch.ones(1,2,dtype=torch.bool))
    screened=ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                           screen_only=True,**options)
    assert screened.item()
    assert not requests
    accepted=ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                     **options)
    assert not accepted.item()
    queried=torch.stack(requests).sum(0)
    assert (queried<=1).all()
    assert queried[0,24] == 1
    for p0,q0 in references[1:]:
        assert torch.equal(p0,references[0][0])
        assert torch.equal(q0,references[0][1])


@pytest.mark.parametrize('colliding', [False,True])
def test_sparse_collision_screen_preserves_inherited_escape(monkeypatch,colliding):
    start=torch.tensor([[0.,0.,.5]],dtype=torch.float64)
    end=start+start.new_tensor([[.1,0.,0.]])
    q=start.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=start,ee_orn=q,root_states=start.new_zeros(1,13),
               arm_joint_positions=start.new_zeros(1,6))
    monkeypatch.setattr(pose_planning,'validate_pose_path',lambda p,*a,**kw:
                        (torch.ones(len(p),dtype=torch.bool),{}))
    counts=[]
    def clearance(geometry,p,*args,query_mask=None,**kwargs):
        counts.append(int(query_mask.sum()))
        gap=-.004+.010*(p[...,0]/.03).clamp(0,1)
        if colliding:
            gap=torch.where((p[...,0]-.024).abs()<1e-12,-torch.ones_like(gap),gap)
        return gap
    scene=SimpleNamespace(supports_query_mask=True,gripper_clearance=clearance)
    options=dict(translation_step_m=.002,rotation_step_rad=.025,normalized_linear=True,
                 max_samples=513,inverse_probe=True)
    screened=ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                           screen_only=True,**options)
    assert screened.item()
    accepted=ee_planning.check_edges(state,start,q,end,q,None,scene,scene,
                                     **options)
    assert accepted.item() == (not colliding)
    assert counts == [5,51]


@pytest.mark.parametrize('rejection', ['position', 'orientation', 'limits'])
def test_residual_refinement_preserves_endpoints_and_requires_same_seed_acceptance(monkeypatch,rejection):
    from dataclasses import fields
    from gr00t.rl.robot_control.ee_pose_nodes import refine_pose_nodes
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import (
        BatchedSteadyEeInverseResult, _matrix_to_quaternion_wxyz,
    )
    roots=torch.zeros(2,13,dtype=torch.float64);roots[:,2]=.52;roots[:,3]=1;roots[1,0]=5
    initial=roots.new_tensor([[-1.2,.6,-.8,-.4,.2,.3],[-1.,.7,-.7,-.5,.1,.2]])
    candidate=initial[:,None].expand(-1,5,-1).clone();candidate[:,:,1]+=.03
    body=roots[:,None].expand(-1,5,-1).reshape(-1,13)
    pos,rotation,_=b2z1_gripper_pose_and_jacobian(
        body[:,:3],body[:,[4,5,6,3]],candidate.reshape(-1,6))
    pos=pos.reshape(2,5,3);quat=_matrix_to_quaternion_wxyz(rotation).reshape(2,5,4)
    pos[:,[0,2,4],0]+=.001;pos[:,3,0]+=.2
    pe=torch.zeros_like(pos);pe[:,[0,2,4],0]=.001;pe[:,3,0]=.2
    qe=torch.zeros_like(pos);qe[:,[0,2,4],0]=.0002
    inverse=BatchedSteadyEeInverseResult(pos.clone(),quat.clone(),candidate.clone(),
        candidate.clone(),pe,qe,torch.zeros(2,5,dtype=torch.bool))
    snapshots={field.name:getattr(inverse,field.name).clone() for field in fields(inverse)}
    limits=roots.new_tensor([[-3.,3.]]*6)
    def solve(p,q,*,base_position_world,base_orientation_world_xyzw,
              initial_arm_joint_positions,joint_limits):
        assert len(p)==2
        torch.testing.assert_close(base_position_world,roots[:,:3],rtol=0,atol=0)
        torch.testing.assert_close(initial_arm_joint_positions,initial,rtol=0,atol=0)
        joints=candidate[:,2].clone();err=torch.zeros_like(p);rot=torch.zeros_like(p)
        if rejection=='position':err[1,0]=.1
        elif rejection=='orientation':rot[1,0]=.01
        else:joints[1,0]=3.1
        return BatchedSteadyEeInverseResult(p.clone(),q.clone(),joints,joints.clone(),
            err,rot,torch.tensor([True,False]))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    pp,qq,refined=refine_pose_nodes(
        dict(root_states=roots,arm_joint_positions=initial),pos,quat,inverse,limits)
    # One intermediate is accepted; the other must stay rejected after rechecking.
    assert not torch.equal(pp[0,2],pos[0,2])
    torch.testing.assert_close(pp[1],pos[1],atol=0,rtol=0)
    torch.testing.assert_close(pp[0,[0,1,3,4]],pos[0,[0,1,3,4]],atol=0,rtol=0)
    torch.testing.assert_close(qq[:,[0,4]],quat[:,[0,4]],atol=0,rtol=0)
    assert (pp-pos).norm(dim=-1).max()<=.03
    assert refined.position_error[0,2].norm()==0
    assert refined.orientation_error[1,2].norm()>1e-4
    for field in fields(inverse):
        torch.testing.assert_close(getattr(inverse,field.name),snapshots[field.name],atol=0,rtol=0)
