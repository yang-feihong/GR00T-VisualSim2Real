"""Insertion templates must pass IK and collision on their published samples."""
import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open import insertion_templates as module
from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def inputs(device, count=2):
    p=torch.zeros(count,3,device=device,dtype=torch.float64)
    p[:,0]=torch.arange(count,device=device)*2
    p[:,2]=1
    q=p.new_tensor([1.,0.,0.,0.]).expand(count,-1)
    roots=p.new_zeros(count,13);roots[:,3]=1;roots[:,:3]=p
    local=dict(ee_pos=p,ee_orn=q,root_states=roots,arm_joint_positions=p.new_zeros(count,6),
        panel_normal=p.new_tensor([1.,0.,0.]).expand(count,-1),
        panel_tangent=p.new_tensor([0.,1.,0.]).expand(count,-1))
    return local,p+p.new_tensor([.02,0,0]),q,p.new_tensor([[-3.,3.]]*6)


class ReferenceGeometry:
    def __init__(self, p, rows=None, body=None):
        self.rows = torch.arange(len(p), device=p.device) if rows is None else rows
        self.scene = SimpleNamespace(body=body)
        if body is None:
            self.scene.body = p.new_zeros(len(p), 1, 13)
            self.scene.body[:, 0, 3] = 1
        self.vertices = p.new_tensor([[-.08, -.03, -.02], [.08, .03, .02]])[None, None].expand(len(p), -1, -1, -1)

    def select(self, owners):
        result = ReferenceGeometry(self.vertices[owners, 0, 0], self.rows[owners], self.scene.body)
        result.vertices = self.vertices[owners]
        return result

    def clearance(self, p, q, maximum):
        return p.new_full(p.shape[:2], maximum)


@pytest.mark.parametrize('device',DEVICES)
def test_reference_family_preserves_knots_and_batches_all_ik_survivors(monkeypatch,device):
    local,end,q,limits=inputs(device)
    calls=[]
    def check(p,q,lengths,roots,joints,limits,**kw):
        calls.append((p.clone(),roots.clone(),kw))
        result=torch.ones(len(p),device=device,dtype=torch.bool)
        result[:2]=False
        return result,{}
    monkeypatch.setattr(module,'validate_pose_path',check)
    p,qq,order,valid=module.insertion_templates(local,end,q,limits,ReferenceGeometry(end))
    assert len(calls)==1 and calls[0][0].shape==(72,33,3)
    torch.testing.assert_close(calls[0][1],local['root_states'].repeat(36,1))
    assert calls[0][2]['start_residual_fade_m']==.05
    assert not valid[:,0].any() and valid[:,1:].all()
    assert (order[:,0]!=0).all()
    torch.testing.assert_close(p[:,:,0],local['ee_pos'][:,None].expand(-1,36,-1))
    torch.testing.assert_close(p[:,:,-1],end[:,None].expand(-1,36,-1))
    torch.testing.assert_close(qq[:,:,0],local['ee_orn'][:,None].expand(-1,36,-1))
    torch.testing.assert_close(qq[:,:,-1],q[:,None].expand(-1,36,-1))
    torch.testing.assert_close(qq.norm(dim=-1),qq.new_ones(2,36,33))
    # The two entry legs are collinear, with no extra corner in the gap.
    torch.testing.assert_close(p[:,:,21],(p[:,:,10]+end[:,None])/2)
    # On this axis-aligned fixture the preparation point is outside the free
    # edge (+Y); changing yaw/timing alone cannot change its position.
    assert (p[:,:,10,1]>end[:,None,1]).all()
    preparations=p[:,:,10].reshape(2,3,2,3,2,3)
    torch.testing.assert_close(preparations,preparations[:,:,:,:1,:1].expand_as(preparations))


@pytest.mark.parametrize('device',DEVICES)
def test_reference_family_is_equivariant_under_world_yaw_and_translation(monkeypatch,device):
    from gr00t.rl.robot_control.insertion_math import quat_rotate
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    monkeypatch.setattr(module,'validate_pose_path',lambda p,q,*a,**k:
        (torch.ones(len(p),device=p.device,dtype=torch.bool),{}))
    local,end,q,limits=inputs(device)
    geometry=ReferenceGeometry(end)
    original=module.insertion_templates(local,end,q,limits,geometry)
    yaw=end.new_tensor([.9238795325,0.,0.,.3826834324]);yaw=yaw/yaw.norm()
    shift=end.new_tensor([3.,-7.,.2])
    moved={k:v.clone()for k,v in local.items()}
    moved['ee_pos']=quat_rotate(yaw,local['ee_pos'])+shift
    moved['ee_orn']=_quat_multiply(yaw,local['ee_orn'])
    moved['panel_normal']=quat_rotate(yaw,local['panel_normal'])
    moved['panel_tangent']=quat_rotate(yaw,local['panel_tangent'])
    moved['root_states'][:,:3]=quat_rotate(yaw,local['root_states'][:,:3])+shift
    moved['root_states'][:,3:7]=_quat_multiply(yaw,local['root_states'][:,3:7])
    geometry.scene.body[:,:,3:7]=yaw
    transformed=module.insertion_templates(moved,quat_rotate(yaw,end)+shift,_quat_multiply(yaw,q),limits,geometry)
    torch.testing.assert_close(transformed[0],quat_rotate(yaw,original[0])+shift)
    torch.testing.assert_close(transformed[1],_quat_multiply(yaw,original[1]))
    # Ties may change ordering at roundoff level; compare feasibility, not ranks.
    torch.testing.assert_close(transformed[3],original[3])


def test_candidate_generation_has_no_owner_template_or_sample_python_loop():
    tree=ast.parse(inspect.getsource(module.insertion_templates))
    assert not any(isinstance(node,(ast.For,ast.While,ast.ListComp))for node in ast.walk(tree))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('reject_all',[False,True])
def test_final_admission_batches_alternatives_and_publishes_exact_winner(monkeypatch,device,reject_all):
    local,end,q,limits=inputs(device)
    def scored(local,end,q,limits,g,**kw):
        p=local['ee_pos'][:,None,None].expand(-1,3,3,-1).clone()
        p[:,:,1,0]+=.01;p[:,:,2]=end[:,None]
        p[:,1,1,1]=.01;p[:,2,1,1]=.02
        return p,q[:,None,None].expand(-1,3,3,-1),torch.arange(3,device=device).expand(2,-1),torch.ones(2,3,device=device,dtype=torch.bool)
    monkeypatch.setattr(module,'insertion_templates',scored)
    calls=[]
    class Geometry:
        def __init__(self,owners=None):self.owners=owners
        def select(self,owners):return Geometry(owners)
        def clearance(self,p,q,maximum,query_mask=None):
            calls.append(('collision',p.clone(),self.owners.clone(),query_mask.clone()))
            # Template 1 fails only after sampling, between its endpoints.
            gap=p.new_full(p.shape[:2],maximum)
            bad=(p[...,1].amax(-1)>.005)&(p[...,1].amax(-1)<.015)
            gap[bad,1]=-torch.inf
            return gap
    geometry=Geometry()
    monkeypatch.setattr('gr00t.rl.auto_open.task_route_geometry.insertion_search_geometry',lambda *a:geometry)
    def check(p,q,lengths,roots,joints,limits,**kw):
        calls.append(('ik',p.clone(),roots.clone(),lengths.clone()))
        torch.testing.assert_close(p[:,0],roots[:,:3])
        assert kw['start_residual_fade_m']==.05
        # Template 0's intermediate IK fails; template 2 remains available.
        return (p[...,1].amax(-1)>.015)&(not reject_all),{}
    monkeypatch.setattr(module,'validate_pose_path',check)
    cache=SimpleNamespace(max_samples=64)
    cache._sample=lambda *a:PullEntryGPU._sample(cache,*a)
    result,selected,valid=module.best_scored_insertion_path(cache,local,end,q,limits,
        geometry,None,.02,1)
    assert len(calls)==2
    assert calls[0][1].shape[0]==6 and calls[1][1].shape[0]==4
    assert selected.tolist()==([-1,-1] if reject_all else [2,2])
    assert valid.tolist()==[not reject_all]*2
    if not reject_all:
        # Packed candidates are owner-major; the checked third path is emitted.
        torch.testing.assert_close(result['positions'],calls[0][1][torch.tensor([2,5],device=device)])
        last=(result['lengths']-1).long()
        torch.testing.assert_close(result['positions'][torch.arange(2,device=device),last],end.float().double())


def test_final_admission_has_no_owner_template_or_sample_python_loop():
    tree=ast.parse(inspect.getsource(module.best_scored_insertion_path))
    assert not any(isinstance(node,(ast.For,ast.While,ast.ListComp))for node in ast.walk(tree))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Production IK uses CUDA')
def test_seed37_reachable_endpoints_do_not_admit_its_infeasible_middle():
    from gr00t.rl.robot_control.pose_planning import validate_pose_path
    fixture=json.loads((Path(__file__).parent/'data/seed37_insertion_ik.json').read_text())
    def tensor(key):return torch.tensor(fixture[key],device='cuda',dtype=torch.float64)
    p,q=tensor('positions')[None],tensor('orientations')[None]
    roots,joints,limits=tensor('root')[None],tensor('joints')[None],tensor('limits')
    def check(p,q):
        return validate_pose_path(p,q,torch.tensor([p.shape[1]],device='cuda'),
            roots,joints,limits,start_residual_fade_m=.05)
    endpoint_ok,_=check(p[:,[0,-1]],q[:,[0,-1]])
    path_ok,details=check(p,q)
    assert endpoint_ok.all() and not path_ok.any()
    assert details['max_position_error_m'][0]>.04
    assert details['first_unreachable_sample'][0]>0


def _task_contact_geometry(obstacles=(0.,)):
    from gr00t.rl.auto_open.task_route_geometry import TaskRouteGeometry
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
    vertices=(signs*.005)[None,None]
    center=torch.zeros(1,len(obstacles),3,dtype=torch.float64)
    center[0,:,0]=torch.tensor(obstacles);center[:,:,2]=1
    axes=torch.eye(3,dtype=torch.float64)[None,None].expand(1,len(obstacles),-1,-1)
    body=torch.zeros(1,1,13,dtype=torch.float64);body[:,:,3]=1
    scene=SimpleNamespace(body=body,mesh_groups=[],box_groups=[(0,center,axes,torch.full_like(center,.001))])
    return TaskRouteGeometry(ConvexParts([vertices[0,0]]),vertices,scene,torch.tensor([0]),0)


@pytest.mark.parametrize('change',['none','recontact','new_pair','uncleared','too_slow'])
def test_task_hull_departure_inherits_only_initial_pairs_and_requires_exit(change):
    geometry=_task_contact_geometry((0.,.04) if change=='new_pair' else (0.,))
    p=torch.zeros(1,6,3,dtype=torch.float64);p[:,:,2]=1
    p[0,:,0]=torch.tensor([.005,.006,.025,.04,.06,.08])
    q=p.new_tensor([1.,0.,0.,0.])[None,None].expand(1,6,4)
    if change=='recontact':p[0,4,0]=.005
    if change=='uncleared':p[0,-1,0]=.005
    dt=1.1 if change=='too_slow' else .02
    # The old binary distance representation rejects this real contact start.
    assert not torch.isfinite(geometry.clearance(p,q,.0031)[0,0])
    assert geometry.contact_clear(p,q,torch.tensor([6]),dt).item()==(change=='none')


def test_insertion_templates_and_dense_admission_use_task_pair_departure(monkeypatch):
    local,end,q,limits=inputs('cpu',count=1)
    geometry=_task_contact_geometry()
    monkeypatch.setattr(module,'validate_pose_path',lambda p,q,*a,**k:
        (torch.ones(len(p),dtype=torch.bool),{}))
    p,qq,order,valid=module.insertion_templates(local,end,q,limits,geometry)
    assert valid.any()
    monkeypatch.setattr('gr00t.rl.auto_open.task_route_geometry.insertion_search_geometry',lambda *a:geometry)
    cache=SimpleNamespace(max_samples=128)
    cache._sample=lambda *a:PullEntryGPU._sample(cache,*a)
    result,selected,accepted=module.best_scored_insertion_path(cache,local,end,q,limits,geometry,None,.02,0)
    assert accepted.item() and selected.item()>=0
