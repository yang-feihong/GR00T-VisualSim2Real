"""Exact selected-pose reconstruction, collision veto and execution clock regressions."""
from types import SimpleNamespace
import math
import torch
import pytest

from gr00t.rl.auto_open import pull_gap_precomputation as precompute
from gr00t.rl.auto_open.pull_pry_planning import certify_linear_arc


def fixture_geometry(n=2):
    corners=torch.tensor([[x,y,z]for x in(-.04,.04)for y in(-.04,.04)for z in(-.04,.04)],dtype=torch.float64)
    return SimpleNamespace(original_parts=(corners[None].expand(n,-1,-1),),mesh_spec=None,centers=torch.zeros(n,1,3,dtype=torch.float64),
        axes=torch.eye(3,dtype=torch.float64)[None,None].expand(n,1,3,3),
        halves=torch.full((n,1,3),.04,dtype=torch.float64),
        depth_local=torch.tensor([1.,0.,0.],dtype=torch.float64).expand(n,-1))


@pytest.mark.parametrize('end_deg',[30.,60.])
def test_exact_reconstruction_uses_selected_line_and_mirrored_panel_normal(monkeypatch,end_deg):
    g=fixture_geometry();zero=torch.zeros(2,3,dtype=torch.float64)
    tip=torch.zeros(2,3,dtype=torch.float64)
    monkeypatch.setattr(precompute,'closed_geometry',lambda *a:(g,tip))
    cache=SimpleNamespace(hinge_world=zero,panel_center=zero-torch.tensor([[.02,0.,0.]],dtype=torch.float64),door_normal=torch.tensor([[1.,0.,0.]],dtype=torch.float64).expand(2,-1),
        tangent=torch.tensor([[0.,1.,0.],[0.,-1.,0.]],dtype=torch.float64),
        panel_width=torch.ones(2,dtype=torch.float64),panel_half_thickness=torch.full((2,),.02,dtype=torch.float64))
    field=dict(angles_deg=torch.tensor([[7.,30.],[7.,30.]],dtype=torch.float64),
        yaw_direction=torch.tensor([1.,-1.],dtype=torch.float64),
        start_hinge_angle=torch.full((2,),math.radians(7),dtype=torch.float64),
        insertion_m=torch.full((2,),.02,dtype=torch.float64),height_m=torch.full((2,),1.05,dtype=torch.float64))
    sequence=dict(yaw_deg=torch.tensor([[-120.],[-60.]],dtype=torch.float64),
        slope_deg_per_door_deg=torch.tensor([2.,-2.],dtype=torch.float64),valid=torch.ones(2,dtype=torch.bool))
    options={} if end_deg==30. else dict(end_angles=torch.full((2,),math.radians(end_deg),dtype=torch.float64))
    arc=precompute.reconstruct_linear_arc(cache,{},torch.arange(2),field,sequence,**options)
    assert arc['positions'].shape==(2,721,3)
    torch.testing.assert_close(arc['angles'][:,-1],torch.full((2,),math.radians(end_deg),dtype=torch.float64))
    torch.testing.assert_close(arc['delta'][:,-1],torch.tensor([7.-end_deg,end_deg-7.],dtype=torch.float64)*math.pi/180)
    assert (arc['positions'][...,2]-1.05).abs().max()<1e-6
    # Exact reconstruction is independent of any interpolated field positions.
    assert torch.isfinite(arc['positions']).all()
    from gr00t.rl.auto_open.pull_entry_gpu import _yaw_rotate,quat_rotate
    signs=arc['positions'].new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    normal=_yaw_rotate(-field['yaw_direction'][:,None]*arc['angles'],cache.door_normal[:,None])
    corners=arc['positions'][:,:,None]+quat_rotate(arc['orientations'][:,:,None],signs*.04)
    support=(corners*normal[:,:,None]).sum(-1).amax(-1)
    assert (support<=-.04+1e-7).all()


@pytest.mark.parametrize('blocked', ['none','panel','hardware','ik','joint_limit'])
def test_only_selected_line_is_certified_with_real_collision_veto(monkeypatch,blocked):
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.robot_control import convex_mesh_collision
    # This test supplies named scene vetoes; mesh-distance queries themselves
    # are covered by the original-mesh collision tests.
    monkeypatch.setattr(convex_mesh_collision,'OriginalMeshScene',lambda scene,spec:scene)
    n,t=2,721
    g=fixture_geometry(n)
    p=torch.zeros(n,t,3,dtype=torch.float64);p[:,:,0]=torch.linspace(0,.1,t)
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(n,t,4)
    angles=torch.linspace(.1,math.pi/6,t,dtype=torch.float64).expand(n,t)
    arc=dict(positions=p,orientations=q,delta=angles-angles[:,:1],angles=angles,
             valid=torch.ones(n,dtype=torch.bool),tip_local=torch.zeros(n,3,dtype=torch.float64))
    seen=[]
    class Scene:
        def clear_pairs_at_panel_angle(self,rows,corners,margin,hinge,delta,panel_index):
            strict=torch.ones(corners.shape[:-2],dtype=torch.bool)
            pairs=torch.ones((*strict.shape,1),dtype=torch.bool)
            if blocked=='hardware':pairs[(rows==3)&(delta>.1)]=False
            # Model a NEW panel collision immediately after the real start;
            # existing start contact is deliberately exempt under this policy.
            # panel_clear below remains the strict-clearance statistic.
            if blocked=='panel':pairs[(rows==3)&(delta>1e-5)]=False
            return pairs,strict
        def panel_clear(self,rows,corners,margin,panel_index):
            valid=torch.ones(corners.shape[:-2],dtype=torch.bool)
            if blocked=='panel':valid[rows==3]=False
            return valid
    def inverse(p,q,root,joints,limits,*,query_mask):
        seen.append(p.shape)
        pe=torch.zeros_like(p)
        seeds=torch.zeros(n,t,6,dtype=p.dtype)
        if blocked=='ik':pe[1,t//2,0]=.01
        if blocked=='joint_limit':seeds[1,t//2,0]=4.
        return SimpleNamespace(position_error=pe,orientation_error=torch.zeros_like(p),arm_joint_positions=seeds)
    monkeypatch.setattr(pose_planning,'solve_pose_grid',inverse)
    root=torch.zeros(4,13,dtype=torch.float64);root[:,3]=1
    state=dict(root_states=root,dof_pos=torch.zeros(4,6,dtype=torch.float64))
    reference=(root[:n,:3],root[:n,3:7],root[:n,:3])
    result=certify_linear_arc(state,torch.tensor([1,3]),arc,g,Scene(),root[:n,:3],0,
        torch.tensor([[-3.,3.]]*6,dtype=torch.float64),torch.arange(6),reference,
        torch.ones(n,dtype=torch.float64),torch.ones(n,dtype=torch.float64),.02)
    assert seen==[torch.Size([2,721,3])]  # No yaw dimension / repeated search.
    assert result['valid'].tolist()==[True,blocked!='panel']
    assert result['positions'].shape==(2,181,3)
    torch.testing.assert_close(result['positions'][:,-1],p[:,-1])
    selected=(result['lengths']-1)*4
    torch.testing.assert_close(result['end_hinge_angle'],angles[torch.arange(n),selected])
    if blocked in ('ik','joint_limit','hardware'):
        assert 1 < result['lengths'][1] < 181
        assert result['diagnostics']['first_unsafe_sample'][1] < 721
    if blocked in ('ik','joint_limit'):
        # An isolated bad IK sample truncates the prefix even when all later
        # samples are solvable. The failing subdivision is never published.
        assert result['lengths'][1].item()==90
        assert result['diagnostics']['stop_ik'][1]





@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared production inverse requires CUDA")
def test_selected_arc_runs_shared_inverse_with_actual_middle_fk(monkeypatch):
    from gr00t.rl.robot_control import convex_mesh_collision
    monkeypatch.setattr(convex_mesh_collision,'OriginalMeshScene',lambda scene,spec:scene)
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.auto_open.pull_entry_gpu import _matrix_quat
    n,t=1,721
    device="cuda"
    root=torch.zeros(n,13,dtype=torch.float64,device=device);root[:,3]=1
    joints=torch.tensor([[-1.57,1.75,-.785,-.93,0.,0.]],dtype=torch.float64,device=device)
    p,matrix,_=b2z1_gripper_pose_and_jacobian(root[:,:3],root[:,[4,5,6,3]],joints)
    q=_matrix_quat(matrix)
    angle=torch.linspace(.1,math.pi/6,t,dtype=torch.float64,device=device)[None]
    arc=dict(positions=p[:,None].expand(n,t,3),orientations=q[:,None].expand(n,t,4),
        delta=angle-angle[:,:1],angles=angle,valid=torch.ones(n,dtype=torch.bool,device=device),tip_local=torch.zeros(n,3,dtype=torch.float64,device=device))
    class Scene:
        def clear_pairs_at_panel_angle(self,rows,corners,*args):
            strict=torch.ones(corners.shape[:-2],dtype=torch.bool,device=device)
            return strict[...,None],strict
        def panel_clear(self,rows,corners,*args):
            return torch.ones(corners.shape[:-2],dtype=torch.bool,device=device)
    geometry=fixture_geometry(n)
    for key,value in vars(geometry).items():
        if torch.is_tensor(value):setattr(geometry,key,value.to(device))
        elif isinstance(value,tuple):setattr(geometry,key,tuple(v.to(device) for v in value))
    result=certify_linear_arc(dict(root_states=root,dof_pos=joints),torch.arange(n,device=device),arc,
        geometry,Scene(),root[:,:3],0,torch.tensor([[-3.,3.]]*6,dtype=torch.float64,device=device),
        torch.arange(6,device=device),(root[:,:3],root[:,3:7],root[:,:3]),torch.ones(n,dtype=torch.float64,device=device)*2,
        torch.ones(n,dtype=torch.float64,device=device),.02)
    assert result['valid'].all() and result['lengths'].item()==181


def test_extended_arc_keeps_prefix_until_shared_comfort_boundary(monkeypatch):
    from gr00t.rl.robot_control import pose_planning,convex_mesh_collision
    monkeypatch.setattr(convex_mesh_collision,'OriginalMeshScene',lambda scene,spec:scene)
    n,t=2,721
    p=torch.zeros(n,t,3,dtype=torch.float64)
    p[:,:,0]=torch.linspace(.1,1.,t)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(n,t,4)
    angles=torch.linspace(math.radians(10),math.radians(90),t,dtype=p.dtype).expand(n,t)
    arc=dict(positions=p,orientations=q,delta=angles-angles[:,:1],angles=angles,
             valid=torch.ones(n,dtype=torch.bool),tip_local=torch.zeros(n,3,dtype=p.dtype))
    class Scene:
        def clear_pairs_at_panel_angle(self,rows,corners,*a):
            clear=torch.ones(corners.shape[:-2],dtype=torch.bool)
            return clear[...,None],clear
        def panel_clear(self,rows,corners,*a):return torch.ones(corners.shape[:-2],dtype=torch.bool)
    calls=[]
    def inverse(p,q,*a,query_mask):
        calls.append(query_mask.clone())
        return SimpleNamespace(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
                               arm_joint_positions=torch.zeros(n,t,6,dtype=p.dtype))
    monkeypatch.setattr(pose_planning,'solve_pose_grid',inverse)
    root=torch.zeros(n,13,dtype=p.dtype);root[:,3]=1
    radius=torch.full((n,),.6,dtype=p.dtype)
    result=certify_linear_arc(dict(root_states=root,dof_pos=torch.zeros(n,6,dtype=p.dtype)),
        torch.arange(n),arc,fixture_geometry(n),Scene(),root[:,:3],0,
        torch.tensor([[-3.,3.]]*6,dtype=p.dtype),torch.arange(6),
        (root[:,:3],root[:,3:7],root[:,:3]),radius,torch.ones(n,dtype=p.dtype),.02)
    assert len(calls)==1  # One complete calculation, not execution-time chunks.
    assert result['valid'].all()
    last=result['lengths']-1;owners=torch.arange(n)
    actual=result['positions'][owners,last]
    assert (actual[:,:2].norm(dim=-1)<=.6).all()
    assert (result['end_hinge_angle']>math.radians(30)).all()
    assert (result['end_hinge_angle']<math.radians(90)).all()
    assert result['diagnostics']['stop_comfort'].all()
    assert not result['diagnostics']['stop_ik'].any()
    assert not calls[0][:,p[0,:,0]>.6].any()
