"""Exact selected-pose reconstruction, collision veto and execution clock regressions."""
from types import SimpleNamespace
import math
import torch
import pytest

from gr00t.rl.auto_open import pull_gap_precomputation as precompute
from gr00t.rl.auto_open.pull_pry_planning import certify_linear_arc, selected_pose_step


def fixture_geometry(n=2):
    return SimpleNamespace(centers=torch.zeros(n,1,3,dtype=torch.float64),
        axes=torch.eye(3,dtype=torch.float64)[None,None].expand(n,1,3,3),
        halves=torch.full((n,1,3),.04,dtype=torch.float64),
        depth_local=torch.tensor([1.,0.,0.],dtype=torch.float64).expand(n,-1))


def test_exact_reconstruction_uses_selected_line_and_mirrored_panel_normal(monkeypatch):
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
    arc=precompute.reconstruct_linear_arc(cache,{},torch.arange(2),field,sequence)
    assert arc['positions'].shape==(2,721,3)
    torch.testing.assert_close(arc['angles'][:,-1],torch.full((2,),math.pi/6,dtype=torch.float64))
    torch.testing.assert_close(arc['delta'][:,-1],torch.tensor([-23.,23.],dtype=torch.float64)*math.pi/180)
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
    assert result['valid'].tolist()==[True,blocked=='none']
    assert result['positions'].shape==(2,181,3)
    torch.testing.assert_close(result['positions'][:,-1],p[:,-1])
    torch.testing.assert_close(result['end_hinge_angle'],angles[:,-1])


def test_execution_step_preserves_shared_progress_for_exact_ee_targets():
    p=torch.zeros(1,3,dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64)
    target=torch.tensor([[.02,.01,0.]],dtype=torch.float64)
    target_q=torch.tensor([[math.cos(.2),0.,0.,math.sin(.2)]],dtype=torch.float64)
    result,rotation,progress=selected_pose_step(p,q,target,target_q)
    torch.testing.assert_close(result,target*progress[:,None])
    angle=2*(rotation*q).sum(-1).abs().acos()
    assert result.norm().item()<=.003+1e-10
    assert angle.item()<=.025+1e-10
    torch.testing.assert_close(angle,.4*progress)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared production inverse requires CUDA")
def test_selected_arc_runs_shared_inverse_with_actual_middle_fk():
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
    for key,value in vars(geometry).items():setattr(geometry,key,value.to(device))
    result=certify_linear_arc(dict(root_states=root,dof_pos=joints),torch.arange(n,device=device),arc,
        geometry,Scene(),root[:,:3],0,torch.tensor([[-3.,3.]]*6,dtype=torch.float64,device=device),
        torch.arange(6,device=device),(root[:,:3],root[:,3:7],root[:,:3]),torch.ones(n,dtype=torch.float64,device=device)*2,
        torch.ones(n,dtype=torch.float64,device=device),.02)
    assert result['valid'].all() and result['lengths'].item()==181
