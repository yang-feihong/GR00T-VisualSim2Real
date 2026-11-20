import math
from dataclasses import dataclass
import numpy as np
import torch
from gr00t.rl.auto_open.gap_panel_separation import GapPanelSeparation
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate
from gr00t.rl.robot_control.precision import published_tensor


def geometry(n=1):
    return dict(centers=torch.tensor([[[.04,0.,0.],[-.03,0.,0.]]],dtype=torch.float64).expand(n,-1,-1),
        axes=torch.eye(3,dtype=torch.float64)[None,None].expand(n,2,3,3),
        halves=torch.tensor([[[.02,.01,.03],[.01,.02,.02]]],dtype=torch.float64).expand(n,-1,-1),
        hinge=torch.zeros(n,3,dtype=torch.float64),
        normal_zero=torch.tensor([[1.,0.,0.]],dtype=torch.float64).expand(n,-1),
        panel_half_thickness=torch.full((n,),.02,dtype=torch.float64))


def with_vertices(g):
    g=dict(g)
    signs=g['centers'].new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    corners=g['centers'][:,:,None]+torch.einsum('npai,npva->npvi',g['axes'],signs[None,None]*g['halves'][:,:,None])
    g['vertices']=tuple(corners[:,j] for j in range(corners.shape[1]))
    return g


def test_all_parts_move_to_gap_side_without_changing_tangent_height_or_orientation():
    g=geometry();adjust=GapPanelSeparation(**with_vertices(g))
    p=torch.tensor([[[[.05,.5,1.],[.2,.6,1.],[-.2,.7,1.]]]],dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(1,1,3,4).clone()
    result=published_tensor(adjust(p,q,torch.zeros(1,1,1,dtype=p.dtype)))
    # Entire support, including the offset part, lies outside the negative face.
    assert (result[...,:2][...,0]+.06<=-.023).all()
    torch.testing.assert_close(result[...,1:],published_tensor(p)[...,1:])
    torch.testing.assert_close(result[0,0,2],published_tensor(p)[0,0,2])
    torch.testing.assert_close(q,torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand_as(q))
    assert (result[...,0]<=p[...,0]).all()


def test_rotated_and_mirrored_panels_use_the_gap_normal_not_world_x():
    for angle in (-.4,.4):
        g=geometry();p=torch.tensor([[[[.3,.9,1.]]]],dtype=torch.float64)
        q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(1,1,1,4)
        delta=torch.full((1,1,1),angle,dtype=p.dtype)
        result=GapPanelSeparation(**with_vertices(g))(p,q,delta)
        n=p.new_tensor([math.cos(angle),math.sin(angle),0.])
        move=result-p
        assert (move*n).sum()<0
        assert torch.cross(move,n.expand_as(move),dim=-1).abs().max()<1e-12
        assert result[...,2]==p[...,2]
        corners=g['centers'][:,:,None]+p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])[None,None]*g['halves'][:,:,None]
        assert (((result[...,None,None,:]+corners[:,None,None])*n).sum(-1)<=-.023).all()


def test_guard_survives_float32_publication_at_large_world_origins():
    g=geometry();g['hinge']+=1000.
    p=torch.tensor([[[[1000.1,1000.5,1001.]]]],dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(1,1,1,4)
    result=published_tensor(GapPanelSeparation(**with_vertices(g))(p,q,torch.zeros(1,1,1)))
    assert ((result[...,0]-1000.)+.06<=-.023).all()


def test_rotated_hand_uses_the_same_three_mm_padding_as_route_checks():
    from gr00t.rl.auto_open.gap_panel_separation import panel_margin_corners
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    g=geometry()
    p=torch.tensor([[[.1,.5,.5]]],dtype=torch.float64)
    panel=BoxSceneCollision(p.new_tensor([[[0.,.5,.5]]]),torch.eye(3,dtype=p.dtype)[None,None],p.new_tensor([[[.02,.5,.5]]]))
    signs=p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    local=g['centers'][:,:,None]+signs[None,None]*g['halves'][:,:,None]
    for yaw in (0.,.35,1.2):
        q=p.new_tensor([math.cos(yaw/2),0.,0.,math.sin(yaw/2)]).expand(1,1,4)
        adjusted=GapPanelSeparation(**with_vertices(g))(p,q,p.new_zeros(1,1))
        corners=adjusted[:,0,None,None]+quat_rotate(q[:,0,None,None],local)
        from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
        exact=OriginalMeshScene(panel,ConvexParts(list(with_vertices(g)['vertices'])))
        padded=corners
        assert exact.clear(torch.tensor([0]),padded,p.new_full((3,),.003-1e-7)).all()
        # 0.5mm towards the panel violates that same padding certificate.
        padded=padded.clone();padded[...,0]+=.0005
        assert not exact.clear(torch.tensor([0]),padded,p.new_full((3,),.003-1e-7)).all()


def test_exhaustive_and_lazy_adjust_before_workspace_frame_and_inverse_queries():
    from gr00t.rl.auto_open.gap_stance_reachability import evaluate_angle_field
    from gr00t.rl.auto_open.gap_stance_exists import evaluate_angle_field as lazy
    @dataclass
    class Inverse:
        position_error:torch.Tensor
        orientation_error:torch.Tensor
        arm_joint_positions:torch.Tensor
    for evaluator in (evaluate_angle_field,lazy):
        seen=[]
        def adjust(p,q,delta):
            seen.append('adjust');p=p.clone();p[...,0]=-1.;return p
        def frame(p,q):
            seen.append('frame');assert (p[...,0]==-1.).all()
            return torch.ones(p.shape[:2],dtype=torch.bool)
        def inverse(p,q,**kwargs):
            seen.append('inverse');assert (p[:,0]==-1.).all()
            return Inverse(torch.zeros_like(p),torch.zeros_like(p),torch.zeros(len(p),6,dtype=p.dtype))
        root=torch.zeros(1,13,dtype=torch.float64);root[:,3]=1
        zero=torch.zeros(1,3,dtype=root.dtype)
        r=evaluator(root,torch.zeros(1,6,dtype=root.dtype),torch.tensor([[-3.,3.]]*6,dtype=root.dtype),
            hinge=zero,contact_zero=torch.tensor([[0.,.5,0.]],dtype=root.dtype),tip_local=zero,
            depth_local=torch.tensor([[1.,0.,0.]],dtype=root.dtype),roll_sign=torch.ones(1,dtype=root.dtype),
            hinge_sign=-torch.ones(1,dtype=root.dtype),heights=torch.tensor([1.],dtype=root.dtype),
            angles_deg=torch.tensor([30.],dtype=root.dtype),yaw_deg=torch.tensor([0.],dtype=root.dtype),
            reference=(zero,root[:,3:7],zero),comfort_radius=torch.tensor([2.],dtype=root.dtype),
            pose_filter=frame,inverse_solver=inverse,pose_adjuster=adjust)
        assert r['valid_by_start_angle'].all()
        assert seen==['adjust','frame','inverse']


def test_parts_beyond_free_edge_do_not_force_retreat_and_clear_poses_stay_put():
    g=geometry();g['centers']=torch.tensor([[[.5,1.2,0.],[.01,.5,0.]]],dtype=torch.float64)
    g['halves']=torch.full((1,2,3),.01,dtype=torch.float64)
    g['panel_width']=torch.tensor([1.],dtype=torch.float64)
    p=torch.zeros(1,1,1,3,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,1,1,4)
    result=GapPanelSeparation(**with_vertices(g))(p,q,p.new_zeros(1,1,1))
    assert -.044<result[...,0]<-.043  # Not .53m for the wrist beyond the panel.
    g['centers'][0,:,1]=1.2
    unchanged=GapPanelSeparation(**with_vertices(g))(p,q,p.new_zeros(1,1,1))
    torch.testing.assert_close(unchanged,p)


def test_offset_hinge_uses_actual_panel_midplane_for_both_opening_directions():
    from gr00t.rl.auto_open.pull_entry_gpu import _yaw_rotate
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    g=geometry();g['hinge']=torch.tensor([[.02,0.,0.]],dtype=torch.float64)
    g['panel_center_zero']=torch.zeros(1,3,dtype=torch.float64)
    p=torch.tensor([[[0.,.5,1.]]],dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,1,4)
    for angle in (-.3,.3):
        delta=p.new_full((1,1),angle)
        normal=_yaw_rotate(delta,g['normal_zero'][:,None])
        # One real finite panel OBB, transformed about its off-center hinge.
        panel_center=g['hinge']+_yaw_rotate(delta[:,0],p.new_tensor([[-.02,.5,1.]]))
        c,s=math.cos(angle),math.sin(angle)
        axes=p.new_tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]])[None,None]
        panel=BoxSceneCollision(panel_center[:,None],axes,p.new_tensor([[[.02,.5,1.]]]))
        signs=p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
        local=g['centers'][:,:,None]+signs[None,None]*g['halves'][:,:,None]
        fixed=published_tensor(GapPanelSeparation(**with_vertices(g))(panel_center[:,None],q,delta))
        boxes=fixed[:,0,None,None]+local
        from gr00t.rl.auto_open.gap_panel_separation import panel_margin_corners
        from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
        exact=OriginalMeshScene(panel,ConvexParts(list(with_vertices(g)['vertices'])))
        assert exact.clear(torch.tensor([0]),boxes,p.new_full((3,),.003-1e-7)).all()
        # Dropping the center reproduces the old 20mm plane error.
        old=GapPanelSeparation(**with_vertices({k:v for k,v in g.items()if k!='panel_center_zero'}))(panel_center[:,None],q,delta)
        oldboxes=old[:,0,None,None]+local
        assert not panel.clear(torch.tensor([0]),oldboxes,p.new_full((3,),-1e-7)).all()
        torch.testing.assert_close(((old-fixed)*normal).sum(-1),p.new_full((1,1),.02),atol=1e-6,rtol=0)
