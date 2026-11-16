"""Geometric invariants of fingertip-centered reference placement (no simulator)."""
import torch
from gr00t.rl.pick.reference_placement import (
    _open_fingertips, center_reference_position, target_volume_centers,
)
from gr00t.rl.pick.insertion import nominal_insertion_direction
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_volume_center_is_not_vertex_mean_and_ignores_padding():
    # Extra interior samples must not bias the collision solid's centroid.
    points = torch.tensor([[[0.,0,0],[4.,0,0],[0,2.,0],[0,0,6.],
                            [.1,.1,.1],[99.,99.,99.]]], dtype=torch.float64)
    mask = torch.tensor([[True,True,True,True,True,False]])
    obj = torch.tensor([[5.,7.,11.,1.,0,0,0]], dtype=torch.float64)
    torch.testing.assert_close(target_volume_centers(points,mask,obj),
                               torch.tensor([[6.,7.5,12.5]], dtype=torch.float64))


def test_centering_preserves_axial_distance_and_removes_only_in_plane_error():
    q = torch.tensor([[1.,0,0,0],[.7071067811865476,0,.7071067811865476,0]],dtype=torch.float64)
    p = torch.tensor([[.3,-.2,.7],[.1,.2,.9]],dtype=torch.float64)
    g = torch.tensor([[.8,.1,.6],[.15,.3,.1]],dtype=torch.float64)
    corrected,shift = center_reference_position(p,q,g)
    d = nominal_insertion_direction(q)
    tips = _open_fingertips().to(p)
    af = _quat_rotate(q,tips[1]-tips[0]);normal = torch.linalg.cross(d,af)
    torch.testing.assert_close((shift*d).sum(-1),torch.zeros(2,dtype=p.dtype),atol=1e-12,rtol=0)
    torch.testing.assert_close((shift*normal).sum(-1),torch.zeros(2,dtype=p.dtype),atol=1e-12,rtol=0)
    c = corrected + _quat_rotate(q,tips.mean(0))
    normal = normal/normal.norm(dim=-1,keepdim=True)
    projected = g-((g-c)*normal).sum(-1,keepdim=True)*normal
    torch.testing.assert_close(torch.linalg.cross(projected-c,d),torch.zeros_like(p),atol=1e-12,rtol=0)
    # Idempotence and invariance to world translation.
    again,_ = center_reference_position(corrected,q,g)
    torch.testing.assert_close(again,corrected)
    translated,_ = center_reference_position(p+2,q,g+2)
    torch.testing.assert_close(translated,corrected+2)


def test_all_generated_wrist_placements_are_centered_after_height_clamping(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search
    root = torch.zeros(2, 13);root[:, 3] = 1
    obj = root.clone();obj[:, :3] = torch.tensor([[.45,.1,.55],[.5,-.1,.75]])
    state = dict(root_states=root,object_state=obj,ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
    # Deliberately off-center staging position; generation must fix all 135 poses.
    monkeypatch.setattr(search,'insertion_start',lambda s,*a,**kw:
                        (s['object_state'][:,:3]+torch.tensor([-.2,.12,-.4]),{}))
    cloud = torch.cartesian_prod(torch.tensor([-.03,.03]),torch.tensor([-.02,.02]),torch.tensor([-.08,.08]))[None].expand(2,-1,-1)
    mask = torch.ones(2,8,dtype=torch.bool)
    profile = dict(top_allowed=torch.tensor([True,False]),direction_sensitive=torch.zeros(2,dtype=torch.bool),
        top_long_axis_graspable_size=torch.ones(2,dtype=torch.bool),
        top_short_axis_graspable_size=torch.ones(2,dtype=torch.bool))
    q = torch.tensor([[2**-.5,0,2**-.5,0],[1.,0,0,0]])
    diag = {}
    p,q,allowed = search.pose_candidates(state,cloud,mask,torch.zeros(2),q,profile,None,None,.08,diagnostics=diag)
    assert p.shape == (2,135,3)
    tips = _open_fingertips().to(p)
    d = nominal_insertion_direction(q.flatten(0,1)).reshape_as(p)
    af = _quat_rotate(q,tips[1]-tips[0]);normal = torch.linalg.cross(d,af)
    normal = normal/normal.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    c = p+_quat_rotate(q,tips.mean(0))
    g = target_volume_centers(cloud,mask,obj)[:,None]
    u = g-c;u = u-(u*normal).sum(-1,keepdim=True)*normal
    # Check all 27 x 5 returned positions, including those rejected by screening.
    torch.testing.assert_close(torch.linalg.cross(u,d),torch.zeros_like(p),atol=2e-7,rtol=0)
    assert (p[...,2][allowed] >= .30-1e-6).all()
    assert diag['pregrasp_candidate_centering_shift_world_m'].shape == (2,135,3)
