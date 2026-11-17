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


def test_all_27_nominal_wrist_positions_use_fingertip_centering():
    from gr00t.rl.pick.grasp_rules import _euler_xyz_quat
    from gr00t.rl.pick.straight_insertion import insertion_start
    angles = torch.cartesian_prod(*[torch.tensor([-.25,0.,.25])]*3)
    q = _euler_xyz_quat(angles)
    n = len(q)
    root = torch.zeros(n,13);root[:,3]=1
    obj = root.clone();obj[:,:3]=torch.tensor([.45,.1,.75])
    state = dict(root_states=root,object_state=obj,ee_pos=torch.zeros(n,3),ee_orn=q)
    cloud = torch.cartesian_prod(torch.tensor([-.03,.03]),torch.tensor([-.02,.02]),torch.tensor([-.08,.08]))[None].expand(n,-1,-1)
    mask = torch.ones(n,8,dtype=torch.bool)
    p,_ = insertion_start(state,cloud,mask,q,.08,None)
    tips = _open_fingertips().to(p)
    d = nominal_insertion_direction(q.to(p))
    af = _quat_rotate(q.to(p),tips[1]-tips[0])
    e = af-(af*d).sum(-1,keepdim=True)*d
    e = e/e.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    c = p+_quat_rotate(q.to(p),tips.mean(0))
    g = target_volume_centers(cloud,mask,obj).to(p)
    torch.testing.assert_close(((g-c)*e).sum(-1),torch.zeros(n,dtype=p.dtype),atol=1e-7,rtol=0)


def test_candidates_preserve_wall_adjustment_instead_of_recentering(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search, grip_region
    root = torch.zeros(2,13);root[:,3]=1
    obj = root.clone();obj[:,:3]=torch.tensor([[.45,.1,1.5],[.5,-.1,1.75]])
    state = dict(root_states=root,object_state=obj,ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
    cloud = torch.cartesian_prod(torch.tensor([-.03,.03]),torch.tensor([-.02,.02]),torch.tensor([-.08,.08]))[None].expand(2,-1,-1)
    mask = torch.ones(2,8,dtype=torch.bool)
    saved = {}
    def start(local,points,mask,q,*args,**kwargs):
        raw = local['object_state'][:,:3]+points.new_tensor([-.2,.12,.4])
        p,_ = center_reference_position(raw,q,kwargs['target_center'])
        tips = _open_fingertips().to(p)
        d = nominal_insertion_direction(q)
        af = _quat_rotate(q,tips[1]-tips[0])
        e = af-(af*d).sum(-1,keepdim=True)*d
        e = e/e.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        # Known post-baseline wall correction along the opening direction.
        p = p + .012*e
        saved['p'] = p.clone()
        return p, {}
    monkeypatch.setattr(search,'insertion_start',start)
    monkeypatch.setattr(grip_region,'grip_width_interval',lambda points,mask,obj,p,q,w:
        (p.new_full(p.shape[:2],-.005),p.new_full(p.shape[:2],.005),p.new_ones(p.shape[:2])))
    profile = dict(top_allowed=torch.tensor([True,False]),direction_sensitive=torch.zeros(2,dtype=torch.bool),
        top_long_axis_graspable_size=torch.ones(2,dtype=torch.bool),top_short_axis_graspable_size=torch.ones(2,dtype=torch.bool))
    q = torch.tensor([[2**-.5,0,2**-.5,0],[1.,0,0,0]])
    p,q,allowed = search.pose_candidates(state,cloud,mask,torch.zeros(2),q,profile,None,None,.08,basket=True)
    assert p.shape == (2,135,3)
    torch.testing.assert_close(p.reshape(2,27,5,3)[:,:,0],saved['p'].reshape(2,27,3))
    assert (p[...,2][allowed] >= .30-1e-6).all()


def test_external_walls_center_either_fingertip_and_preserve_wide_baseline(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.pick import straight_insertion as line
    from gr00t.rl.tests.test_pick_straight_insertion import state
    from gr00t.rl.robot_control.precision import planning_tensor
    s,p,m=state('cpu',True,count=3)
    s['root_states']=p.new_zeros(3,13);s['root_states'][:,3]=1
    s['object_state'][:,:3]=0
    monkeypatch.setattr(line,'gripper_pocket_geometry',lambda *a:{'front_x':.1})
    from gr00t.rl.pick import reference_placement
    monkeypatch.setattr(reference_placement,'_open_fingertips',lambda:p.new_tensor([[.1,0,-.04],[.1,0,.04]]))
    monkeypatch.setattr(line, 'prism_clearance', lambda g, c, a, d, n, lo, hi: g.rays(c,c+.6*d)[2])
    def rays(start,end):
        normals=torch.zeros_like(start);normals[...,0]=1
        distances=start.new_full(start.shape[:-1],.6)
        distances[0,0]=start[0,0,:,0]+.03
        distances[1,1]=.03-start[1,1,:,0]
        distances[2,0]=start[2,0,:,0]+.22
        return start,normals,distances
    start,detail=line.insertion_start(s,p,m,s['ee_orn'],.04,None,
                                     obstacle_geometry=SimpleNamespace(rays=rays))
    tip_world=_quat_rotate(s['ee_orn'].to(start)[:,None],reference_placement._open_fingertips().to(start)[None])+start[:,None]
    # 20mm object half-width + half the 10mm gap, on the two opposite sides.
    torch.testing.assert_close(tip_world[0,0,0],start.new_tensor(-.025),atol=1e-7,rtol=0)
    torch.testing.assert_close(tip_world[1,1,0],start.new_tensor(.025),atol=1e-7,rtol=0)
    torch.testing.assert_close(detail['start_wall_adjustment_world_m'][2],torch.zeros(3,dtype=start.dtype))
    assert detail['start_wall_adjustment_world_m'][0,0]>0
    assert detail['start_wall_adjustment_world_m'][1,0]<0
