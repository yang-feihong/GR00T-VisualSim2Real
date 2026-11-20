"""Geometric invariants of fingertip-centered reference placement (no simulator)."""
import torch
from gr00t.rl.pick.reference_placement import (
    target_volume_centers,
)
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_volume_center_is_not_vertex_mean_and_ignores_padding():
    # Extra interior samples must not bias the collision solid's centroid.
    points = torch.tensor([[[0.,0,0],[4.,0,0],[0,2.,0],[0,0,6.],
                            [.1,.1,.1],[99.,99.,99.]]], dtype=torch.float64)
    mask = torch.tensor([[True,True,True,True,True,False]])
    obj = torch.tensor([[5.,7.,11.,1.,0,0,0]], dtype=torch.float64)
    torch.testing.assert_close(target_volume_centers(points,mask,obj),
                               torch.tensor([[6.,7.5,12.5]], dtype=torch.float64))








def test_external_walls_center_either_fingertip_and_preserve_wide_baseline(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.pick import straight_insertion as line
    from gr00t.rl.tests.test_pick_straight_insertion import state
    s,p,m=state('cpu',True,count=3)
    s['root_states']=p.new_zeros(3,13);s['root_states'][:,3]=1
    s['object_state'][:,:3]=0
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
    start=p.new_zeros(3,3)
    start,detail=line.plane_side_placement(s,world_points=None,points=p,mask=m,q=s['ee_orn'],
        start=start,axis=p.new_tensor([0.,0.,-1.]).expand(3,-1),obstacle_geometry=SimpleNamespace(rays=rays))
    tip_world=_quat_rotate(s['ee_orn'].to(start)[:,None],reference_placement._open_fingertips().to(start)[None])+start[:,None]
    # 20mm object half-width + half the 10mm gap, on the two opposite sides.
    torch.testing.assert_close(tip_world[0,0,0],start.new_tensor(-.025),atol=1e-7,rtol=0)
    torch.testing.assert_close(tip_world[1,1,0],start.new_tensor(.025),atol=1e-7,rtol=0)
    torch.testing.assert_close(detail['start_wall_adjustment_world_m'][2],torch.zeros(3,dtype=start.dtype))
    assert detail['start_wall_adjustment_world_m'][0,0]>0
    assert detail['start_wall_adjustment_world_m'][1,0]<0
