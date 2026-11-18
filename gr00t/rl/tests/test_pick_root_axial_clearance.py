"""Insertion depth uses signed axial support planes, not Euclidean proximity."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick import root_clearance as root
from gr00t.rl.pick import straight_insertion as line
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def target(points, origins, orientations):
    return SimpleNamespace(geometries=(SimpleGeometry(points),),
                           scene_indices=torch.zeros(len(origins), dtype=torch.long),
                           origins=origins, orientations=orientations)


class SimpleGeometry:
    def __init__(self, points):
        self.points = points


@pytest.mark.parametrize('angle', [0., .7, 1.5707963267948966])
def test_axial_gap_ignores_lateral_offset_is_signed_and_rigid_invariant(monkeypatch, angle):
    t = lambda v: torch.tensor(v, dtype=torch.float64)
    palm = t([[[.032,-.015,-.015],[.032,.015,-.015],[.032,.015,.015]]])
    monkeypatch.setattr(root, 'root_axial_support_vertices', lambda _: palm.reshape(-1,3))
    points = torch.cartesian_prod(t([-.01,.01]), t([-.01,.01]), t([-.01,.01]))
    n = 3
    q = _euler_xyz_quat(t([[.2, .3, angle]])).expand(n,-1)
    shift = t([[-1853., 130., .8]]).expand(n,-1)
    positions = shift + _quat_rotate(q,t([[0.,0.,0.],[0.,.5,0.],[.02,0.,0.]]))
    origins = shift + _quat_rotate(q,t([[.046,0.,0.]]).expand(n,-1))
    axis = _quat_rotate(q,t([[1.,0.,0.]]).expand(n,-1))
    view = target(points, origins, q)
    gap = root.root_axial_clearance(view,positions,q,axis)
    torch.testing.assert_close(gap,t([.004,.004,-.016]),atol=1e-10,rtol=0)
    # Arbitrary pose dimensions and a shared target are supported too.
    gap2 = root.root_axial_clearance(view,positions[:,None],q[:,None],axis[:,None])
    torch.testing.assert_close(gap2[:,0],gap)


@pytest.mark.parametrize('initial_gap,expected', [(.050,.044),(.006,0.),(-.010,0.)])
def test_axial_endpoint_exactly_stops_without_advancing_past_root(monkeypatch,initial_gap,expected):
    from gr00t.rl.tests.test_pick_straight_insertion import simple_geometry, state
    simple_geometry(monkeypatch,'cpu')
    s,_,_=state('cpu',top=False)
    monkeypatch.setattr(line,'root_axial_clearance',lambda *args:s['ee_pos'].new_tensor([initial_gap]))
    goal,detail=line.insertion_endpoint(s,collision=object(),target_geometry=object())
    assert float(detail['distance'][0]) == pytest.approx(expected)
    assert float(detail['root_gap'][0]) == pytest.approx(initial_gap-expected)
    assert detail['endpoint_found'].all()
    assert detail['trace_iterations']==0


def test_cached_projection_hull_preserves_all_palm_extrema():
    # The optimization removes redundant triangle vertices, not geometric extent.
    triangles=root.root_surface_triangles('cpu').double().reshape(-1,3)
    support=root.root_axial_support_vertices('cpu').double()
    generator=torch.Generator().manual_seed(13)
    axes=torch.randn(64,3,generator=generator,dtype=torch.float64)
    torch.testing.assert_close((axes@triangles.T).amax(-1),(axes@support.T).amax(-1),atol=1e-12,rtol=0)
    assert len(support)<len(triangles)
