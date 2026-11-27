"""Surface partition geometry and the current signed-contact path checks."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from gr00t.rl.auto_open.gripper_wall_clearance import (
    union_surface_triangles, cavity_face_labels, NON_INNER_CLEARANCE_M)


def box(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])])


def test_union_removes_hidden_decomposition_faces():
    a = box((0, 0, 0), (1, 1, 1)); b = box((.5, 0, 0), (1.5, 1, 1))
    tri = union_surface_triangles([a, b]); centers = tri.mean(1)
    # Every retained face is on the union's outer boundary, not x=.5 or x=1.
    assert np.all(np.any(np.isclose(centers, [0, 0, 0], atol=1.e-7)
                         | np.isclose(centers, [1.5, 1, 1], atol=1.e-7), axis=1))


def test_cavity_labels_include_back_wall_and_exclude_tips_sides_and_outer_faces():
    fixed = union_surface_triangles([
        box((.02, -.02, -.02), (.04, .02, .02)),
        box((.04, -.02, -.02), (.10, .02, -.01))])
    moving = union_surface_triangles([box((.04, -.02, .02), (.10, .02, .03))])
    fm, mm = cavity_face_labels(fixed, moving, (.07, .005), (-.02, .02))
    fc, mc = fixed.mean(1), moving.mean(1)
    assert fm[np.isclose(fc[:, 0], .04) & (fc[:, 2] > -.01) & (fc[:, 2] < .02)].all()
    assert fm[np.isclose(fc[:, 2], -.01) & (fc[:, 0] > .04)].all()
    assert mm[np.isclose(mc[:, 2], .02)].all()
    assert not fm[np.isclose(fc[:, 0], .10)].any()
    assert not mm[np.isclose(mc[:, 0], .10)].any()
    assert not fm[np.isclose(np.abs(fc[:, 1]), .02)].any()
    assert not fm[np.isclose(fc[:, 2], -.02)].any()
    assert not mm[np.isclose(mc[:, 2], .03)].any()


@pytest.mark.parametrize('gap,expected',[(-.00051,False),(-.0005,True),(-.00049,True)])
@pytest.mark.parametrize('jaw',[0,1])
def test_path_enforces_signed_penetration_for_each_jaw(monkeypatch, gap, expected, jaw):
    from gr00t.rl.auto_open import joint_grasp as planner
    monkeypatch.setattr(planner, 'original_hand_scene', lambda model, scene: scene)
    monkeypatch.setattr(planner, 'world_boxes', lambda *a: torch.zeros(1,1,1,8,3))
    p=torch.zeros(1,1,3);q=torch.zeros(1,1,4);q[...,0]=1;a=torch.zeros(1,1)
    gaps=[torch.zeros(1,dtype=torch.float64),torch.zeros(1,dtype=torch.float64)]
    gaps[jaw][0]=gap
    lever=SimpleNamespace(gaps=lambda *args,**kw:(*gaps,torch.zeros(1,3),torch.zeros(1,3)))
    scene=SimpleNamespace(clear=lambda *args:torch.ones(1,1,dtype=torch.bool))
    good,checks=planner._trajectory_geometry_chunk(None,scene,torch.tensor([0]),p,q,a,p[:,0],p[:,0],torch.ones(1),torch.ones(1),lever=lever)
    assert bool(good[0,0])==expected
    assert float(checks['fixed_gap' if jaw==0 else 'moving_gap'][0,0])==pytest.approx(gap)


def test_departure_cannot_waive_selected_handle_penetration(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp as planner
    monkeypatch.setattr(planner,'original_hand_scene',lambda model,scene:scene)
    p=torch.zeros(1,3,3);p[0,:,0]=torch.arange(3);q=torch.zeros(1,3,4);q[...,0]=1;a=torch.zeros(1,3)
    monkeypatch.setattr(planner,'world_boxes',lambda model,p,q,a:p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    pair=torch.tensor([False,True,True]);scene=SimpleNamespace(clear=lambda rows,box,margin:pair[box[:,0,0,0].long(),None],clear_pairs=lambda rows,box,margin:(pair[box[:,0,0,0].long(),None,None],torch.ones(len(rows),1,dtype=torch.bool)))
    def geometry(*args,**kw):
        return torch.tensor([[False,False,True]]),dict(scene_clear=pair[None],fixed_gap=torch.tensor([[0.,-.00051,0.]]),moving_gap=torch.zeros_like(a))
    monkeypatch.setattr(planner,'trajectory_geometry',geometry)
    okay,_=planner.grasp_route_geometry(None,scene,torch.tensor([0]),p,q,a,p[:,0],p[:,0],torch.ones(1),torch.ones(1),torch.tensor([3]),.2,lever=None,query_mask=torch.ones(1,3,dtype=torch.bool))
    assert not okay[0,1]


@pytest.mark.parametrize('distance', [.009, .01, .011])
def test_non_inner_triangle_distance_uses_full_faces_not_handle_samples(distance):
    from gr00t.rl.pick.root_clearance import object_geometry, triangle_surface_clearance
    # Closest features lie inside both faces; their vertices are much farther
    # apart. A vertex-only or single-nearest-contact check would miss this.
    points=torch.tensor([[-.1,-.1,0.],[.1,-.1,0.],[.1,.1,0.],[-.1,.1,0.]])
    target=object_geometry(points,torch.tensor([[0,1,2],[0,2,3]]))
    skin=torch.tensor([[[-.01,-.01,0.],[.01,-.01,0.],[0.,.01,0.]]])
    p=torch.tensor([[0.,0.,distance]]);q=torch.tensor([[1.,0.,0.,0.]])
    gap=triangle_surface_clearance(target,p,q,skin,maximum_distance_m=.0101)
    torch.testing.assert_close(gap,torch.tensor([min(distance,.0101)]),atol=1.e-7,rtol=0)


def test_asset_partition_is_cached_by_geometry_not_episode(monkeypatch, tmp_path):
    import gr00t.rl.auto_open.gripper_wall_clearance as wall
    monkeypatch.setenv('AUTO_OPEN_DERIVED_CACHE_ROOT',str(tmp_path))
    fixed=[torch.tensor(box((.02,-.02,-.02),(.04,.02,.02))),
           torch.tensor(box((.04,-.02,-.02),(.10,.02,-.01)))]
    moving=[torch.tensor(box((.04,-.02,.02),(.10,.02,.03)))]
    pads=torch.tensor(union_surface_triangles([fixed[1].numpy()]))
    def model():
        return SimpleNamespace(fixed_parts=fixed,moving_parts=moving,fixed_triangles=pads,
            device=torch.device('cpu'),pivot=torch.zeros(3,dtype=torch.float64),
            moving_q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64),axis=torch.tensor([0.,1.,0.]),
            reference_angle=0.,moving_pose=lambda a:a.new_tensor([[1.,0.,0.,0.]]).expand(len(a),4))
    first=wall.non_inner_surfaces(model())
    def unexpected(*args):raise AssertionError('Asset partition should have been reused')
    monkeypatch.setattr(wall,'union_surface_triangles',unexpected)
    second=wall.non_inner_surfaces(model())
    for a,b in zip(first,second):torch.testing.assert_close(a,b)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA surface-label and distance kernels')
def test_cuda_surface_partition_and_clearance_match_cpu():
    from gr00t.rl.pick.root_clearance import object_geometry, triangle_surface_clearance
    fixed=union_surface_triangles([box((.02,-.02,-.02),(.04,.02,.02)),box((.04,-.02,-.02),(.10,.02,-.01))])
    moving=union_surface_triangles([box((.04,-.02,.02),(.10,.02,.03))])
    cpu=cavity_face_labels(fixed,moving,(.07,.005),(-.02,.02))
    gpu=cavity_face_labels(fixed,moving,(.07,.005),(-.02,.02),device='cuda:0')
    for a,b in zip(cpu,gpu):np.testing.assert_array_equal(a,b)
    points=torch.tensor([[-.1,-.1,0.],[.1,-.1,0.],[0.,.1,0.]],device='cuda')
    target=object_geometry(points,torch.tensor([[0,1,2]],device='cuda'))
    skin=torch.tensor([[[-.01,-.01,0.],[.01,-.01,0.],[0.,.01,0.]]],device='cuda')
    gap=triangle_surface_clearance(target,points.new_tensor([[0.,0.,.009]]),points.new_tensor([[1.,0.,0.,0.]]),skin,maximum_distance_m=.0101)
    torch.testing.assert_close(gap,points.new_tensor([.009]),atol=1.e-7,rtol=0)


def test_micron_opposing_part_seams_are_not_external_skin():
    # An intentionally disconnected decomposition, with the measured scale of
    # the deployed asset's 0.5--3um seams. Facing joint skins are internal to the
    # assembled body; tips and co-oriented outer skins must remain.
    a=box((0,0,0),(.01,.02,.02));b=box((.010003,0,0),(.02,.02,.02))
    tri=union_surface_triangles([a,b]);center=tri.mean(1)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    internal=((np.isclose(center[:,0],.01,atol=1.e-8)&(n[:,0]>.99))
              |(np.isclose(center[:,0],.010003,atol=1.e-8)&(n[:,0]<-.99)))
    assert not internal.any()
    assert ((np.isclose(center[:,0],0)&(n[:,0]<-.99))).any()
    assert ((np.isclose(center[:,0],.02)&(n[:,0]>.99))).any()
    assert ((np.isclose(center[:,2],.02)&(n[:,2]>.99))).any()


def test_real_separated_walls_are_not_merged_as_a_decomposition_joint():
    a=box((0,0,0),(.01,.02,.02));b=box((.0101,0,0),(.02,.02,.02))
    tri=union_surface_triangles([a,b]);center=tri.mean(1)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    assert (np.isclose(center[:,0],.01,atol=1.e-8)&(n[:,0]>.99)).any()
    assert (np.isclose(center[:,0],.0101,atol=1.e-8)&(n[:,0]<-.99)).any()


def test_outward_segment_catches_a_thin_joint_that_endpoint_probe_jumps_over():
    a=box((0,0,0),(.01,.02,.01))
    b=box((0,0,.010003),(.01,.02,.010007))
    tri=union_surface_triangles([a,b]);center=tri.mean(1)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    # At z=.01+10um the probe is already past the 4um film; the intervening
    # upward base face is nevertheless an assembly seam, not an outer skin.
    assert not (np.isclose(center[:,2],.01,atol=1.e-9)&(n[:,2]>.99)).any()
    assert (np.isclose(center[:,2],.010007,atol=1.e-9)&(n[:,2]>.99)).any()


def test_production_partition_keeps_connected_inner_back_and_both_jaws():
    from gr00t.rl.auto_open.gripper_cavity_partition import partition_cavity
    fixed=union_surface_triangles([box((.02,-.02,-.02),(.04,.02,.02)),
        box((.04,-.02,-.02),(.10,.02,-.01))])
    moving=union_surface_triangles([box((.04,-.02,.02),(.10,.02,.03))])
    (f,fi),(m,mi)=partition_cavity(fixed,moving,(.035,.099),(-.02,.02))
    for triangles,labels,side in [(f,fi,'fixed'),(m,mi,'moving')]:
        normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        center=triangles.mean(1)
        assert not labels[np.abs(normal[:,1])>.99].any()
        assert not labels[(normal[:,0]>.99)&(center[:,0]>.09)].any()
        if side=='fixed':
            assert labels[(normal[:,0]>.99)&np.isclose(center[:,0],.04)&(center[:,2]>-.01)].all()
            assert labels[(normal[:,2]>.99)&(center[:,0]>.04)].all()
        else:
            assert labels[normal[:,2]<-.99].all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA cavity partition')
def test_production_cavity_partition_matches_cpu_on_cuda():
    from gr00t.rl.auto_open.gripper_cavity_partition import partition_cavity
    fixed=union_surface_triangles([box((.02,-.02,-.02),(.04,.02,.02)),
        box((.04,-.02,-.02),(.10,.02,-.01))])
    moving=union_surface_triangles([box((.04,-.02,.02),(.10,.02,.03))])
    args=(fixed,moving,(.035,.099),(-.02,.02))
    cpu=partition_cavity(*args,device='cpu')
    cuda=partition_cavity(*args,device='cuda:0')
    for (a,am),(b,bm) in zip(cpu,cuda):
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(am,bm)


def test_inner_pad_overhang_is_not_exterior_when_opposing_open_jaw_is_shorter():
    from gr00t.rl.auto_open.gripper_cavity_partition import partition_cavity
    fixed=union_surface_triangles([box((.02,-.02,-.02),(.10,.02,-.01))])
    moving=union_surface_triangles([box((.04,-.02,.02),(.07,.02,.03))])
    (f,fi),_=partition_cavity(fixed,moving,(.025,.099),(-.02,.02),fixed_floor_max_z=-.01)
    center=f.mean(1);n=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);n/=np.linalg.norm(n,axis=-1,keepdims=True)
    overhang=(f[:,:,0].max(-1)>.075)&(n[:,2]>.99)
    assert overhang.any() and fi[overhang].all()
    assert not fi[np.abs(n[:,1])>.99].any()
    assert not fi[n[:,2]<-.99].any()


def test_micro_seam_completion_does_not_propagate_or_exempt_real_outer_skin():
    from gr00t.rl.auto_open.gripper_cavity_partition import complete_inner_micro_faces
    patch=np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
    triangles=np.stack((patch,patch+[0.,0.,5.e-6],patch+[0.,0.,14.e-6],patch+[0.,0.,.01]))
    labels=complete_inner_micro_faces(triangles,np.array([True,False,False,False]))
    assert labels.tolist()==[True,True,False,False]
