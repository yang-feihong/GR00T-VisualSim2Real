"""Real convex/mesh checks, including empty space inside the former hand OBB."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull
from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision,MeshSceneCollision,CompositeSceneCollision
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.auto_open.gap_panel_separation import GapPanelSeparation
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate

@pytest.fixture(params=['cpu','cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    return request.param

def cube(center,half,device):
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],device=device,dtype=torch.float64)
    return torch.tensor(center,device=device,dtype=torch.float64)+signs*torch.tensor(half,device=device,dtype=torch.float64)

def triangles(points):
    v=points.cpu().numpy();h=ConvexHull(v);tri=v[h.simplices].copy()
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);flip=(normal*h.equations[:,:3]).sum(-1)<0
    tri[flip]=tri[flip][:,[0,2,1]]
    return tri


def test_shared_room_bvhs_keep_union_labels_and_empty_space(device):
    from gr00t.rl.vlnverse_doors.room_geometry import SharedRoomGeometry

    hand = cube([0, 0, 0], [.04, .03, .02], device)
    spec = ConvexParts([hand])
    components = [TriangleCollision(
        triangles(cube([x, 0, 0], [.1, .2, .2], device)), device,
        face_groups=np.zeros(12, dtype=np.int32), group_count=1,
    ) for x in (-.5, .5)]
    origins = torch.tensor([[4., -3., 1.], [-2., 5., 2.]],
                           device=device, dtype=torch.float64)
    scene = MeshSceneCollision([SharedRoomGeometry(components)],
        torch.zeros(2, device=device, dtype=torch.long), origins)
    rows = torch.tensor([1, 0, 1, 0], device=device)
    carrier = hand[None, None].expand(4, -1, -1, -1).clone()
    carrier[..., 0] += carrier.new_tensor([-.5, 0., .5, 3.])[:, None, None]
    carrier += origins[rows, None, None]
    pairs, strict = OriginalMeshScene(scene, spec).clear_pairs(rows, carrier, .003)
    # The gap between the two original solids remains empty; labels retain
    # which component contains the hand, including repeated environment rows.
    assert pairs[:, 0].tolist() == [[False, True], [True, True],
                                   [True, False], [True, True]]
    assert strict.all()
    assert pairs.all(-1).flatten().tolist() == [False, True, False, True]


def test_scalar_uniform_margin_matches_three_axis_margin_for_original_queries(device):
    hand = cube([0, 0, 0], [.04, .03, .02], device)
    spec = ConvexParts([hand])
    mesh = TriangleCollision(triangles(cube([.1, 0, 0], [.02, .05, .05], device)), device)
    scene = CompositeSceneCollision([
        BoxSceneCollision(torch.tensor([[[.06, 0, 0]]], device=device, dtype=torch.float64),
            torch.eye(3, device=device, dtype=torch.float64)[None, None],
            torch.full((1, 1, 3), .02, device=device, dtype=torch.float64)),
        MeshSceneCollision([mesh], torch.tensor([0], device=device),
            torch.zeros(1, 3, device=device, dtype=torch.float64)),
    ])
    query = OriginalMeshScene(scene, spec)
    rows = torch.zeros(3, device=device, dtype=torch.long)
    carrier = hand[None, None].expand(3, -1, -1, -1).clone()
    carrier[:, :, :, 0] += carrier.new_tensor([-.1, 0., .1])[:, None, None]
    for value in (-.01, 0., .003, .006, .03):
        old = query.clear_pairs(rows, carrier, carrier.new_full((3,), value))
        new = query.clear_pairs(rows, carrier, carrier.new_tensor(value))
        assert all(torch.equal(a, b) for a, b in zip(old, new))

def test_original_tetrahedron_not_its_bounding_box(device):
    v=torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]],device=device,dtype=torch.float64)
    spec=ConvexParts([v]);carrier=cube([.5,.5,.5],[.5,.5,.5],device)[None,None]
    c=torch.tensor([[[.8,.8,.8],[.1,.1,.1],[.35,.35,.35]]],device=device,dtype=torch.float64)
    h=torch.full_like(c,.03);eye=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(1,3,3,3)
    scene=BoxSceneCollision(c,eye,h);raw=OriginalMeshScene(scene,spec)
    assert not scene.clear(torch.tensor([0],device=device),carrier,carrier.new_zeros(3)).any()
    pairs,strict=raw.clear_pairs(torch.tensor([0],device=device),carrier,0.)
    assert pairs[0,0].tolist()==[True,False,False];assert strict.all()

def test_mesh_surface_and_both_containment_directions(device):
    hand=cube([0,0,0],[.2,.2,.2],device);spec=ConvexParts([hand])
    # Three independent original obstacle meshes: contains hand, contained by hand, separate.
    meshes=[TriangleCollision(triangles(cube(c,h,device)),device) for c,h in [([0,0,0],[1,1,1]),([0,0,0],[.05,.05,.05]),([2,0,0],[.2,.2,.2])]]
    scene=MeshSceneCollision(meshes,torch.arange(3,device=device),torch.zeros(3,3,device=device,dtype=torch.float64))
    query=OriginalMeshScene(scene,spec)
    carrier=hand[None,None].expand(3,-1,-1,-1)
    assert query.clear(torch.arange(3,device=device),carrier,0.).flatten().tolist()==[False,False,True]

def test_original_mesh_cavity_stays_empty(device):
    # Two separated authored solids must not be replaced by their union's convex hull.
    obstacle=np.concatenate([triangles(cube([x,0,0],[.1,.4,.4],device)) for x in [-.5,.5]])
    mesh=TriangleCollision(obstacle,device)
    scene=MeshSceneCollision([mesh],torch.tensor([0],device=device),torch.zeros(1,3,device=device,dtype=torch.float64))
    hand=cube([0,0,0],[.1,.1,.1],device);query=OriginalMeshScene(scene,ConvexParts([hand]))
    assert query.clear(torch.tensor([0],device=device),hand[None,None],0.).all()

def test_direct_mesh_clearance_margin(device):
    hand=cube([0,0,0],[.1,.1,.1],device);spec=ConvexParts([hand])
    center=torch.tensor([[[.203,0.,0.]]],device=device,dtype=torch.float64);half=torch.full_like(center,.1)
    query=OriginalMeshScene(BoxSceneCollision(center,torch.eye(3,device=device,dtype=torch.float64)[None,None],half),spec)
    carrier=hand[None,None];rows=torch.tensor([0],device=device)
    assert query.clear(rows,carrier,.0029).all()
    assert not query.clear(rows,carrier,.0031).any()

def test_panel_translation_uses_original_vertices(device):
    v=torch.tensor([[0.,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],device=device,dtype=torch.float64)[None]
    centers=torch.full((1,1,3),.05,device=device,dtype=torch.float64);halves=centers.clone();axes=torch.eye(3,device=device,dtype=torch.float64)[None,None]
    q=torch.tensor([math.cos(math.pi/8),0,0,math.sin(math.pi/8)],device=device,dtype=torch.float64)[None,None]
    p=torch.tensor([[[.2,.5,1.]]],device=device,dtype=torch.float64)
    adjust=GapPanelSeparation(centers,axes,halves,torch.zeros(1,3,device=device,dtype=torch.float64),torch.tensor([[1.,0,0]],device=device,dtype=torch.float64),torch.tensor([.02],device=device,dtype=torch.float64),vertices=(v,))
    result=adjust(p,q,torch.zeros(1,1,device=device,dtype=torch.float64))
    actual=result[:,:,None]+quat_rotate(q[:,:,None],v[:,None])
    support=actual[...,0].amax();assert support<=-.023
    # Rotated triangle's x support is .1/sqrt(2), not the diagonal OBB corner.
    assert abs(float(result[0,0,0])-(-.023-.1/math.sqrt(2)))<1.e-5


def test_aperture_dependent_vertices_are_not_replaced_by_first_owner_shape(device):
    v=torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]],device=device,dtype=torch.float64)
    spec=ConvexParts([v])
    angles=torch.tensor([.2,1.1],device=device,dtype=torch.float64)
    q=torch.stack(((angles/2).cos(),angles*0,angles*0,(angles/2).sin()),-1)
    current=quat_rotate(q[:,None],v[None])
    low=current.amin(1);high=current.amax(1)
    signs=current.new_tensor([[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)])
    carrier=low[:,None,None]+signs[None,None]*(high-low)[:,None,None]
    coefficients=spec.coefficients_for_parts((current,))
    restored=spec.from_carriers(carrier,coefficients)
    torch.testing.assert_close(restored[:,0],current[:,spec.source_indices[0]])
    # A selected scene owner must retain its own mesh, including reordered row IDs.
    scene=SimpleNamespace(clear_convex_pairs=lambda rows,vertices,spec,margin:(vertices.new_ones((*vertices.shape[:2],0),dtype=torch.bool),vertices.new_ones(vertices.shape[:2],dtype=torch.bool)))
    proxy=OriginalMeshScene(scene,spec,coefficients,torch.tensor([9,3],device=device))
    selected=proxy._vertices(torch.tensor([3,9],device=device),carrier.flip(0))
    torch.testing.assert_close(selected,restored.flip(0))


def test_distal_cap_is_its_original_triangle_not_a_rectangle(device):
    v=torch.tensor([[0.,0,0],[1,0,0],[0,1,0]],device=device,dtype=torch.float64)
    spec=ConvexParts([v]);carrier=cube([.5,.5,0],[.5,.5,0],device)[None,None]
    centers=torch.tensor([[[.8,.8,0],[.1,.1,0]]],device=device,dtype=torch.float64)
    scene=BoxSceneCollision(centers,torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(1,2,3,3),torch.full_like(centers,.01))
    pairs,strict=OriginalMeshScene(scene,spec).clear_pairs(torch.tensor([0],device=device),carrier,.006)
    assert strict.all() and pairs[0,0].tolist()==[True,False]


def test_bounded_box_projection_matches_dense_sat(device):
    rng=np.random.default_rng(103)
    points=rng.normal(size=(80,3));points/=np.linalg.norm(points,axis=1)[:,None]
    source=torch.tensor(points,device=device,dtype=torch.float64)
    spec=ConvexParts([source]);vertices=source[None,None].expand(6,1,-1,-1).clone()
    centers=torch.tensor(rng.normal(size=(6,2,3)),device=device,dtype=torch.float64)
    half=torch.full_like(centers,.2);axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(6,2,3,3)
    actual=spec.box_pairs(vertices,centers,axes,half,.004)
    v=vertices[:,0];f=spec.faces[0,:spec.face_sizes[0]].long();e=spec.edges[0,:spec.edge_sizes[0]].long()
    normals=torch.cross(v[:,f[:,1]]-v[:,f[:,0]],v[:,f[:,2]]-v[:,f[:,0]],dim=-1)
    edges=v[:,e[:,1]]-v[:,e[:,0]]
    for k in range(2):
        box_axes=axes[:,k].transpose(-1,-2)
        cross=torch.cross(edges[:,:,None].expand(-1,-1,3,-1),box_axes[:,None].expand(-1,len(e),-1,-1),dim=-1).flatten(1,2)
        candidate=torch.cat((normals,box_axes,cross),1);length=candidate.norm(dim=-1);unit=candidate/length.clamp_min(1e-12)[...,None]
        projection=torch.einsum('nai,nvi->nav',unit,v-centers[:,k,None])
        radius=(torch.einsum('nai,nki->nak',unit,box_axes).abs()*half[:,k,None]).sum(-1)
        expected=(((projection.amin(-1)-.004>=radius-1e-7)|(projection.amax(-1)+.004<=-radius+1e-7))&(length>1e-9)).any(-1)
        assert torch.equal(actual[:,0,k],expected)


def test_fast_indexed_affine_box_matches_full_projection(device):
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(104)
    source=torch.tensor(rng.normal(size=(60,3)),device=device,dtype=torch.float64)
    spec=ConvexParts([source]);base=spec.parts[0]
    rotation=torch.tensor(Rotation.random(16,random_state=rng).as_matrix(),device=device,dtype=torch.float64)
    scale=torch.tensor(rng.uniform(.5,1.5,size=(16,3)),device=device,dtype=torch.float64)
    translation=torch.tensor(rng.normal(size=(16,3)),device=device,dtype=torch.float64)
    vertices=torch.einsum('nvi,nji->nvj',base[None]*scale[:,None],rotation)[:,None]+translation[:,None,None]
    centers=torch.tensor(rng.normal(size=(16,2,3)),device=device,dtype=torch.float64)
    axes=torch.tensor(Rotation.random(32,random_state=rng).as_matrix().reshape(16,2,3,3),device=device,dtype=torch.float64)
    half=torch.full_like(centers,.4)
    for margin in(-.003,0.,.003):
        expected=spec.box_pairs(vertices,centers,axes,half,margin)
        actual=spec.box_pairs(vertices,centers,axes,half,margin,affine_topology=True)
        assert torch.equal(actual,expected)


def test_scene_queries_chunk_before_vertex_expansion_and_preserve_dynamic_checks(device,monkeypatch):
    from gr00t.rl.robot_control.convex_mesh_collision import scene_mesh_pairs
    hand=cube([0,0,0],[.1,.1,.1],device);spec=ConvexParts([hand])
    centers=torch.tensor([[[.23,0,0]],[[.1,.2,0]],[[.5,0,0]],[[0,0,0]]],device=device,dtype=torch.float64)
    axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(4,1,3,3)
    half=torch.full_like(centers,.1);body=centers.new_zeros((4,2,13));body[:,:,3]=1
    scene=SimpleNamespace(room=None,mesh_groups=[],box_groups=[(0,centers,axes,half),(1,centers+.05,axes,half)],
                          body=body,moving_with_panel=torch.ones((4,2),device=device,dtype=torch.bool))
    rows=torch.tensor([3,1,0,2,3,0,1],device=device)
    corners=hand[None,None].expand(7,1,-1,-1).clone();corners+=torch.arange(7,device=device)[:,None,None,None]*.02
    margins=torch.linspace(0,.006,7,device=device,dtype=torch.float64)
    vertices=spec.from_carriers(corners)
    query=OriginalMeshScene(scene,spec);query.vertex_bytes_per_chunk=spec.coefficients.numel()*corners.element_size()*2
    restore=query._vertices;sizes=[]
    def bounded(owner,carrier):
        sizes.append(len(owner));assert len(owner)<=2
        return restore(owner,carrier)
    monkeypatch.setattr(query,'_vertices',bounded)
    hinge=centers.new_zeros((7,3));delta=torch.linspace(0,.5,7,device=device,dtype=torch.float64)
    for options in ({},{'panel_index':0,'hinge':hinge,'delta':delta},{'panel_index':0,'panel_only':True}):
        expected=scene_mesh_pairs(scene,rows,vertices,spec,margins,**options)
        actual=query._query(rows,corners,margins,**options)
        assert all(torch.equal(a,b)for a,b in zip(actual,expected))
    assert sizes==[2,2,2,1]*3
    paired_query=query._query
    def bounded_pairs(owner,carrier,*args,**kwargs):
        assert len(owner)<=2
        return paired_query(owner,carrier,*args,**kwargs)
    monkeypatch.setattr(query,'_query',bounded_pairs)
    expected,strict=scene_mesh_pairs(scene,rows,vertices,spec,margins)
    assert torch.equal(query.clear(rows,corners,margins),strict&expected.all(-1))


def test_sparse_scene_owner_meshes_preserve_reordered_rows_and_missing_geometry(device):
    # Many scene variants, but this query contains only two referenced meshes.
    hand=cube([0,0,0],[.1,.1,.1],device);spec=ConvexParts([hand])
    meshes=[TriangleCollision(triangles(cube([i*.02,0,0],[.05,.05,.05],device)),device)for i in range(8)]
    scene=MeshSceneCollision(meshes,torch.tensor([7,-1,2,7],device=device),torch.zeros(4,3,device=device,dtype=torch.float64))
    rows=torch.tensor([3,1,2,0,2],device=device);carrier=hand[None,None].expand(len(rows),1,-1,-1)
    query=OriginalMeshScene(scene,spec);actual=query.clear(rows,carrier,0.).flatten()
    expected=[]
    for row in rows.tolist():
        index=int(scene.scene_indices[row])
        if index<0:expected.append(True);continue
        single=MeshSceneCollision([meshes[index]],torch.tensor([0],device=device),torch.zeros(1,3,device=device,dtype=torch.float64))
        expected.append(bool(OriginalMeshScene(single,spec).clear(torch.tensor([0],device=device),carrier[:1],0.).all()))
    assert actual.tolist()==expected


def test_selected_original_parts_preserve_per_owner_vertices_and_signed_queries(device):
    tetra=torch.tensor([[0.,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],device=device,dtype=torch.float64)
    parts=[tetra,cube([.3,0,0],[.1,.1,.1],device),tetra+.6]
    spec=ConvexParts(parts)
    owners=torch.tensor([3,0],device=device)
    actual=[p[None].expand(2,-1,-1).clone()for p in parts]
    actual[0][1,:,0]*=1.5
    coefficients=spec.coefficients_for_parts(actual)
    corners=torch.stack([cube([0,0,0],[1,1,1],device)]*3)[None].expand(2,-1,-1,-1)
    centers=corners.new_zeros((4,1,3));centers[:,:,0]=.1
    scene=BoxSceneCollision(centers,torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(4,1,3,3),torch.full_like(centers,.05))
    query=OriginalMeshScene(scene,spec,coefficients,owners)
    keep=torch.tensor([2,0],device=device);selected=query.select_parts(keep)
    assert selected.spec.coefficients.shape[1]==4
    assert selected.coefficients.shape[2]==4
    for margin in (-.02,0.,.0061):
        expected=query.clear(owners,corners,margin)[:,keep]
        assert torch.equal(selected.clear(owners,corners[:,keep],margin),expected)


def test_frozen_clearance_query_matches_all_signed_margins_and_new_poses(device,monkeypatch):
    tetra=torch.tensor([[0.,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],device=device,dtype=torch.float64)
    spec=ConvexParts([tetra,cube([.3,0,0],[.03,.05,.08],device)])
    centers=tetra.new_tensor([[[.05,.02,.02],[.5,0,0]]]).expand(5,-1,-1)
    axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(5,2,3,3)
    scene=BoxSceneCollision(centers,axes,torch.full_like(centers,.03))
    rows=torch.tensor([3,1,0,2,3],device=device)
    carrier=torch.stack((cube([.05,.05,.05],[.05,.05,.05],device),
                          cube([.3,0,0],[.03,.05,.08],device)))[None].expand(5,-1,-1,-1).clone()
    carrier+=torch.arange(5,device=device)[:,None,None,None]*.015
    adapter=OriginalMeshScene(scene,spec);adapter.vertex_bytes_per_chunk=spec.coefficients.numel()*carrier.element_size()*2
    calls=[];original=spec.signed_box_gaps
    def counted(*args,**kwargs):
        calls.append(len(args[0]));return original(*args,**kwargs)
    monkeypatch.setattr(spec,'signed_box_gaps',counted)
    for offset in (0.,.02):
        corners=carrier+offset
        query=adapter.clearance_query(rows,corners,.0301)
        for margin in (-.1,-.03,-.006,-.001,0.,.003,.0061,.03):
            assert torch.equal(query(margin),adapter.clear(rows,corners,margin))
    assert calls==([2,2,1]*2 if str(device).startswith('cuda') else [])


def test_large_original_convex_graph_support_matches_full_vertex_projection(device):
    generator=torch.Generator().manual_seed(719)
    parts=[]
    for count,shift in ((129,0.),(257,2.2)):
        points=torch.randn(count,3,generator=generator,dtype=torch.float64)
        points=points/points.norm(dim=-1,keepdim=True)
        points[:,0]+=shift
        parts.append(points.to(device))
    spec=ConvexParts(parts)
    assert spec.graph_useful
    n=7;vertices=spec.from_carriers(torch.stack((cube([0,0,0],[1,1,1],device),
        cube([2.2,0,0],[1,1,1],device)))[None].expand(n,-1,-1,-1))
    angle=torch.linspace(-2.,2.,n,device=device,dtype=torch.float64)
    matrix=torch.eye(3,device=device,dtype=torch.float64)[None].repeat(n,1,1)
    matrix[:,0,0]=angle.cos();matrix[:,0,1]=-angle.sin()
    matrix[:,1,0]=angle.sin();matrix[:,1,1]=angle.cos()
    matrix[:,:,0]*=torch.linspace(.6,1.4,n,device=device)[:,None]
    vertices=torch.einsum('npvi,nki->npvk',vertices,matrix)
    vertices+=torch.linspace(-1.,1.,n,device=device)[:,None,None,None]
    centers=vertices.new_tensor([[[.7,0,0],[2.3,.4,0],[-1.2,-.1,.5]]]).expand(n,-1,-1)
    axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(n,3,3,3)
    half=torch.full_like(centers,.25)
    for margin in (-.2,-.01,0.,.01,.15):
        expected=spec.box_pairs(vertices,centers,axes,half,margin)
        actual=spec.box_pairs(vertices,centers,axes,half,margin,affine_topology=True)
        assert torch.equal(actual,expected)
        assert expected.any() and (~expected).any()
    # Selecting components preserves CSR offsets into the shared adjacency.
    selected=spec.select_parts(torch.tensor([1],device=device))
    assert selected.graph_useful
    assert torch.equal(selected.box_pairs(vertices[:,1:2],centers,axes,half,.01,affine_topology=True),
                       spec.box_pairs(vertices,centers,axes,half,.01,affine_topology=True)[:,1:2])


def test_frozen_original_vertices_reuse_respects_workspace_bound(device,monkeypatch):
    spec=ConvexParts([cube([0,0,0],[.03,.02,.04],device)])
    carrier=cube([0,0,0],[.03,.02,.04],device)[None,None].expand(5,-1,-1,-1).clone()
    carrier+=torch.arange(5,device=device)[:,None,None,None]*.015
    rows=torch.arange(5,device=device)
    centers=carrier.new_tensor([[[.06,0,0]]]).expand(5,-1,-1)
    axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(5,1,3,3)
    adapter=OriginalMeshScene(BoxSceneCollision(centers,axes,torch.full_like(centers,.02)),spec)
    expected={m:adapter.clear(rows,carrier,m) for m in (-.02,0.,.0061,.03)}
    original=adapter._vertices
    calls=[]
    def reconstruct(owners,corners):
        assert len(owners)*spec.coefficients.numel()*corners.element_size()<=adapter.vertex_bytes_per_chunk
        calls.append(len(owners))
        return original(owners,corners)
    monkeypatch.setattr(adapter,'_vertices',reconstruct)
    query=adapter.clearance_query(rows,carrier,.0301)
    for margin,value in expected.items():assert torch.equal(query(margin),value)
    assert calls==[5]
    calls.clear()
    adapter.vertex_bytes_per_chunk=spec.coefficients.numel()*carrier.element_size()*2
    query=adapter.clearance_query(rows,carrier,.0301)
    for margin,value in expected.items():assert torch.equal(query(margin),value)
    assert calls==[2,2,1]*len(expected)


def test_large_convex_signed_cache_preserves_contact_boundary_and_pose_scope(device,monkeypatch):
    if not str(device).startswith('cuda'):
        pytest.skip('Signed cache uses CUDA; CPU keeps original predicates')
    from gr00t.rl.robot_control.convex_mesh_collision import _cached_box_pairs
    generator=torch.Generator().manual_seed(813)
    points=torch.randn(129,3,generator=generator,dtype=torch.float64)
    points=(points/points.norm(dim=-1,keepdim=True)).to(device)
    spec=ConvexParts([points])
    assert spec.graph_useful
    vertices=spec.from_carriers(cube([0,0,0],[1,1,1],device)[None,None].expand(3,-1,-1,-1))
    centers=vertices.new_tensor([[[1.05,0,0]],[[.95,.2,0]],[[.8,0,.3]]])
    axes=torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(3,1,3,3)
    half=torch.full_like(centers,.1)
    original=spec.box_pairs
    calls=[]
    def counted(*args,**kwargs):
        calls.append(len(args[0]))
        return original(*args,**kwargs)
    monkeypatch.setattr(spec,'box_pairs',counted)
    for shift in (0.,.02):
        current=vertices+shift
        cache={}
        gaps=spec.signed_box_gaps(current,centers,axes,half,.0301)[:,0,0]
        for delta in (-1.e-7,-1.e-9,0.,1.e-9,1.e-7):
            margins=(gaps+delta)[:,None]
            expected=original(current,centers,axes,half,margins,affine_topology=True)
            actual=_cached_box_pairs(spec,'fixture',current,centers,axes,half,margins,True,(cache,0,.0301))
            assert torch.equal(actual,expected)
        # A cap cannot certify an uncomputed larger margin.
        assert torch.equal(_cached_box_pairs(spec,'fixture',current,centers,axes,half,.04,True,(cache,0,.0301)),
                           original(current,centers,axes,half,.04,affine_topology=True))
    assert calls  # equality uses the unchanged original inequality


def test_parallel_original_mesh_matches_legacy_full_projection_labels_and_workspace_fallback(device,monkeypatch):
    if not str(device).startswith('cuda'):
        pytest.skip('Parallel CAD kernel is CUDA-only; CPU retains the legacy query')
    import warp as wp
    from gr00t.rl.robot_control.convex_mesh_collision import meshes_clear
    from gr00t.rl.robot_control import mesh_query_cache
    generator=torch.Generator().manual_seed(391)
    sphere=torch.randn(81,3,generator=generator,dtype=torch.float64)
    sphere=(sphere/sphere.norm(dim=-1,keepdim=True)).to(device)
    spec=ConvexParts([sphere,cube([.5,0,0],[.03,.04,.05],device)])
    cad=np.concatenate((triangles(cube([0,0,0],[.15,.15,.15],device)),
                        triangles(cube([.5,.1,0],[.1,.1,.1],device))))
    mesh=TriangleCollision(cad,device,face_groups=np.repeat(np.arange(2,dtype=np.int32),12),group_count=2)
    n=5;carrier=torch.stack((cube([0,0,0],[.1,.1,.1],device),
                            cube([.5,0,0],[.03,.04,.05],device)))[None].expand(n,-1,-1,-1).clone()
    vertices=spec.from_carriers(carrier)
    vertices+=torch.linspace(0.,.8,n,device=device)[:,None,None,None]
    def reference(margin,ground):
        output=torch.ones((n,2,2),device=device,dtype=torch.int32)
        points=vertices.float().contiguous()
        margins=torch.full((n,),margin,device=device,dtype=torch.float32)
        wp.launch(meshes_clear,dim=(n,2),inputs=[mesh.mesh.id,
            wp.from_torch(points,dtype=wp.vec3),*spec._wp,wp.from_torch(margins),
            wp.from_torch(ground),wp.from_torch(mesh.face_groups),wp.from_torch(output)],
            device=device,stream=wp.stream_from_torch(torch.cuda.current_stream(device)))
        return output.bool()
    for floor in (-1.e10,.2):
        ground=torch.full((n,),floor,device=device,dtype=torch.float32)
        for margin in (-.02,0.,.0061):
            actual=spec.mesh_pairs(vertices,mesh,margin,ground)
            expected=reference(margin,ground)
            assert torch.equal(actual,expected)
    ground=torch.full((n,),-1.e10,device=device,dtype=torch.float32)
    expected=reference(.0061,ground)
    monkeypatch.setattr(mesh_query_cache,'MAX_TRIANGLE_CANDIDATES',1)
    assert torch.equal(spec.mesh_pairs(vertices,mesh,.0061,ground),expected)
    assert spec.mesh_pairs(vertices[:0],mesh,.0061).shape==(0,2,2)


@pytest.mark.parametrize('owner_coefficients',[False,True])
def test_partitioned_original_vertices_preserve_parts_owners_and_contact_labels(device,owner_coefficients):
    generator=torch.Generator().manual_seed(2189)
    def sphere(count,offset):
        points=torch.randn(count,3,generator=generator,dtype=torch.float64)
        points=points/points.norm(dim=-1,keepdim=True)*.04
        return points.to(device)+points.new_tensor(offset).to(device)
    parts=[cube([0.,0.,0.],[.03,.02,.02],device),sphere(91,[.1,0.,0.]),sphere(515,[.2,0.,0.])]
    spec=ConvexParts(parts)
    mesh=TriangleCollision(triangles(cube([.2,0.,0.],[.025,.025,.025],device)),device)
    indices=torch.full((8,),-1,device=device,dtype=torch.long);indices[2]=indices[7]=0
    mesh_scene=MeshSceneCollision([mesh],indices,torch.zeros(8,3,device=device,dtype=torch.float64))
    centers=torch.zeros(8,2,3,device=device,dtype=torch.float64)
    centers[:,0]=centers.new_tensor([.06,0.,0.]);centers[:,1]=centers.new_tensor([.3,0.,0.])
    scene=CompositeSceneCollision([BoxSceneCollision(centers,
        torch.eye(3,device=device,dtype=torch.float64)[None,None].expand(8,2,-1,-1),
        torch.full_like(centers,.02)),mesh_scene])
    rows=torch.tensor([7,2,7,2],device=device);owner=torch.tensor([0,1,0,1],device=device)
    shaped=[];carriers=[]
    for part in parts:
        point=part[None].expand(2,-1,-1).clone()
        if owner_coefficients:point[1,:,2]+=.1*point[1,:,0]
        shaped.append(point)
        low,high=point.amin(1),point.amax(1)
        carriers.append((low+high)[:,None]/2+cube([0,0,0],[1,1,1],device)[None]*(high-low)[:,None]/2)
    carrier=torch.stack(carriers,1)[owner]
    carrier+=carrier.new_tensor([0.,.005,.2,-.003])[:,None,None,None]
    coefficients=spec.coefficients_for_parts(shaped)if owner_coefficients else None
    adapter=OriginalMeshScene(scene,spec,coefficients,
        torch.tensor([7,2],device=device)if owner_coefficients else None)
    for margin in(-.001,0.,.003):
        expected=adapter._query(rows,carrier,margin,_partition_queries=False)
        actual=adapter._query(rows,carrier,margin,_partition_queries=True)
        assert all(torch.equal(a,b)for a,b in zip(expected,actual))
    # A subset may never inherit its parent's cached part partition indices.
    selected=adapter.select_parts(torch.tensor([2,0],device=device))
    expected=selected._query(rows,carrier[:,[2,0]],.003,_partition_queries=False)
    actual=selected._query(rows,carrier[:,[2,0]],.003,_partition_queries=True)
    assert all(torch.equal(a,b)for a,b in zip(expected,actual))


def test_three_independent_pose_margins_are_selected_with_their_mesh_rows(device):
    """A [3,1] margin bank is not one xyz margin shared by every CAD."""
    hand = cube([0, 0, 0], [.04, .03, .02], device)
    meshes = [TriangleCollision(triangles(cube([.1, 0, 0],
        [.02, .05, .05], device)), device) for _ in range(3)]
    scene = MeshSceneCollision(meshes, torch.arange(3, device=device),
        torch.zeros(3, 3, device=device, dtype=torch.float64))
    query = OriginalMeshScene(scene, ConvexParts([hand]))
    carriers = hand[None, None].expand(3, -1, -1, -1).clone()
    margins = hand.new_tensor([[0.], [.03], [.05]])
    answer = query.clear(torch.arange(3, device=device), carriers, margins)
    assert answer.flatten().tolist() == [True, True, False]
    for row in range(3):
        reference = query.clear(torch.tensor([row], device=device),
            carriers[row:row+1], margins[row:row+1])
        assert torch.equal(answer[row:row+1], reference)
