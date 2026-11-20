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
