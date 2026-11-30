"""Bounded proxy workspaces retain every original transformed triangle."""
import numpy as np
import torch
import pytest
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
from gr00t.rl.robot_control.collision_proxy import geometry_chunks
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_chunked_volume_query_preserves_values_and_gradients(device):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from gr00t.rl.robot_control.collision_proxy import ProxyBatch
    torch.manual_seed(29)
    proxy=object.__new__(ProxyBatch)
    proxy.layers=4
    proxy.fields=torch.randn(8,1,11,13,device=device)
    proxy.low=torch.full((2,2),-.5,device=device)
    proxy.padded_scale=torch.full((2,2),2.,device=device)
    proxy.bands=torch.tensor([[[0.,.3],[.3,.6],[.6,.9],[.9,1.2]]]*2,device=device)
    points=torch.rand(2,3,13,1000,3,device=device,requires_grad=True)
    reference=proxy._volume_gaps(points)
    weights=torch.randn_like(reference)
    expected=torch.autograd.grad((reference*weights).sum(),points)[0]
    actual=proxy.volume_gaps(points)
    gradient=torch.autograd.grad((actual*weights).sum(),points)[0]
    torch.testing.assert_close(actual,reference,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(gradient,expected,rtol=1e-5,atol=1e-5)
    with torch.no_grad():
        torch.testing.assert_close(proxy.volume_gaps(points),reference,rtol=1e-6,atol=1e-6)


def test_unbounded_triangle_stream_preserves_exact_world_coordinates():
    triangles=np.random.default_rng(12).normal(size=(70001,3,3)).astype(np.float32)
    mesh=TriangleCollision(triangles,'cpu')
    origin=torch.tensor([[1000.,-900.,.3]],dtype=torch.float64)
    orientation=torch.tensor([[.98,0.,0.,.2]],dtype=torch.float64)
    orientation/=orientation.norm(dim=-1,keepdim=True)
    scene=MeshSceneCollision([mesh],torch.tensor([0]),origin,orientation)
    chunks=[v for kind,v in geometry_chunks(scene,0,to_numpy=False)]
    assert len(chunks)==3 and max(map(len,chunks))<=32768
    reference=_quat_rotate(orientation[0],torch.from_numpy(triangles).double())+origin[0]
    assert torch.equal(torch.cat(chunks),reference)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_aabb_stream_retains_raster_exactly_with_tiny_chunks():
    from gr00t.rl.robot_control.proxy_bvh import local_triangle_chunks,local_triangles,raster_triangles
    rng=np.random.default_rng(19)
    triangles=rng.uniform(-1.,1.,size=(117,3,3)).astype(np.float32)
    mesh=TriangleCollision(triangles,'cuda')
    low=torch.tensor([-.4,-.4,-.4],device='cuda');high=-low
    reference=local_triangles(mesh,low,high)
    chunks=list(local_triangle_chunks(mesh,low,high,chunk_faces=7))
    assert max(map(len,chunks))<=7 and sum(map(len,chunks))==len(reference)
    images=[torch.zeros((2,24,24),dtype=torch.int32,device='cuda')for _ in range(2)]
    bands=[(-.4,0.),(0.,.4)]
    raster_triangles(reference,images[0],[-1.2,-1.2],.1,bands)
    for chunk in chunks:raster_triangles(chunk,images[1],[-1.2,-1.2],.1,bands)
    assert torch.equal(*images)
