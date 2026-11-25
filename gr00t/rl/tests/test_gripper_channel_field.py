import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_channel_field import channel_node_bounds
from gr00t.rl.auto_open.gripper_clearance_field import ClearanceField, field_lower_bound


@wp.kernel
def lookup(field:ClearanceField, points:wp.array(dtype=wp.vec3), result:wp.array(dtype=float)):
    i=wp.tid();result[i]=field_lower_bound(field,points[i])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_cached_channel_bound_is_conservative_against_an_exact_spatial_cube(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    step=.001;shape=(21,21,21);low=np.array([-.01,-.01,-.01])
    grid=np.stack(np.meshgrid(*[np.arange(21)]*3,indexing='ij'),-1)*step+low
    protected=np.zeros(shape,dtype=bool);protected[8:13,8:13,8:13]=True
    # A distant actual outer plane, combined with the contact-channel cube.
    outer=np.abs(grid[...,2]+.007)
    values=channel_node_bounds(protected,outer,step)
    field=ClearanceField();field.step=step;field.cap=.03;field.lower=wp.vec3(*low)
    field.distances=wp.array(values,dtype=float,device=device)
    field.gradients=wp.zeros(shape,dtype=wp.vec3,device=device)
    points=np.random.default_rng(19).uniform(-.009,.009,(2000,3)).astype(np.float32)
    # Union of the 5x5x5 protected cells is exactly this closed cube.
    delta=np.abs(points)-.0025
    signed=-np.linalg.norm(np.maximum(delta,0),axis=-1)-np.minimum(delta.max(-1),0)
    exact=np.minimum(.03,np.maximum(np.abs(points[:,2]+.007),.01+signed))
    out=wp.empty(len(points),dtype=float,device=device)
    wp.launch(lookup,dim=len(points),inputs=[field,wp.array(points,dtype=wp.vec3,device=device),out],device=device)
    assert (out.numpy()<=exact+1.e-8).all()


def test_absent_contact_channel_preserves_exterior_margin():
    outer=np.full((5,5,5),.009)
    values=channel_node_bounds(np.zeros_like(outer,dtype=bool),outer,.001)
    np.testing.assert_allclose(values,outer)
    assert (values<.01).all()
