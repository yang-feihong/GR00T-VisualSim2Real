import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_clearance_field import ClearanceField,field_lower_bound,surface_cover_radius


@wp.kernel
def _lookup(field:ClearanceField,points:wp.array(dtype=wp.vec3),values:wp.array(dtype=float)):
    i=wp.tid()
    values[i]=field_lower_bound(field,points[i])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_node_lookup_is_conservative_including_between_nodes(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    step=.001;shape=(41,41,41)
    data=np.broadcast_to(np.abs(-.02+np.arange(41)*step)[None,None,:],shape).astype(np.float32).copy()
    field=ClearanceField();field.distances=wp.array(data,dtype=float,device=device)
    field.gradients=wp.zeros(shape,dtype=wp.vec3,device=device)
    field.lower=wp.vec3(-.02,-.02,-.02);field.step=step;field.cap=.03
    points=np.random.default_rng(34).uniform(-.019,.019,(2000,3)).astype(np.float32)
    p=wp.array(points,dtype=wp.vec3,device=device);out=wp.empty(len(points),dtype=float,device=device)
    wp.launch(_lookup,dim=len(points),inputs=[field,p,out],device=device)
    lower=out.numpy();exact=np.abs(points[:,2])
    assert (lower<=exact+1.e-8).all()
    assert (lower>=exact-.001735).all()


def test_surface_cover_radius_bounds_unsampled_face_interior():
    tri=np.array([[[0.,0.,0.],[.02,0.,0.],[0.,.02,0.]]])
    radius=surface_cover_radius(tri,tri.reshape(-1,3))
    assert radius>=np.sqrt(2)*.01
    assert radius<np.sqrt(2)*.01+.00011


@wp.kernel
def _slender_projection(out:wp.array(dtype=wp.vec3)):
    from_point=wp.vec3(.1,.05,0.)
    out[0]=_triangle_point(from_point,wp.vec3(0.),wp.vec3(.06,.03,0.),wp.vec3(.060001,.030002,0.))


from gr00t.rl.pick.root_clearance import _triangle_point


def test_slender_triangle_cannot_accept_exterior_plane_projection():
    out=wp.empty(1,dtype=wp.vec3,device='cpu')
    wp.launch(_slender_projection,dim=1,inputs=[out],device='cpu')
    p=out.numpy()[0]
    assert p[0]<=.060002 and p[1]<=.030003
    assert np.linalg.norm(p-np.array([.1,.05,0.]))>.04
