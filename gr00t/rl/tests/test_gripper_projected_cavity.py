"""Reviewed exemption topology and the actual runtime cache interpolation."""
import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_cavity_field import CavityField, cavity_value, cavity_gradient
from gr00t.rl.auto_open.gripper_projected_cavity import protected_mask


def box(low,high):
    return np.array([[x,y,z] for x in (low[0],high[0])
                     for y in (low[1],high[1]) for z in (low[2],high[2])])


def test_internal_cavity_and_mouth_remain_empty_without_erasing_tip_exterior():
    pytest.importorskip('shapely')
    fixed=[box([-.04,-.02,-.025],[.10,.02,-.015]),
           box([-.04,-.02,-.025],[-.03,.02,.035])]
    moving=[box([-.04,-.02,.015],[.10,.02,.025])]
    lower=np.array([-.06,-.06]);step=.001
    mask=protected_mask(fixed,moving,np.eye(3),np.zeros(3),lower=lower,shape=(201,141),step=step)
    def inside(x,z):return mask[int(round((x-lower[0])/step)),int(round((z-lower[1])/step))]
    assert inside(0.,0.) and inside(.115,0.)
    assert inside(.05,-.015)  # Reviewed extra1mm on the internal boundary.
    assert not inside(.105,-.025) and not inside(.05,-.035)
    assert not inside(-.05,0.)


@wp.kernel
def read_field(field:CavityField, points:wp.array(dtype=wp.vec3), angles:wp.array(dtype=float),
               values:wp.array(dtype=float), gradients:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    values[i]=cavity_value(field,points[i],angles[i])
    gradients[i]=cavity_gradient(field,points[i],angles[i])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_runtime_field_interpolation_and_aperture_gradient(device):
    if device != "cpu" and not wp.is_cuda_available():pytest.skip("CUDA unavailable")
    wp.init()
    a,x,z=np.meshgrid(np.arange(5),np.arange(8),np.arange(8),indexing='ij')
    field=CavityField();field.values=wp.array((.0001*a+.001*x+.002*z).astype(np.float32),dtype=float,device=device)
    field.lower=wp.vec2(0.,0.);field.step=.001;field.angle_step=.02
    points=wp.array([[.0032,10.,.0036],[.0032,-10.,.0036]],dtype=wp.vec3,device=device)
    angles=wp.array([-.035,-.035],dtype=float,device=device)
    values=wp.empty(2,dtype=float,device=device);gradients=wp.empty(2,dtype=wp.vec3,device=device)
    wp.launch(read_field,2,inputs=[field,points,angles,values,gradients],device=device)
    np.testing.assert_allclose(values.numpy(),.0001*1.75+.0032+2*.0036,atol=1.e-8)
    np.testing.assert_allclose(gradients.numpy(),np.tile([1.,2.,-.005],(2,1)),atol=1.e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fused_route_gradient_uses_cavity_branch(device):
    if device != "cpu" and not wp.is_cuda_available():pytest.skip("CUDA unavailable")
    from gr00t.rl.auto_open.joint_grasp_lever import _resolve_outer_gradient
    from gr00t.rl.auto_open.gripper_clearance_field import ClearanceField
    a,x,z=np.meshgrid(np.arange(5),np.arange(8),np.arange(8),indexing='ij')
    cavity=CavityField();cavity.values=wp.array((.0001*a+.001*x+.002*z).astype(np.float32),dtype=float,device=device)
    cavity.lower=wp.vec2(0.,0.);cavity.step=.001;cavity.angle_step=.02
    field=ClearanceField();field.distances=wp.array(np.full((8,8,8),.003,np.float32),dtype=float,device=device)
    field.gradients=wp.array(np.zeros((8,8,8,3),np.float32),dtype=wp.vec3,device=device)
    field.lower=wp.vec3(0.);field.step=.001;field.cap=.03
    def vec(values):return wp.array(values,dtype=wp.vec3,device=device)
    def quat():return wp.array([[1.,0.,0.,0.]],dtype=wp.vec4,device=device)
    gradient=wp.empty(1,dtype=wp.vec3,device=device);aperture=wp.empty(1,dtype=float,device=device)
    wp.launch(_resolve_outer_gradient,1,inputs=[vec([[.0032,0.,.0036]]),1,
        wp.array([0],dtype=wp.int64,device=device),vec([[0.,0.,0.]]),quat(),quat(),
        wp.vec3(0.),wp.vec3(0.,1.,0.),wp.array([[0,0,0,0]],dtype=wp.int64,device=device),
        wp.array([[0.,0.,.02,.03]],dtype=float,device=device),quat(),field,field,cavity,
        wp.array([-.035],dtype=float,device=device),gradient,aperture],device=device)
    np.testing.assert_allclose(gradient.numpy(),[[-1.,0.,-2.]],atol=1.e-5)
    np.testing.assert_allclose(aperture.numpy(),[-.005],atol=1.e-5)
