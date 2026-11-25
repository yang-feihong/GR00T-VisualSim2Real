import numpy as np
import torch
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import encode_normal
from gr00t.rl.auto_open.gripper_support_field import GuardCellField,build_local_support,patch_cell_bound,pack_guard_cells,patch_cell_data
from gr00t.rl.auto_open.gripper_outward_guard_field import guard_node_values
from gr00t.rl.auto_open.gripper_channel_guard import dyadic_boxes,ChannelGuard
from gr00t.rl.auto_open.joint_grasp import rotate


@wp.kernel
def _certificates(field:GuardCellField,p:wp.array(dtype=wp.vec3),q:wp.array(dtype=wp.vec4),
                  metadata:wp.array(dtype=wp.uint32),result:wp.array(dtype=float)):
    i=wp.tid();a=q[i]
    result[i]=patch_cell_bound(field,p[i],metadata[i],wp.quat(a[1],a[2],a[3],a[0]),wp.quat_identity(),0)


def test_complete_rotated_patches_admitted_by_local_certificate_do_not_intersect_guard():
    # Independent triangle/box SAT verifies complete patches, not sampled
    # points. Include concavity, rotation, large patches and the far-guard case.
    guard=np.zeros((21,21,21),bool)
    guard[10:14,3:17,7:13]=True;guard[2:4,8:13,3:18]=True
    values=guard_node_values(guard,.001);g=np.stack(np.gradient(values,.001),-1)
    length=np.linalg.norm(g,axis=-1);norm=np.zeros_like(g)
    norm[length>1.e-12]=g[length>1.e-12]/length[length>1.e-12,None];norm[length<=1.e-12]=[0.,0.,1.]
    codes=encode_normal(norm);codes[length<1.e-6]=255
    packed=wp.empty(guard.shape,dtype=wp.uint32,device='cpu')
    wp.launch(build_local_support,dim=guard.shape,inputs=[wp.array(guard.astype(np.int32),dtype=int,device='cpu'),
        wp.array(values-.01,dtype=float,device='cpu'),wp.array(codes,dtype=wp.uint32,device='cpu'),.001,packed],device='cpu')
    field=GuardCellField();field.cells=wp.array(pack_guard_cells(guard,values-.01,packed.numpy()),dtype=wp.uint64,device='cpu')
    field.lower=wp.vec3(-.01);field.step=.001;field.cap=.03
    rng=np.random.default_rng(22);p=rng.uniform(-.007,.007,(600,3)).astype(np.float32)
    q=rng.normal(size=(600,4));q/=np.linalg.norm(q,axis=1,keepdims=True)
    radii=np.tile([.001,.0025,.004],200)
    radius_code=np.ceil(radii*255/.004).astype(np.uint32)
    metadata=encode_normal(np.tile([0.,0.,1.],(600,1)))|(radius_code<<8)
    output=wp.empty(600,dtype=float,device='cpu')
    wp.launch(_certificates,dim=600,inputs=[field,wp.array(p,dtype=wp.vec3,device='cpu'),
        wp.array(q.astype(np.float32),dtype=wp.vec4,device='cpu'),wp.array(metadata,dtype=wp.uint32,device='cpu'),output],device='cpu')
    local=np.array([[-.6,-.5,0.],[.6,-.5,0.],[0.,.7,0.]])[None]*radii[:,None,None]
    triangles=rotate(torch.tensor(q[:,None]),torch.tensor(local)).numpy()+p[:,None]
    centres,halves=dyadic_boxes(guard,np.full(3,-.01),.001)
    intersects=ChannelGuard(centres,halves,device='cpu').intersects(triangles)
    accepted=output.numpy()>=.01001
    assert accepted.any() and intersects.any()
    assert not intersects[accepted].any()


@wp.kernel
def _moving_patch_data(field:GuardCellField,tcp:wp.vec3,angles:wp.array(dtype=float),
                       metadata:wp.uint32,turn:wp.quat,result:wp.array(dtype=float),
                       derivative:wp.array(dtype=float)):
    from_value=wp.tid()
    moving=wp.quat_from_axis_angle(wp.vec3(0.,1.,0.),angles[from_value])
    body=wp.quat_rotate_inv(moving,tcp)
    value,gradient,extreme=patch_cell_data(field,body,metadata,turn,moving,1)
    result[from_value]=value
    derivative[from_value]=wp.dot(gradient,-wp.cross(wp.vec3(0.,1.,0.),body+extreme))


def test_moving_patch_aperture_gradient_includes_rotating_complete_patch():
    guard=np.zeros((21,21,21),bool);guard[10:14,3:17,7:13]=True
    values=guard_node_values(guard,.001)
    # Disable the optional general plane: isolate the complete-patch AABB
    # separating plane, including its rotation-dependent support function.
    planes=np.full(guard.shape,np.uint32(255)<<np.uint32(24),np.uint32)
    field=GuardCellField();field.cells=wp.array(pack_guard_cells(guard,values-.01,planes),dtype=wp.uint64,device='cpu')
    field.lower=wp.vec3(-.01);field.step=.001;field.cap=.03
    metadata=int(encode_normal(np.array([[1.,0.,0.]]))[0])|(64<<8)|(1<<16)|(1<<24)
    base=.05;epsilon=1.e-5
    angles=wp.array(np.array([base-epsilon,base,base+epsilon],np.float32),dtype=float,device='cpu')
    rotation=wp.quat_from_axis_angle(wp.vec3(0.,1.,0.),base)
    tcp=wp.quat_rotate(rotation,wp.vec3(-.0007,0.,.001))
    output=wp.empty(3,dtype=float,device='cpu');derivative=wp.empty(3,dtype=float,device='cpu')
    wp.launch(_moving_patch_data,dim=3,inputs=[field,tcp,angles,wp.uint32(metadata),
        wp.quat_from_axis_angle(wp.vec3(0.,1.,0.),.15),output,derivative],device='cpu')
    values=output.numpy();numeric=float((values[2]-values[0])/(2*epsilon))
    assert values[1]>.01001
    assert abs(numeric-float(derivative.numpy()[1]))<8.e-5


def test_patch_normal_separates_a_box_corner_when_all_box_face_axes_fail():
    guard=np.zeros((21,21,21),bool);guard[10:12,10:12,10:12]=True
    values=guard_node_values(guard,.001)
    planes=np.full(guard.shape,np.uint32(255)<<np.uint32(24),np.uint32)
    field=GuardCellField();field.cells=wp.array(pack_guard_cells(guard,values-.01,planes),dtype=wp.uint64,device='cpu')
    field.lower=wp.vec3(-.01);field.step=.001;field.cap=.03
    metadata=encode_normal(np.array([[-1.,0.,-1.]]))|(np.uint32(64)<<8)|(np.uint32(1)<<16)|(np.uint32(1)<<24)
    output=wp.empty(1,dtype=float,device='cpu')
    wp.launch(_certificates,dim=1,inputs=[field,wp.array([[-.001,0.,-.001]],dtype=wp.vec3,device='cpu'),
        wp.array([[1.,0.,0.,0.]],dtype=wp.vec4,device='cpu'),wp.array(metadata,dtype=wp.uint32,device='cpu'),output],device='cpu')
    assert float(output.numpy()[0])>.0104


@wp.kernel
def _fallback_gradient(field:GuardCellField,p:wp.array(dtype=wp.vec3),metadata:wp.uint32,
                       output:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    value,gradient,extreme=patch_cell_data(field,p[i],metadata,wp.quat_identity(),wp.quat_identity(),0)
    output[i]=gradient


def test_disabling_a_support_plane_keeps_the_distance_ascent_direction():
    guard=np.zeros((21,21,21),bool);guard[10:14,3:17,7:13]=True
    values=guard_node_values(guard,.001)
    planes=np.full(guard.shape,np.uint32(255)<<np.uint32(24),np.uint32)
    field=GuardCellField();field.cells=wp.array(pack_guard_cells(guard,values-.01,planes),dtype=wp.uint64,device='cpu')
    field.lower=wp.vec3(-.01);field.step=.001;field.cap=.03
    point=np.array([[-.0012,0.,.001]],np.float32)
    output=wp.empty(1,dtype=wp.vec3,device='cpu')
    # A large complete patch disables the optional local-window certificate;
    # the ascent direction must still exist for the original distance bound.
    wp.launch(_fallback_gradient,dim=1,inputs=[field,wp.array(point,dtype=wp.vec3,device='cpu'),
        wp.uint32(255<<8),output],device='cpu')
    gradient=output.numpy()[0]
    assert gradient[0]<-.8
    before=-.0005-float(point[0,0]);after=-.0005-float(point[0,0]+gradient[0]*.0001)
    assert after>before+.00008
