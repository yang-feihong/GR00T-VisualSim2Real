import numpy as np
import torch
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import encode_normal
from gr00t.rl.auto_open.gripper_support_field import SupportField,build_local_support,patch_field_bound
from gr00t.rl.auto_open.gripper_outward_guard_field import guard_node_values
from gr00t.rl.auto_open.gripper_channel_guard import dyadic_boxes,ChannelGuard
from gr00t.rl.auto_open.joint_grasp import rotate


@wp.kernel
def _certificates(field:SupportField,p:wp.array(dtype=wp.vec3),q:wp.array(dtype=wp.vec4),
                  metadata:wp.array(dtype=wp.uint32),result:wp.array(dtype=float)):
    i=wp.tid();a=q[i]
    result[i]=patch_field_bound(field,p[i],metadata[i],wp.quat(a[1],a[2],a[3],a[0]),wp.quat_identity(),0)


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
    field=SupportField();field.values=packed;field.gradients=wp.array(g.astype(np.float32),dtype=wp.vec3,device='cpu')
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
