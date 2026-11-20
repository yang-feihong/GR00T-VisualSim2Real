"""The grasp-center policy must use finger bodies, excluding the wrist/motor."""
import torch
from gr00t.rl.pick.grip_region import contact_vertices,grip_width_interval


def fixture():
    pts=torch.cartesian_prod(torch.tensor([-.002,.002],dtype=torch.float64),torch.tensor([-.002,.002],dtype=torch.float64),torch.tensor([-.002,.002],dtype=torch.float64))[None]
    mask=torch.ones(1,len(pts[0]),dtype=torch.bool)
    obj=torch.tensor([[.1,.05,.5,1.,0.,0.,0.]],dtype=torch.float64)
    p=torch.tensor([[[0.,0.,.5]]],dtype=torch.float64)
    q=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float64)
    w=torch.tensor([[[0.,1.,0.]]],dtype=torch.float64)
    return pts,mask,obj,p,q,w


def test_center_at50mm_cannot_be_supported_by_the_actual_fingers():
    pts,mask,obj,p,q,w=fixture()
    # Authored finger bodies span about +/-40mm in this normal direction.
    # Whole wrist/mechanism clouds extend farther and falsely admit50mm.
    for cloud in contact_vertices('cpu',torch.float64):
        assert cloud[:,1].min()>-.05 and cloud[:,1].max()<.05
    lo,hi=grip_width_interval(pts,mask,obj,p,q,w)
    assert (lo>0).all() or (hi<0).all()
    obj[:,1]=0
    lo,hi=grip_width_interval(pts,mask,obj,p,q,w)
    assert (lo<=0).all() and (hi>=0).all()


def test_finger_footprint_interval_is_rigid_transform_covariant():
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    pts,mask,obj,p,q,w=fixture();lo,hi=grip_width_interval(pts,mask,obj,p,q,w)
    turn=torch.tensor([[.5,.5,.5,.5]],dtype=torch.float64);shift=torch.tensor([3.,-2.,4.],dtype=torch.float64)
    changed=obj.clone();changed[:,:3]=_quat_rotate(turn,obj[:,:3])+shift;changed[:,3:7]=_quat_multiply(turn,obj[:,3:7])
    pp=_quat_rotate(turn[:,None],p)+shift;qq=_quat_multiply(turn[:,None],q);ww=_quat_rotate(turn[:,None],w)
    actual=grip_width_interval(pts,mask,changed,pp,qq,ww)
    for expected,value in zip((lo,hi),actual):torch.testing.assert_close(expected,value,atol=1e-10,rtol=0)
