import itertools
import numpy as np
from scipy.spatial import ConvexHull
from gr00t.rl.auto_open.gripper_clamp_space import OwnClampAir,contact_height_limits,contact_forward_limits,clamp_air_node_values


def box(low,high):
    p=np.array(list(itertools.product(*zip(low,high))))
    hull=ConvexHull(p);t=p[hull.simplices].copy()
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);reverse=(n*hull.equations[:,:3]).sum(1)<0
    t[reverse]=t[reverse][:,[0,2,1]]
    return t


def test_lower_space_preserves_outer_side_but_keeps_transverse_opening():
    pad=box([.04,-.02,-.01],[.1,.02,0.])
    drive=box([-.02,-.03,-.03],[.03,.03,.03])
    air=OwnClampAir(np.concatenate((pad,drive)),(-.019999,.019999),moving=False,source_x=.101)
    p=np.array([[.05,0.,.005],[.05,.025,.005],[.05,.025,-.005],[-.01,0.,.04],[.02,0.,.015]])
    assert air.contains(p,np.zeros(len(p))).tolist()==[True,True,False,False,False]


def test_upper_space_extends_below_drive_without_erasing_upper_roof():
    pad=box([.04,-.02,0.],[.1,.02,.01])
    drive=box([-.02,-.03,-.03],[.03,.03,.03])
    air=OwnClampAir(np.concatenate((pad,drive)),(-.019999,.019999),moving=True,source_x=.101)
    p=np.array([[.01,0.,-.052],[.05,0.,-.005],[.05,0.,.015],[.05,.025,.005]])
    assert air.contains(p,np.zeros(len(p))).tolist()==[True,True,False,False]


def test_height_limits_use_real_width_slopes():
    p=np.array([[.04,-.02,-.005],[.1,-.02,-.005],[.1,.02,.005],[.04,.02,.005]])
    t=p[[[0,1,2],[0,2,3]]]
    y=np.array([-.01,0.,.01])
    lower,_=contact_height_limits(t,y,moving=False)
    upper,_=contact_height_limits(t[:,::-1],y,moving=True)
    np.testing.assert_allclose(lower,y*.25,atol=1.e-12)
    np.testing.assert_allclose(upper,y*.25,atol=1.e-12)


def test_rear_inner_pocket_is_not_lost_behind_drive_toe_from_single_view():
    pad=box([.04,-.02,0.],[.1,.02,.01])
    toe=box([.04,-.02,-.02],[.06,.02,-.005])
    drive=box([-.02,-.03,-.03],[.03,.03,.03])
    air=OwnClampAir(np.concatenate((pad,toe,drive)),(-.019999,.019999),moving=True,source_x=.101)
    # Avoid a ray exactly tangent to the toe's lower-front edge.
    assert air.contains(np.array([[.0345,0.,0.]]),np.zeros(1)).all()


def test_rounded_side_tip_uses_its_real_section_not_central_maximum():
    xy=np.array([[.04,-.02],[.08,-.02],[.1,0.],[.08,.02],[.04,.02]])
    p=np.concatenate((np.column_stack((xy,np.zeros(5))),np.column_stack((xy,np.full(5,-.01)))))
    hull=ConvexHull(p);t=p[hull.simplices].copy()
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);reverse=(n*hull.equations[:,:3]).sum(1)<0;t[reverse]=t[reverse][:,[0,2,1]]
    limits=contact_forward_limits(t,np.array([-.01,0.,.01]),(-.019999,.019999))
    np.testing.assert_allclose(limits,[.09,.1,.09],atol=1.e-12)
    air=OwnClampAir(t,(-.019999,.019999),moving=False,source_x=.101)
    points=np.array([[.085,.01,.005],[.095,.01,.005]])
    assert air.contains(points,np.zeros(2),np.full(2,.09)).tolist()==[True,False]
    # Outside the BOTTOM near this shorter tip: a ray toward the CENTRAL
    # maximum X=0.101 would go around the tip and incorrectly exempt it.
    outside=np.array([[.0895,.01,-.02]])
    assert not air.contains(outside,forward_limits=np.array([.09]))[0]


def test_connected_original_body_blocks_exterior_without_artificial_height_plane():
    pad=box([.04,-.02,-.01],[.1,.02,0.])
    join=box([.025,-.02,-.01],[.045,.02,0.])
    drive=box([-.02,-.03,-.03],[.03,.03,.03])
    air=OwnClampAir(np.concatenate((pad,join,drive)),(-.019999,.019999),moving=False,source_x=.101)
    p=np.array([[.035,0.,.005],[.035,0.,-.015],[.05,.025,-.005],[.05,.025,.005]])
    assert air.contains(p).tolist()==[True,False,False,True]


def test_inward_cache_edge_keeps_width_and_tip_outline_without_artificial_z_cap():
    mask=np.zeros((51,51,51),bool)
    # Wedge-shaped footprint mimics a rounded/chamfered finger tip.
    x,y=np.meshgrid(np.arange(51),np.arange(51),indexing='ij')
    footprint=(x>5)&(x<45-abs(y-25))&(abs(y-25)<18)
    mask[:,:,25:]=footprint[:,:,None]
    values=clamp_air_node_values(mask,.001,moving=False)
    assert values[20,25,-1]>.014
    assert values[44,35,-1]<0 # Beyond this lateral section's true tip.
    assert values[20,45,-1]<0 # Outside the actual lateral opening.
    assert values[20,25,24]<0 # Other Z edge remains closed.
    mirrored=clamp_air_node_values(mask[:,:,::-1],.001,moving=True)
    np.testing.assert_allclose(mirrored,values[:,:,::-1],atol=1.e-7)
