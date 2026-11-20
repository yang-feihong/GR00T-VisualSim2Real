"""Pure EE geometry tests: no robot inverse solver or articulation needed."""
import math
import torch
from gr00t.rl.auto_open.ee_frame_collision import canonical_frame_boxes,hand_frame_clear,CanonicalFrame


def screen(position,yaw=0.,half=(.10,.02,.02),sign=1.,width=1.):
    dtype=torch.float64
    centers,halves=canonical_frame_boxes(torch.tensor([width],dtype=dtype),torch.tensor([sign],dtype=dtype))
    q=torch.tensor([[[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]]],dtype=dtype)
    return bool(hand_frame_clear(torch.tensor([[position]],dtype=dtype),q,torch.zeros(1,1,3,dtype=dtype),
        torch.eye(3,dtype=dtype)[None,None],torch.tensor([[half]],dtype=dtype),centers,halves)[0,0])


def test_free_jamb_collision_depends_on_yaw_and_full_gripper_not_ee_point():
    assert screen((0.,.97,1.))
    assert not screen((0.,.97,1.),math.pi/2)
    assert not screen((0.,1.01,1.))
    assert screen((.30,1.01,1.))  # Hand wholly outside the frame's depth slab.


def test_hinge_jamb_lintel_mirror_and_width():
    assert not screen((0.,.01,1.))
    assert not screen((0.,.50,1.76))
    assert screen((0.,-.97,1.),sign=-1.)
    assert not screen((0.,-.97,1.),yaw=math.pi/2,sign=-1.)
    assert screen((0.,1.01,1.),width=1.25)


def test_rotated_obb_is_not_replaced_by_world_aabb():
    # Enclosing world AABB overlaps the free jamb, but the diagonal finger
    # crosses the jamb line only after it has left the frame depth slab.
    assert screen((.12,.96,1.),yaw=math.pi/4,half=(.15,.005,.02))


def test_long_box_intersection_is_detected_without_any_corner_inside_frame():
    assert not screen((-.02,1.,1.),half=(.30,.03,.02))


def test_geometry_filter_can_reject_all_candidates_without_any_ik_call():
    from gr00t.rl.auto_open.gap_stance_reachability import evaluate_angle_field
    dtype=torch.float64;root=torch.zeros(1,13,dtype=dtype);root[:,3]=1;zero=torch.zeros(1,3,dtype=dtype)
    calls=[]
    def no_ik(*args,**kwargs):raise AssertionError('Blocked poses must not enter IK')
    def filter_pose(p,q):
        calls.append(p.clone());return torch.zeros(p.shape[:2],dtype=torch.bool)
    result=evaluate_angle_field(root,torch.zeros(1,6,dtype=dtype),torch.tensor([[-3.,3.]]*6,dtype=dtype),
        hinge=zero,contact_zero=zero,tip_local=zero,depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype),
        roll_sign=torch.ones(1,dtype=dtype),hinge_sign=torch.ones(1,dtype=dtype),heights=torch.tensor([1.],dtype=dtype),
        angles_deg=torch.tensor([5.,30.],dtype=dtype),yaw_deg=torch.tensor([-90.,90.],dtype=dtype),
        reference=(zero,root[:,3:7],zero),comfort_radius=torch.ones(1,dtype=dtype)*10,
        inverse_solver=no_ik,pose_filter=filter_pose)
    assert len(calls)==2 and not result['angle_has_yaw'].any()


def test_batched_poses_and_multiple_hand_parts():
    dtype=torch.float64
    centers,halves=canonical_frame_boxes(torch.tensor([1.,1.25],dtype=dtype),torch.ones(2,dtype=dtype))
    p=torch.tensor([[[0.,.5,1.],[0.,1.01,1.]],[[0.,.5,1.],[0.,1.01,1.]]],dtype=dtype)
    q=torch.zeros(2,2,4,dtype=dtype);q[:,:,0]=1
    local=torch.zeros(2,2,3,dtype=dtype);local[:,1,2]=.03
    result=hand_frame_clear(p,q,local,torch.eye(3,dtype=dtype)[None,None].expand(2,2,3,3),
        torch.tensor([.10,.02,.02],dtype=dtype)[None,None].expand(2,2,3),centers,halves)
    assert result.tolist()==[[True,False],[True,True]]


def test_body_uses_effective_runtime_margin_and_ignores_arm_and_pedestal():
    from types import SimpleNamespace
    from gr00t.rl.auto_open.ee_frame_collision import body_frame_clear,station_body_margin
    dtype=torch.float64
    root=torch.zeros(1,13,dtype=dtype);root[:,3]=1;root[:,:3]=torch.tensor([.60,1.05,.5])
    torch.testing.assert_close(station_body_margin(root),torch.tensor([.05,.05,.025],dtype=dtype))
    centers=torch.tensor([[[0.,0.,0.],[-.60,0.,0.],[-.60,0.,0.],[0.,0.,-.2]]],dtype=dtype)
    model=SimpleNamespace(body_indices=torch.tensor([0,1,2,3]),joints=[(1,0,0,None,None)],
        affected_colliders=lambda _:torch.tensor([[False,False,True,False]]),
        half=torch.tensor([[.50,.20,.10],[.1,.1,.1],[.1,.1,.1],[.03,.03,.03]],dtype=dtype),
        local_boxes=lambda _: (centers,torch.eye(3,dtype=dtype)[None,None].expand(1,4,3,3)))
    frames,halves=canonical_frame_boxes(torch.tensor([1.],dtype=dtype),torch.ones(1,dtype=dtype))
    def clear():return bool(body_frame_clear(model,root,torch.zeros(1,1,dtype=dtype),torch.tensor([0]),['arm'],frames,halves)[0])
    assert clear()  # Arm and its fixed pedestal intersect, but must be excluded.
    root[:,0]=.578
    assert not clear()  # .048m raw separation < .05m effective XY requirement.
    root[:,0]=.60;centers[:,3,0]=-.50
    assert not clear()  # Leg/foot geometry remains included.


def test_swept_sector_checks_edges_margin_and_opening_mirror():
    from gr00t.rl.auto_open.ee_frame_collision import footprint_sector_clear
    dtype=torch.float64
    def clear(x,y,hx=.02,hy=.02,sign=1.,margin=.05):
        centers=torch.tensor([[[x,y,0.]]],dtype=dtype)
        axes=torch.eye(3,dtype=dtype)[None,None]
        half=torch.tensor([[[hx,hy,.02]]],dtype=dtype)
        return bool(footprint_sector_clear(centers,axes,half,torch.tensor([1.],dtype=dtype),
            torch.ones(1,dtype=dtype),torch.tensor([sign],dtype=dtype),torch.tensor([margin,margin],dtype=dtype))[0,0])
    assert not clear(.5,.5)  # Interior swept region, although neither endpoint panel touches it.
    assert clear(.9,.9)
    assert not clear(1.06,0.,hx=.02)  # Less than 5cm from 90deg endpoint.
    assert clear(1.08,0.,hx=.02)
    assert not clear(.5,-.5,sign=-1.)
    assert clear(-.5,.5)  # Opposite side is not part of the opening sector.
    assert not clear(.5,.5,hx=2.,hy=2.)  # Sector contained by polygon, no polygon edge inside circle.
    assert not clear(.5,.9,hx=.7,hy=.01,margin=0.)  # Edge crosses arc; outer vertices alone miss it.


def test_sector_uses_full_rotated_body_footprint():
    from gr00t.rl.auto_open.ee_frame_collision import footprint_sector_clear
    dtype=torch.float64
    c=torch.tensor([[[.9,.9,0.]],[[.9,.9,0.]]],dtype=dtype)
    angles=torch.tensor([torch.pi/4,3*torch.pi/4],dtype=dtype)
    q=torch.stack((torch.cos(angles/2),angles*0,angles*0,torch.sin(angles/2)),-1)
    from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate
    a=quat_rotate(q[:,None,None],torch.eye(3,dtype=dtype)[None,None].expand(2,1,3,3))
    result=footprint_sector_clear(c,a,torch.tensor([.6,.01,.02],dtype=dtype)[None,None].expand(2,1,3),
        torch.ones(2,dtype=dtype),torch.ones(2,dtype=dtype),torch.ones(2,dtype=dtype),torch.zeros(2,dtype=dtype))
    assert result.tolist()==[[False],[True]]
