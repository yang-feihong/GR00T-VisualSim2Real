import math
from types import SimpleNamespace
import torch

from gr00t.rl.auto_open.traversal_cost import (
    FrameRayCost, frame_ray_origins, quadruped_collider_mask, improve_traversal_routes,
)
from gr00t.rl.robot_control.pose_collision import route_is_clear
from gr00t.rl.tests.test_pose_collision import checker


def cost_for(query, start, points=None, forward=None, mask=None):
    return FrameRayCost(query.corners.double(),
        torch.ones(query.corners.shape[1], dtype=torch.bool) if mask is None else mask,
        torch.tensor([[[0., -.5], [0., .5]]], dtype=torch.float64) if points is None else points,
        torch.tensor([[1., 0., 0.]], dtype=torch.float64) if forward is None else forward,
        start.double())


def test_half_rays_keep_end_caps_and_detect_intersections():
    q=checker([((10.,10.,.5),(.1,.1,.1))],half=(.2,.1,.1))
    cost=cost_for(q,torch.tensor([[-1.,0.,0.]]),
        points=torch.tensor([[[0.,0.],[0.,10.]]],dtype=torch.float64))
    owners=torch.zeros(4,dtype=torch.long)
    poses=torch.tensor([[-1.,.3,0.],[1.,.3,0.],[-1.,0.,0.],[1.,0.,0.]],dtype=torch.float64)
    result=cost.distance(owners,poses)
    # Negative-X ray. In front of its origin: perpendicular distance; behind
    # its origin: endpoint distance, never infinite-line distance.
    torch.testing.assert_close(result,torch.tensor([.2,math.hypot(.8,.2),0.,.8],dtype=torch.float64),atol=1e-7,rtol=1e-7)


def test_quadruped_mask_includes_all_legs_and_feet_and_excludes_arm():
    names=['base_link','FL_thigh','FL_calf','FL_foot','FR_foot','RL_foot','RR_foot','link04','gripperMover']
    model=SimpleNamespace(names=names,body_indices=torch.arange(len(names)),half=torch.ones(len(names),3))
    assert quadruped_collider_mask(model).tolist()==[True]*7+[False]*2
    q=checker([((10.,10.,.5),(.1,.1,.1))])
    extended=q.corners.clone();extended[...,1]*=3
    corners=torch.cat((q.corners,extended),1).double()
    args=(torch.tensor([[[0.,-.5],[0.,.5]]],dtype=torch.float64),torch.tensor([[1.,0.,0.]],dtype=torch.float64),torch.tensor([[-1.,0.,0.]],dtype=torch.float64))
    body=FrameRayCost(corners,torch.tensor([True,False]),*args)
    legs=FrameRayCost(corners,torch.tensor([True,True]),*args)
    row=torch.tensor([0]);pose=torch.tensor([[-1.,0.,0.]],dtype=torch.float64)
    assert float(body.distance(row,pose)-legs.distance(row,pose))>.19


def test_rotated_translated_frame_and_ray_distance_are_equivalent():
    q=checker([((10.,10.,.5),(.1,.1,.1))])
    start=torch.tensor([[-1.,0.,0.]],dtype=torch.float64)
    normal=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
    center=torch.zeros(1,3,dtype=torch.float64);hinge=torch.tensor([[.02,.5,0.]],dtype=torch.float64)
    points=frame_ray_origins(center,hinge,normal)
    torch.testing.assert_close(points,torch.tensor([[[0.,-.5],[0.,.5]]],dtype=torch.float64))
    old=cost_for(q,start,points,normal)
    angle=.71;rot=torch.tensor([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]],dtype=torch.float64)
    shift=torch.tensor([1024.,-512.],dtype=torch.float64)
    newcenter=center.clone();newcenter[:,:2]=shift
    newhinge=hinge.clone();newhinge[:,:2]=hinge[:,:2]@rot.T+shift
    newnormal=normal.clone();newnormal[:,:2]=normal[:,:2]@rot.T
    newpoints=frame_ray_origins(newcenter,newhinge,newnormal)
    torch.testing.assert_close(newpoints,points@rot.T+shift)
    newstart=start.clone();newstart[:,:2]=start[:,:2]@rot.T+shift;newstart[:,2]+=angle
    new=cost_for(q,newstart,newpoints,newnormal)
    torch.testing.assert_close(old.distance(torch.tensor([0]),start),new.distance(torch.tensor([0]),newstart))


def test_certified_route_optimizer_reduces_ray_cost_without_moving_goal():
    q=checker([((10.,10.,.5),(.1,.1,.1))],half=(.45,.18,.1))
    start=torch.tensor([[-.7,0.,0.]],dtype=torch.float64)
    goal=torch.tensor([[1.2,0.,math.pi/3]],dtype=torch.float64)
    routes=goal[:,None].expand(-1,64,-1).clone()
    cost=cost_for(q,start)
    before,_=cost.score(torch.tensor([0]),start,routes)
    improved,stats=improve_traversal_routes(q,torch.tensor([0]),start,routes,cost)
    torch.testing.assert_close(improved[:,-1],goal.float().double())
    assert stats['ray_path_cost']<before
    assert route_is_clear(q,torch.tensor([0]),start,improved).item()
    # The winner starts by translating at its original yaw.
    assert abs(float(improved[0,0,2]))<1e-8


def test_batched_optimization_preserves_each_owners_goal_and_clearance():
    q=checker([((10.,10.,.5),(.1,.1,.1))],half=(.45,.18,.1),count=3)
    start=torch.tensor([[-.7,0.,0.]]*3,dtype=torch.float64)
    goal=torch.tensor([[1.2,0.,math.pi/3],[1.2,0.,-math.pi/3],[1.2,0.,0.]],dtype=torch.float64)
    routes=goal[:,None].expand(-1,64,-1).clone()
    cost=cost_for(q,start,
        points=torch.tensor([[[0.,-.5],[0.,.5]]],dtype=torch.float64).expand(3,-1,-1),
        forward=torch.tensor([[1.,0.,0.]],dtype=torch.float64).expand(3,-1))
    owners=torch.arange(3)
    before,_=cost.score(owners,start,routes)
    after,stats=improve_traversal_routes(q,owners,start,routes,cost)
    torch.testing.assert_close(after[:,-1],goal.float().double())
    assert (stats['ray_path_cost']<=before+1e-8).all()
    assert (stats['ray_path_cost'][:2]<before[:2]).all()
    assert route_is_clear(q,owners,start,after).all()
