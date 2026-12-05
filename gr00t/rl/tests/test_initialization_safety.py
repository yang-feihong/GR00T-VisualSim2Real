"""Initialization uses articulated 3-D geometry, never a fixed 2-D square."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.robot_control.initialization_safety import RobotInitializationSafety, initialization_margin
from gr00t.rl.robot_control.triangle_collision import TriangleCollision


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA'))])
def test_near_wall_acceptance_tracks_yaw_and_height(device):
    # A long thin robot fits alongside the wall but intersects it when turned.
    wall=torch.tensor([[0.,-2.,0.],[0.,2.,0.],[0.,2.,2.],[0.,-2.,2.]],device=device)
    room=TriangleCollision(wall[torch.tensor([[0,1,2],[0,2,3]],device=device)],device)
    model=SimpleNamespace(half=torch.tensor([[.35,.10,.10]],device=device),
        local_boxes=lambda q:(q.new_zeros(len(q),1,3),torch.eye(3,device=device)[None,None].expand(len(q),1,3,3)))
    received=[]
    def clear(owners,corners,margin):
        received.append(margin)
        return room.clear(corners,margin=margin)
    safety=RobotInitializationSafety.from_model(model,torch.zeros(1,1,device=device),clear)
    roots=torch.tensor([[.15,0.,.55],[.15,0.,.55],[.105,0.,.55],[.15,0.,2.5]],device=device)
    yaw=torch.tensor([torch.pi/2,0.,torch.pi/2,0.],device=device)
    owner=torch.zeros(4,dtype=torch.long,device=device)
    assert safety.room_clear(roots,yaw,owner).tolist()==[True,False,False,True]
    for i in range(4):
        assert safety.room_clear(roots[i:i+1],yaw[i:i+1],owner[i:i+1]).item()==[True,False,False,True][i]
    torch.testing.assert_close(received[0],received[0].new_tensor([.01,.01,.005]))


def test_ground_penetration_is_rejected_for_nonfoot_bodies():
    corners=torch.tensor([[[[-.1,-.1,-.2],[.1,.1,.2]]]],dtype=torch.float64)
    safe=RobotInitializationSafety(corners,lambda rows,boxes,margin:torch.ones(boxes.shape[:2],dtype=torch.bool),
        ground_z=torch.zeros(1),nonfoot=torch.tensor([True]))
    assert safe.room_clear(torch.tensor([[0.,0.,.1],[0.,0.,.3]]),torch.zeros(2),torch.zeros(2,dtype=torch.long)).tolist()==[False,True]
