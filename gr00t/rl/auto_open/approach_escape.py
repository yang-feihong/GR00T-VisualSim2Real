"""Symmetric lateral departure seeds within the existing approach seed bank."""
import torch
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.robot_control.scene_collision import DistanceScene

ESCAPE_DISTANCE_M = .20
ESCAPE_FRACTION = .25


def initial_body_contact(request):
    owners=torch.arange(len(request.start),device=request.start.device)
    pose=request.start.double()
    boxes=rotate_z(request.checker.corners.double(),pose[:,None,None,2])
    boxes+=torch.cat((pose[:,:2],request.state['root_states'][:,2:3].double()),-1)[:,None,None]
    return ~DistanceScene(request.fullscene).clear(owners,boxes,pose.new_tensor([.05,.05,.025])).all(-1)


def lateral_seeds(shaped,start,goals,fraction,contact):
    """Replace two slots only for contacting rows; left/right share all rules."""
    tangent=torch.stack((-start[:,2].sin(),start[:,2].cos()),-1)
    alpha=(fraction/ESCAPE_FRACTION).clamp(0,1)
    rest=((fraction-ESCAPE_FRACTION)/(1-ESCAPE_FRACTION)).clamp(0,1)
    for slot,side in ((1,1.),(2,-1.)):
        waypoint=start.clone();waypoint[:,:2]+=side*ESCAPE_DISTANCE_M*tangent
        first=torch.lerp(start[:,None],waypoint[:,None],alpha[None,:,None])
        last=torch.lerp(waypoint[:,None,None],goals[:,:,None],rest[None,None,:,None])
        path=torch.where((fraction<=ESCAPE_FRACTION)[None,None,:,None],first[:,None],last)
        shaped[:,:,slot]=torch.where(contact[:,None,None,None],path,shaped[:,:,slot])
    return shaped


def hold_departure_arm(aimed,initial,contact,fraction,goal_count,seeds):
    shaped=aimed.reshape(len(contact),goal_count,seeds,len(fraction),6)
    origin=initial.reshape_as(shaped)[:,:,:,0:1]
    hold=(contact[:,None,None,None,None]
          &((torch.arange(seeds,device=aimed.device)[None,None,:,None,None]>=1)
           &(torch.arange(seeds,device=aimed.device)[None,None,:,None,None]<=2))
          &(fraction[None,None,None,:,None]<=ESCAPE_FRACTION))
    return torch.where(hold,origin,shaped).reshape_as(aimed)
