"""Independent physical-distance checks for anisotropic follow-wall margins."""
import math
import pytest
import torch
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def box(center, half, angle=0., device='cpu'):
    a = math.radians(angle)
    rotation = torch.tensor([[math.cos(a),-math.sin(a),0.],
                             [math.sin(a),math.cos(a),0.],[0.,0.,1.]],
                            device=device,dtype=torch.float64)
    signs = torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.)
                          for z in (-1.,1.)],device=device,dtype=torch.float64)
    return (signs*signs.new_tensor(half))@rotation.T+signs.new_tensor(center),rotation


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_plane_distance_is_independent_of_robot_and_wall_yaw(device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    for wall_yaw in (0,23,73):
        _,wall_axes=box([0,0,0],[1,1,1],wall_yaw,device)
        normal=wall_axes[:,0]
        for yaw in (0,15,30,45,60,90):
            corners,_=box([0,0,.5],[.08,.06,.05],yaw,device)
            right=(corners@normal).max()
            for gap in (.049,.051,.06):
                center=normal*(right+.02+gap)+normal.new_tensor([0,0,.5])
                scene=BoxSceneCollision(center[None,None],wall_axes[None,None],
                    normal.new_tensor([.02,2,.5])[None,None])
                clear=scene.clear_distance_margin(torch.tensor([0],device=device),
                    corners[None,None],normal.new_tensor([.05,.05,.025]))
                assert bool(clear[0,0]) == (gap>.05),(wall_yaw,yaw,gap)


def test_corner_vertical_overlap_and_inactive_obstacles():
    corners,axes=box([0,0,0],[.1,.1,.1])
    centers=torch.tensor([[[.24,.24,0],[0,0,.224],[0,0,.226],
                            [.2,0,0],[0,0,0],[0,0,0]]],dtype=torch.float64)
    half=torch.full_like(centers,.1);half[0,-1]=0
    scene=BoxSceneCollision(centers,axes[None,None].expand(1,6,3,3),half)
    rows=torch.zeros(6,dtype=torch.long)
    # Each query selects one obstacle, independently.
    results=[]
    for i in range(6):
        one=BoxSceneCollision(centers[:,i:i+1],axes[None,None],half[:,i:i+1])
        results.append(bool(one.clear_distance_margin(rows[:1],corners[None,None],
            corners.new_tensor([.05,.05,.025]))[0,0]))
    assert results == [True,False,True,False,False,True]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_original_triangles_preserve_horizontal_and_vertical_distance(device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    # Two triangles cover a vertical plane. Rotate the robot, then rotate the
    # complete mesh frame, including its up axis, without changing physics.
    for yaw in (0,45,73):
        corners,_=box([0,0,.5],[.08,.06,.05],yaw,device)
        right=corners[:,0].max()
        for gap in (.049,.051,.06):
            plane=corners.new_tensor([[0,-2,-1],[0,2,-1],[0,2,2],[0,-2,2]])
            plane[:,0]=right+gap
            # Rotation about Y maps local vertical to local horizontal; the
            # adapter must still apply the margin along WORLD vertical.
            q=corners.new_tensor([[math.sqrt(.5),0,math.sqrt(.5),0]])
            from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse
            verts=_quat_rotate_inverse(q.expand(4,4),plane)
            geo=TriangleCollision(verts,device,indices=[0,1,2,0,2,3])
            scene=MeshSceneCollision([geo],torch.tensor([0],device=device),
                corners.new_zeros(1,3),q)
            got=scene.clear_distance_margin(torch.tensor([0],device=device),corners[None,None],
                corners.new_tensor([.05,.05,.025]))
            assert bool(got[0,0])==(gap>.05),(yaw,gap)
