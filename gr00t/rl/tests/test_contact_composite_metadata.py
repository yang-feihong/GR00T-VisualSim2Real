"""Composite room metadata must not erase a task body's start allowance."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.robot_control.contact_regions import authored_obstacle_bounds, authored_obstacle_bodies
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture


def mesh(bounds):
    p=[];idx=[];groups=[]
    for i,(lo,hi) in enumerate(bounds):
        p.extend([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        idx.extend([8*i+j for j in (0,1,2,1,2,3,4,5,6,5,6,7)])
        groups.extend([i]*4)
    return NS(points=torch.tensor(p,dtype=torch.float64),indices=torch.tensor(idx),face_groups=torch.tensor(groups),group_count=len(bounds))


def fixture():
    a=mesh([([10.,10.,10.],[11.,11.,11.])]);b=mesh([([12.,12.,12.],[13.,13.,13.])])
    composite=NS(components=(a,b),group_count=2)
    origins=torch.zeros(1,3,dtype=torch.float64);owners=torch.tensor([0])
    room=MeshSceneCollision([composite],owners,origins)
    panel=MeshSceneCollision([mesh([([-1.,-1.,-1.],[0.,0.,1.]),([-1.,0.,-1.],[0.,1.,1.])])],owners,origins)
    body=torch.zeros(1,2,7,dtype=torch.float64);body[...,3]=1
    return NS(room=room,mesh_groups=[(1,panel)],box_groups=[],body=body)


def test_shared_room_keeps_component_column_order_and_task_body_identity():
    scene=fixture();rows=torch.tensor([0])
    bounds=authored_obstacle_bounds(scene,rows);bodies=authored_obstacle_bodies(scene,rows)
    assert bounds is not None and bodies is not None
    torch.testing.assert_close(bounds[0,:2,0],torch.tensor([[10.,10.,10.],[12.,12.,12.]],dtype=torch.float64))
    assert bodies.tolist()==[[0,1,3,3]]
    assert bounds.shape==(1,4,2,3)


def boxes(x,y):
    signs=torch.tensor([[a,b,c] for a in(-1,1) for b in(-1,1) for c in(-1,1)],dtype=torch.float64)
    return torch.tensor([[[x+.001,y,0.]]],dtype=torch.float64)[...,None,:]+.001*signs


class SplitPanel:
    contact_part_bodies=torch.tensor([0])
    def __init__(self):self.source=fixture()
    def contact_obstacle_bounds(self,rows):return authored_obstacle_bounds(self.source,rows)
    def contact_obstacle_bodies(self,rows):return authored_obstacle_bodies(self.source,rows)
    def clear_pairs(self,rows,corners,margin):
        xclear=corners[...,0].amin(-1)>margin
        left=xclear|(corners[...,1].amin(-1)>margin)
        right=xclear|(corners[...,1].amax(-1)<-margin)
        room=torch.ones((*left.shape,2),dtype=torch.bool)
        return torch.cat((room,torch.stack((left,right),-1)),-1),torch.isfinite(corners).all((-1,-2))


@pytest.mark.parametrize('bad',[None,'recontact','deadline','outside','new_body'])
def test_composite_room_preserves_bounded_migration_and_original_rejections(bad):
    scene=SplitPanel();rows=torch.tensor([0]);path=[boxes(-.002,-.0041),boxes(-.001,-.0005),boxes(.01,-.0005)];dt=.02
    if bad=='new_body':
        scene.contact_obstacle_bodies=lambda rows:torch.tensor([[0,1,3,4]]).expand(len(rows),-1)
    if bad=='recontact':path+=[path[1],path[2]]
    if bad=='deadline':dt=1.
    if bad=='outside':path[1]=boxes(-.001,.05)
    history=SceneContactDeparture(scene,rows,path[0],.003,len(path))
    for t,cloud in enumerate(path):history.observe(rows,torch.tensor([t]),cloud,.003,dt)
    assert history.finish(torch.tensor([len(path)]),dt).item()==(bad is None)
