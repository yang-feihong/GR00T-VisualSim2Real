"""A preference change must not shift the scene raster relative to the start."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.robot_control.collision_proxy import LayeredProxy
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_start_anchored_lattice_preserves_shared_scene_cells(device):
    if device=='cuda'and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],device=device,dtype=torch.float64)
    anchor=signs.new_tensor([1000.,-900.]);scene=BoxSceneCollision(
        torch.cat((anchor+anchor.new_tensor([.3,.2]),anchor.new_tensor([.4])))[None,None],
        torch.eye(3,device=device,dtype=torch.float64)[None,None],signs.new_tensor([.1,.1,.3])[None,None])
    checker=NS(corners=(signs*.1)[None,None],height=signs.new_tensor([.5]),proxy_ground_z=signs.new_tensor([0.]),obstacles=scene)
    start=torch.cat((anchor,anchor.new_tensor([0.])))[None];rows=torch.tensor([0],device=device)
    goal1=start+start.new_tensor([[1.,.11,0.]]);goal2=start+start.new_tensor([[-.015,.16,0.],[1.,.21,0.]])
    a=LayeredProxy(checker,rows,start,goal1,align_grid=True);b=LayeredProxy(checker,rows,start,goal2,align_grid=True)
    shift=((a.low-b.low)/a.cell).round().long();torch.testing.assert_close((a.low-b.low)/a.cell,shift.to(a.low),atol=1e-5,rtol=0)
    # Compare the same physical scene cells, safely inside both finite windows.
    x0,y0=35,35;dx,dy=map(int,shift)
    torch.testing.assert_close(a.fields[:,:,y0:y0+20,x0:x0+20],b.fields[:,:,y0+dy:y0+dy+20,x0+dx:x0+dx+20],atol=1e-6,rtol=0)
