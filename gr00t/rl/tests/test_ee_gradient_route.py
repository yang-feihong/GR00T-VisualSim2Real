from gr00t.rl.auto_open import gripper_soft_region
from types import SimpleNamespace as NS
import torch
from gr00t.rl.auto_open import ee_gradient_route as module




def test_soft_scene_excludes_panel_without_dropping_room_or_handle():
    import torch
    room=object();frame=object();panel=object();hardware=object()
    scene=NS(room=room,mesh_groups=[(1,panel),(0,frame)],box_groups=[(1,None,None,None),(0,None,None,None)])
    lever=NS(_ee_soft_target_geometries=[hardware],root_target_indices=torch.tensor([0]),pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]]))
    result=gripper_soft_region.soft_scene(scene,1,lever)
    assert result.room is room
    assert result.mesh_groups[0]==(0,frame)
    assert result.mesh_groups[-1][1].geometries==[hardware]
    assert all(index!=1 for index,*_ in result.box_groups)
    assert scene.mesh_groups==[(1,panel),(0,frame)]
