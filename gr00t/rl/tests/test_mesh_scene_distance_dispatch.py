import math
import pytest
import numpy as np
import torch
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
from gr00t.rl.auto_open.joint_grasp_scene import GraspScene

@pytest.mark.parametrize("component",["room","door"])
def test_rotated_robot_keeps_true_distance_margin_and_rejects_close_or_crossing(component):
 tri=np.array([[[0,-1,-1],[0,1,-1],[0,1,1]],[[0,-1,-1],[0,1,1],[0,-1,1]]],dtype=np.float32)
 mesh=TriangleCollision(tri,'cpu',face_groups=np.zeros(2,dtype=np.int32),group_count=1)
 group=MeshSceneCollision([mesh],torch.tensor([0]),torch.zeros(1,3,dtype=torch.float64))
 scene=GraspScene.__new__(GraspScene);scene.room=group if component=="room" else None;scene.mesh_groups=[] if component=="room" else [(0,group)];scene.box_groups=[]
 signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64);angle=math.pi/4;rot=torch.tensor([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]],dtype=torch.float64)
 shape=(signs*torch.tensor([.04,.02,.04]))@rot.T
 rows=torch.tensor([0]);margin=torch.tensor([.05,.05,.025],dtype=torch.float64)
 for x,expected in [(.095,True),(.08,False),(.02,False)]:
  corners=(shape+torch.tensor([x,0.,0.]))[None,None];pairs,strict=scene.clear_pairs(rows,corners,margin,distance_margin=True);assert bool((pairs.all(-1)&strict).all())==expected
