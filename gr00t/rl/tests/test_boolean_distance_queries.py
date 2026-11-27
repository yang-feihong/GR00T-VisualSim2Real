import torch
from gr00t.rl.tests.test_unified_scene_distance import geometry,corners
from gr00t.rl.robot_control.scene_collision import DistanceScene,CompositeSceneCollision,paired_scene_clear
from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
from gr00t.rl.robot_control.scene_collision import SelectedScene
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture

def test_boolean_and_identified_geometry_queries_agree(geometry):
 _,mesh,box=geometry;grasp=GraspScene.__new__(GraspScene);grasp.room=mesh;grasp.mesh_groups=[(0,mesh)];grasp.box_groups=[]
 for scene in [mesh,box,grasp,CompositeSceneCollision([grasp,box]),DistanceScene(grasp),SelectedScene(grasp,torch.tensor([0])),DistanceScene(grasp)]:
  for x in [.095,.06,.005]:
   for yaw in [0,30,45,90]:
    c=corners(x,yaw);rows=torch.tensor([0]);margin=c.new_tensor([.05,.05,.025]);p,s=paired_scene_clear(scene,rows,c,margin,distance_margin=True)
    assert torch.equal(scene.clear_distance_margin(rows,c,margin,return_pairs=False),s&p.all(-1))
class CountingScene:
 def __init__(self):self.paired=0;self.boolean=0
 def clear(self,rows,corners,margin):
  self.boolean+=1;return corners[...,0].mean(-1)>0
 def clear_pairs(self,rows,corners,margin):
  self.paired+=1;clear=corners[...,0].mean(-1)>0;return torch.stack((clear,torch.ones_like(clear)),-1),torch.ones_like(clear)
def test_no_initial_contact_uses_boolean_rejection_with_same_result():
 scene=CountingScene();rows=torch.tensor([0]);c=torch.ones(1,1,8,3);m=torch.zeros(3);d=SceneContactDeparture(scene,rows,c,m,4);d.boolean_when_no_contacts=True
 p,s=d._query(rows,-c,m);assert not bool((s&p.all(-1)).all());assert scene.paired==1 and scene.boolean==1

def test_inherited_contacts_keep_identified_query_and_grace():
 scene=CountingScene();rows=torch.tensor([0]);c=-torch.ones(1,1,8,3);m=torch.zeros(3);d=SceneContactDeparture(scene,rows,c,m,4);d.boolean_when_no_contacts=True
 assert d.screen(rows,c,m,torch.tensor([.2])).all()
 assert not d.screen(rows,c,m,torch.tensor([1.1])).all()
 assert scene.boolean==0 and scene.paired==3
