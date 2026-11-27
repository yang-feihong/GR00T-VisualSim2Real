import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision,BoxSceneCollision,CompositeSceneCollision,DistanceScene,paired_scene_clear
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
from gr00t.rl.robot_control.scene_collision import SelectedScene

@pytest.fixture(scope='module')
def geometry():
 tri=np.array([[[0,-1,-1],[0,1,-1],[0,1,1]],[[0,-1,-1],[0,1,1],[0,-1,1]]],dtype=np.float32)
 mesh=TriangleCollision(tri,'cpu',face_groups=np.zeros(2,dtype=np.int32),group_count=1)
 primitive=MeshSceneCollision([mesh],torch.tensor([0]),torch.zeros(1,3,dtype=torch.float64))
 box=BoxSceneCollision(torch.tensor([[[-.0005,0,0]]],dtype=torch.float64),torch.eye(3,dtype=torch.float64)[None,None],torch.tensor([[[.0005,1,1]]],dtype=torch.float64))
 return mesh,primitive,box

def query(scene,c):
 p,s=paired_scene_clear(scene,torch.tensor([0]),c,torch.tensor([.05,.05,.025],dtype=torch.float64),distance_margin=True)
 return bool((p.all(-1)&s).all())

def corners(x,yaw=45):
 a=math.radians(yaw);rot=torch.tensor([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]],dtype=torch.float64)
 signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
 return ((signs*torch.tensor([.04,.02,.04]))@rot.T+torch.tensor([x,0,0]))[None,None]

@pytest.mark.parametrize('label',['door','wall','table','chair','unknown_new_object'])
def test_name_and_parent_group_do_not_change_physical_distance(geometry,label):
 _,mesh,box=geometry
 for parent in ['room','door_hardware']:
  grasp=GraspScene.__new__(GraspScene);grasp.room=mesh if parent=='room' else None;grasp.mesh_groups=[] if parent=='room' else [(0,mesh)];grasp.box_groups=[];grasp.label=label
  wrappers=[mesh,box,grasp,DistanceScene(grasp),SelectedScene(grasp,torch.tensor([0])),CompositeSceneCollision([grasp,box]),CompositeSceneCollision([box,grasp])]
  for scene in wrappers:
   scene.label=label
   for x,expected in [(.095,True),(.06,False),(.005,False)]:assert query(scene,corners(x))==expected,(label,parent,type(scene).__name__,x)

@pytest.mark.parametrize('yaw',[0,15,30,45,90])
def test_mesh_and_analytic_box_match_independent_plane_distance(geometry,yaw):
 _,mesh,box=geometry
 for x in [.095,.06,.005]:
  actual_gap=x-(abs(math.cos(math.radians(yaw)))*.04+abs(math.sin(math.radians(yaw)))*.02)
  expected=actual_gap>.05
  assert query(mesh,corners(x,yaw))==expected
  assert query(box,corners(x,yaw))==expected

def test_owner_repeat_translation_and_scene_yaw_invariance(geometry):
 base,_,_=geometry
 origins=torch.tensor([[0.,0,0],[1120.,900,0]],dtype=torch.float64);angle=math.pi/3
 q=torch.tensor([[1.,0,0,0],[math.cos(angle/2),0,0,math.sin(angle/2)]],dtype=torch.float64)
 mesh=MeshSceneCollision([base],torch.tensor([0,0]),origins,q)
 c=corners(.095).expand(2,-1,-1,-1).clone();rot=torch.tensor([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]],dtype=torch.float64);c[1]=c[1]@rot.T;c+=origins[:,None,None]
 p,s=paired_scene_clear(mesh,torch.tensor([0,1]),c,torch.tensor([.05,.05,.025]),distance_margin=True);assert (p.all(-1)&s).all()
 repeated=SelectedScene(mesh,torch.tensor([1,0,1]));p,s=paired_scene_clear(repeated,torch.tensor([0,1,2]),c[[1,0,1]],torch.tensor([.05,.05,.025]),distance_margin=True);assert (p.all(-1)&s).all()

def test_unsupported_distance_backend_is_reported_not_silently_padded():
 class Unsupported:
  def clear(self,*a):raise AssertionError('legacy padding fallback used')
 with pytest.raises(TypeError,match='physical-distance query'):query(Unsupported(),corners(.095))


def test_geometry_extraction_survives_transparent_distance_wrappers(geometry):
 from gr00t.rl.robot_control.collision_proxy import geometry_chunks
 _,mesh,box=geometry
 for primitive in [mesh,box,CompositeSceneCollision([mesh,box])]:
  expected=list(geometry_chunks(primitive))
  for wrapped in [DistanceScene(primitive),SelectedScene(DistanceScene(primitive),torch.tensor([0]))]:
   actual=list(geometry_chunks(wrapped));assert len(actual)==len(expected)
   for (ka,a),(kb,b) in zip(expected,actual):assert ka==kb;np.testing.assert_array_equal(a,b)
