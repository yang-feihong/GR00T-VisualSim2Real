from types import SimpleNamespace as NS
import numpy as np,torch,warp as wp
import pytest
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA is required for red-volume queries")
from scipy.spatial import ConvexHull
from gr00t.rl.auto_open.ee_red_boxes_gpu import PackedRedBoxScene

def box_scene():
 body=torch.zeros(3,2,13,device='cuda',dtype=torch.float64);body[...,3]=1;body[:,1,:3]=torch.tensor([[-928.,384.,.8],[0.,0.,0.],[384.,-928.,.8]],device='cuda')
 centers=torch.zeros(3,1,3,device='cuda',dtype=torch.float64);axes=torch.eye(3,device='cuda')[None,None].expand(3,1,3,3).clone();half=torch.tensor([.02,.03,.04],device='cuda')[None,None].expand(3,1,3).clone()
 return NS(room=None,mesh_groups=[],box_groups=[(1,centers,axes,half)],body=body)
def query(scene,p,half,owner=0):
 p=torch.tensor(p,device='cuda',dtype=torch.float64);q=torch.zeros(*p.shape[:-1],4,device='cuda');q[...,0]=1;c=torch.zeros(*p.shape[:-1],1,3,device='cuda');h=torch.tensor(half,device='cuda').expand_as(c).contiguous()
 return PackedRedBoxScene(scene,torch.tensor(owner,device='cuda')).overlap(p,q,c,h,[1.,0.,0.,0.])

def test_analytic_overlap_depth_and_witness_at_large_origin():
 scene=box_scene();origin=scene.body[0,1,:3].cpu().numpy()
 gap,n,w=query(scene,(origin+np.array([[.026,.01,.001],[.024,.01,.001],[.01,.01,.001]])).tolist(),[.005,.005,.005])
 assert torch.allclose(gap.flatten(),gap.new_tensor([.001,-.001,-.015]),atol=2e-6)
 assert torch.allclose(n.reshape(-1,3),n.new_tensor([[1.,0.,0.]]).expand(3,3),atol=1e-6)
 assert torch.allclose(w[...,0],w.new_full(w[...,0].shape,-.005),atol=1e-6)

def mesh_scene(vertices,faces):
 mesh=wp.Mesh(points=wp.array(np.array(vertices,dtype=np.float32),dtype=wp.vec3,device='cuda'),indices=wp.array(np.array(faces,dtype=np.int32).flatten(),dtype=wp.int32,device='cuda'),support_winding_number=True)
 group=NS(geometries=[NS(mesh=mesh)],scene_indices=torch.tensor([0],device='cuda'),origins=torch.tensor([[-928.,384.,.8]],device='cuda',dtype=torch.float64),orientations=None)
 return NS(room=group,mesh_groups=[],box_groups=[])
def test_thin_triangle_crossing_and_tiny_enclosed_triangle_are_penalized():
 # No vertex of the large triangle is in the red box; its interior crosses it.
 for vertices in [[[-.10,-.10,0.],[.10,-.10,0.],[0.,.10,0.]],[[-.001,-.001,0.],[.001,-.001,0.],[0.,.001,0.]]]:
  scene=mesh_scene(vertices,[[0,1,2]])
  gap,n,w=query(scene,[[-928.,384.,.807]],[.01,.01,.01])
  assert gap.item()<-.0029
  assert n[...,2].item()>.99

def test_fully_contained_red_box_in_closed_mesh_is_penalized():
 v=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]],dtype=np.float32);hull=ConvexHull(v);faces=hull.simplices.copy()
 for i,face in enumerate(faces):
  a,b,c=v[face]
  if np.dot(np.cross(b-a,c-a),hull.equations[i,:3])<0:faces[i]=face[[0,2,1]]
 scene=mesh_scene(v,faces);gap,n,w=query(scene,[[-927.98,384.,.8]],[.005,.005,.005])
 assert gap.item()<-.079
 assert n[...,0].item()>.99

