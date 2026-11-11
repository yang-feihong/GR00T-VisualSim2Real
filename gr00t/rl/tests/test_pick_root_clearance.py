"""Root means the finite inner palm, not an infinite axial plane."""
import pytest,torch
from types import SimpleNamespace as NS
from gr00t.rl.pick import root_clearance as root
from gr00t.rl.pick.scene_geometry import SceneGeometry
from gr00t.rl.pick.batched_geometry import BatchedSceneGeometry

def box(device,center,half):
 lo=torch.tensor(center,device=device)-torch.tensor(half,device=device);hi=torch.tensor(center,device=device)+torch.tensor(half,device=device)
 v=torch.cartesian_prod(*[torch.stack((lo[i],hi[i])) for i in range(3)])
 from scipy.spatial import ConvexHull
 f=torch.tensor(ConvexHull(v.cpu().numpy()).simplices.copy(),device=device)
 # Orient convex faces outward for the inside-root test.
 triangles=v[f];n=torch.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0],dim=-1);flip=(n*(triangles.mean(1)-v.mean(0))).sum(-1)<0
 f[flip]=f[flip][:,[0,2,1]]
 return SceneGeometry(v,f,device=device)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_finite_root_uses_surface_distance_and_catches_true_near_contact(monkeypatch,device):
 t=lambda x:torch.tensor(x,device=device,dtype=torch.float32)
 r=t([[[.032,-.015,-.015],[.032,.015,-.015],[.032,.015,.015]],[[.032,-.015,-.015],[.032,.015,.015],[.032,-.015,.015]]])
 monkeypatch.setattr(root,'root_surface_triangles',lambda _:r)
 meshes=[box(device,[.046,0,0],[.01,.01,.01]),box(device,[.044,0,.06],[.01,.01,.01]),box(device,[.066,0,0],[.01,.01,.01])]
 target=BatchedSceneGeometry(meshes,torch.arange(3,device=device),t([[0,0,0]]).expand(3,-1).clone());pos=t([[0,0,0]]).expand(3,1,-1).clone();q=t([1,0,0,0]).expand(3,1,-1)
 gap=root.root_surface_clearance(target,pos,q,maximum_distance_m=.1)[:,0]
 expected=t([.004,(.002**2+.035**2)**.5,.024])
 torch.testing.assert_close(gap,expected,atol=2e-6,rtol=0)
 # The second target has only2mm axial separation yet35mm real clearance.
 assert gap[0]<.006 and gap[1]>.006
 mask=torch.tensor([[False],[True],[True]],device=device)
 capped=root.root_surface_clearance(target,pos,q,query_mask=mask)
 torch.testing.assert_close(capped,t([[.0061]]).expand(3,1),atol=1e-7,rtol=0)
 # Common rigid transformation must preserve all clearances.
 from gr00t.rl.auto_open.planning_geometry import _quat_rotate
 turn=t([2**-.5,0,0,2**-.5]).expand(3,-1);shift=t([10,-20,.3]).expand(3,-1)
 target.origins=shift;target.orientations=turn
 transformed=root.root_surface_clearance(target,shift[:,None],turn[:,None],maximum_distance_m=.1)[:,0]
 torch.testing.assert_close(transformed,gap,atol=3e-6,rtol=0)

def test_root_predicate_preserves_environment_tie_break_when_safe(monkeypatch):
 collision=NS(gripper_pose_clearance=lambda *a,**k:torch.tensor([[.08,.09]]))
 scene=root.RootCheckedScene(object(),object())
 monkeypatch.setattr(root,'root_surface_clearance',lambda *a,**k:torch.tensor([[.005,.007]]))
 result=root.RootCheckedCollision(collision).gripper_pose_clearance(scene,torch.zeros(1,2,3),torch.zeros(1,2,4),torch.zeros(1,2))
 torch.testing.assert_close(result,torch.tensor([[.005,.09]]))
