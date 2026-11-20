import torch
from gr00t.rl.pick.grasp_sampling import uniform_pose_grid,sampling_base_indices,sampling_shells,grasp_bases,grid_orientations
from gr00t.rl.pick.pregrasp_search import wrist_deviation

def test_common_sparse_rule_has_only_geometric_chart_identity():
 ref=torch.zeros(1,dtype=torch.float64);grid=uniform_pose_grid(ref);ids=sampling_base_indices(ref)
 assert grid.shape==(686,4)
 assert [(ids==i).sum().item() for i in range(4)]==[305,127,127,127]
 for i in range(4):
  tuples=grid[ids==i];assert tuples.unique(dim=0).shape==tuples.shape
  for axis in range(4):
   reflected=tuples.clone();reflected[:,axis]*=-1
   assert set(map(tuple,reflected.tolist()))==set(map(tuple,tuples.tolist()))
 assert sampling_shells(ref).max()==4

def test_admission_depends_on_geometry_and_mode_not_seed():
 ref=torch.zeros(4,13,dtype=torch.float64);ref[:,3]=1;obj=ref.clone();obj[:,0]=1
 profile=dict(top_allowed=torch.tensor([True,True,False,False]),direction_sensitive=torch.tensor([False,True,False,True]),direction_sensitive_two_axis=torch.tensor([False,True,False,False]),top_long_axis_graspable_size=torch.ones(4,dtype=torch.bool),top_short_axis_graspable_size=torch.ones(4,dtype=torch.bool))
 q=ref[:,3:7].clone();bases,count=grasp_bases(dict(root_states=ref,object_state=obj),q,profile)
 assert count.tolist()==[4,4,1,2]
 q0=bases[:1,0];angle=wrist_deviation(bases[:1,:2],q0)
 torch.testing.assert_close(angle,angle.new_tensor([[0.,torch.pi]]),atol=1e-12,rtol=0)

def test_per_candidate_chart_rotations_equal_separate_chart_calls():
 ref=torch.zeros(1,dtype=torch.float64);grid=uniform_pose_grid(ref);ids=sampling_base_indices(ref)
 half=ref.new_tensor([0.,torch.pi/2,torch.pi/4,-torch.pi/4]);base=torch.stack((half.cos(),half*0,half*0,half.sin()),-1)[None]
 from gr00t.rl.robot_control.planning_geometry import _quat_rotate
 frame=torch.stack([_quat_rotate(base,ref.new_tensor(axis)) for axis in [[1.,0,0],[0,1.,0],[0,0,1.]]],-1)
 q=grid_orientations(base[:,ids],frame[:,ids],grid)
 for i in range(4):
  mask=ids==i;single=grid_orientations(base[:,i],frame[:,i],grid[mask])
  torch.testing.assert_close(q[:,mask],single)
