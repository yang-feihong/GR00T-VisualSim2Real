import pytest,torch
from gr00t.rl.envs.door.reset_sampling import sample_door_resets,NoCollisionFreeDoorReset
class Geometry:
 def local_boxes(self,joints):return None
 def collision_free(self,roots,yaw,owners,local,obstacles):return torch.ones(len(roots),dtype=torch.bool)
def test_exhaustion_retains_only_completed_rows():
 seeds=torch.tensor([10,20]);joints=torch.zeros(2,6);args=(seeds,joints,Geometry(),None,torch.ones(2),1.,(0.,0.),.545)
 with pytest.raises(NoCollisionFreeDoorReset) as capture:
  sample_door_resets(*args,extra_acceptance=lambda roots,yaw,owners: owners==0,max_candidates=64)
 error=capture.value
 assert error.accepted.tolist()==[True,False]
 assert error.pending_rows.tolist()==[1]
 assert error.poses[1].eq(0).all()
 single=sample_door_resets(seeds[:1],joints[:1],Geometry(),None,torch.ones(1),1.,(0.,0.),.545,max_candidates=64)
 torch.testing.assert_close(error.poses[:1],single,rtol=0,atol=0)
 assert 'pending_seeds=[20]' in str(error)
