import math,copy,json
import pytest
import torch
from gr00t.rl.pick import task_initialization as initial
from gr00t.rl.tests.test_pick_task_initialization import fixture

@pytest.mark.parametrize('physical_valid',[True,False])
def test_wrong_group_uses_final_pose_only_if_other_conditions_pass(monkeypatch,tmp_path,physical_valid):
 runner,episode,calls,resets=fixture(monkeypatch,layout_valid=physical_valid)
 class DifferentGroup:
  def __init__(self,episodes,device):pass
  def checks(self,state):return torch.zeros(len(state),dtype=torch.bool),torch.full((len(state),),81.)
 monkeypatch.setattr(initial,'SelectedSettledClasses',DifferentGroup)
 monkeypatch.setattr(initial,'resample_basket_payloads',lambda *a,**kw:{0:copy.deepcopy(episode)})
 _,_,_,checks,_=initial.admit_pick_batch(runner,[episode],[object()],tmp_path,attempts=3)
 history=json.loads((tmp_path/'seed_1700/initial_attempts.json').read_text())
 assert len(history)==3
 assert not history[0]['accepted'] and not history[1]['accepted']
 assert checks[0]['accepted'] is physical_valid
 assert checks[0]['checks']['selected_settled_pose_group_matched_or_final_pose']
 v=checks[0]['initial_acceptance_values']
 assert not v['selected_settled_pose_group_matched']
 assert v['settled_pose_retry_fallback_allowed']
 assert v['payload_stability_position_limit_m']==pytest.approx(.01)
 assert v['payload_stability_orientation_limit_rad']==pytest.approx(math.radians(1))

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_target_and_distractor_one_degree_one_cm_window(monkeypatch,tmp_path,device):
 if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
 observed=[];base=initial.TensorStabilityWindow
 def capture(*args,**kwargs):
  observed.append(kwargs);return base(*args,**kwargs)
 monkeypatch.setattr(initial,'TensorStabilityWindow',capture)
 runner,episode,*_=fixture(monkeypatch,layout_valid=True)
 initial.admit_pick_batch(runner,[episode],[object()],tmp_path)
 window=base(2,device,**observed[0]);ids=torch.arange(2,device=device)
 for i in range(15):
  pos=torch.zeros(2,3,device=device);pos[:,0]=.005*(i%2)
  angles=torch.tensor([.8,1.2],device=device)*math.pi/180*(i%2)
  q=torch.zeros(2,4,device=device);q[:,0]=(angles/2).cos();q[:,3]=(angles/2).sin()
  ok,_,_=window.update({'ee_pos':pos,'ee_orn':q},ids)
 assert ok.tolist()==[True,False]
