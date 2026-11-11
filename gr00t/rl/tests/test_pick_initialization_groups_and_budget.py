import pytest
import torch
from gr00t.rl.pick.admission_schedule import AdmissionSchedule
from gr00t.rl.pick.settled_poses.initialization import SelectedSettledClasses
from gr00t.rl.pick.settled_poses import catalog, sampling

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_group_members_pass_but_other_group_fails(monkeypatch,device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    classes=[dict(class_id=i,up_native=n) for i,n in enumerate([[0,0,1],[0,1,0],[0,0,-1],[0,-1,0]])]
    entry=dict(catalog_id='fixture',classes=classes)
    review=dict(sampling_id='review',groups=[dict(group_id='one',class_ids=[0,1]),dict(group_id='two',class_ids=[2,3])])
    monkeypatch.setattr(catalog,'reviewed_entry',lambda name:entry)
    monkeypatch.setattr(sampling,'sampling_for_asset',lambda a,e:review)
    selected=dict(up_native=[0,0,1],angle_tolerance_deg=15,catalog_id='fixture',sampling_id='review',group_id='one')
    episodes=[dict(asset=dict(name='fixture',randomization=dict(settled_pose=selected)))]*4
    check=SelectedSettledClasses(episodes,device)
    angles=torch.tensor([0,90,180,270],device=device)*torch.pi/180
    states=torch.zeros(4,13,device=device);states[:,3]=(angles/2).cos();states[:,4]=(angles/2).sin()
    assert check.checks(states)[0].tolist()==[True,True,False,False]
    review['groups'][0]['class_ids']=[0,1,2,3]
    check=SelectedSettledClasses(episodes,device)
    assert check.checks(states)[0].all()

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_total_budget_counts_rechecks_and_failed_proposals(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    s=AdmissionSchedule(2,device,max_checks=4)
    rows=torch.tensor([0,1],device=device);false=torch.zeros(2,device=device,dtype=torch.bool)
    s.finish(rows,false) # physical check 1
    s.proposals(rows,torch.tensor([False,True],device=device)) # row 0 proposal failure 2
    s.finish(torch.tensor([1],device=device),torch.tensor([True],device=device)) # row 1 physical check 2
    s.proposals(torch.tensor([0],device=device),torch.tensor([False],device=device)) # row 0 failure 3, final reserved
    assert s.check_count.tolist()==[3,2]
    assert s.exhausted.tolist()==[True,False]
    row=torch.tensor([1],device=device)
    s.finish(row,torch.tensor([True],device=device)) # recheck 3
    s.finish(row,torch.tensor([True],device=device)) # recheck 4
    assert s.check_count.tolist()==[3,4]

@pytest.mark.parametrize('proposal_available',[True,False])
def test_driver_history_cannot_bypass_total_budget(monkeypatch,tmp_path,proposal_available):
    import copy,json
    from gr00t.rl.tests.test_pick_task_initialization import fixture
    from gr00t.rl.pick import task_initialization as initial
    from gr00t.rl.pick.basket import NoValidBasketLayout
    runner,episode,calls,resets=fixture(monkeypatch,layout_valid=False)
    def resample(*args,**kwargs):
        if not proposal_available:raise NoValidBasketLayout('No placement',{})
        return {0:copy.deepcopy(episode)}
    monkeypatch.setattr(initial,'resample_basket_payloads',resample)
    _,_,_,checks,_=initial.admit_pick_batch(runner,[episode],[object()],tmp_path)
    history=json.loads((tmp_path/'seed_1700/initial_attempts.json').read_text())
    assert len(history)==7  # One of the eight checks is reserved for final revalidation.
    assert not checks[0]['accepted']
    assert len(resets)==(7 if proposal_available else 1)
