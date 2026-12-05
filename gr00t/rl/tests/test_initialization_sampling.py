import torch
from gr00t.rl.robot_control.initialization_sampling import rejection_sample_poses,filter_pose_candidates
from gr00t.rl.robot_control.initial_stability import settle_robot_initialization
from gr00t.rl.tests.test_auto_open_startup_settling import Runner


def test_shared_sampler_never_selects_an_unchecked_or_out_of_budget_pose():
    seen=[]
    def propose(owners,round_index,count):
        poses=torch.zeros(len(owners),count,4)
        poses[:,:,0]=torch.arange(count)+round_index*64
        return poses,torch.ones(len(owners),count,dtype=torch.bool)
    def check(owners,columns,poses):
        seen.extend(poses[:,0].tolist())
        return (owners==0)&(poses[:,0]==65)
    poses,pending=rejection_sample_poses(torch.tensor([11,12]),propose,check,max_candidates=66)
    assert poses[0,0]==65 and pending.tolist()==[1]
    assert max(seen)==65 and len(seen)==132


def test_stability_timeout_retries_only_failed_robot_then_certifies_again():
    runner=Runner(falling_until=(0,1000))
    resets=[];checks=[]
    def reset(runner,rows,attempt,capacity):
        resets.append(rows.tolist())
        runner.falling_until=(0,runner.steps)
    def certificate(env,state):
        checks.append(state['root_states'].clone())
        return torch.ones(2,dtype=torch.bool)
    state,report=settle_robot_initialization(runner,collision_check=certificate,
        reset_rows=reset,max_steps=40,max_reinitializations=1)
    assert report['ready'] and resets==[[1]] and len(checks)==2
    assert report['initialization_attempts'][0]['unstable_env_ids']==[1]


def test_basket_timeout_resamples_robot_but_payload_failure_keeps_stable_partner(monkeypatch):
    from gr00t.rl.pick import task_initialization as task
    episodes=[{'seed':0,'base_xy':[0.,0.]},{'seed':1,'base_xy':[5.,5.]}]
    seen=[]
    def robot(source,rows,geometry,attempts):
        seen.append(rows)
        return {row:{**source[row],'base_xy':[1.,2.]} for row in rows}
    monkeypatch.setattr(task,'_resample_basket_robot_proposals',robot)
    monkeypatch.setattr(task,'resample_basket_payloads',lambda source,rows,*args:{row:source[row] for row in rows})
    result=task._basket_retry_proposals(episodes,[0,1],None,torch.tensor([2,2]),None,
        {'contact_forces_w':torch.zeros(2,1,3)},torch.tensor([0,20]),torch.tensor([True,True]),torch.tensor([0]))
    assert seen==[[0]] and result[0]['base_xy']==[1.,2.] and result[1]['base_xy']==[5.,5.]
    assert episodes[0]['base_xy']==[0.,0.]
