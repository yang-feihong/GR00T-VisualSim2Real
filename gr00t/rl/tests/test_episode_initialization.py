"""Episode preparation must keep scenes, preserve feasible draws and expose rejection."""
import pytest
import torch
from gr00t.rl.robot_control.initialization import sample_initial_joint_positions
from gr00t.rl.vlnverse_doors.initialization import select_initialized_records


def record(scene,name):
    return dict(scene_id=scene,asset_id=scene+':'+name,atlas_label=name,scene_selection={'scene_seed':3})


def test_target_rejection_preserves_grouped_scene_and_audits_original_draw():
    a,b,c=record('A','bad'),record('A','good'),record('B','other')
    calls=[]
    def prepare(target,row,seed):
        calls.append((target['asset_id'],row,seed))
        if target['asset_id']==a['asset_id']:raise RuntimeError('No collision-free door reset after 65536 candidates')
        return torch.tensor([[1.,2.,.545,.1]])
    chosen=select_initialized_records([a,c],[a,b,c],[11,12],prepare,motion='pull')
    assert [r['asset_id'] for r in chosen]==[b['asset_id'],c['asset_id']]
    assert chosen[0]['scene_selection']==a['scene_selection']
    assert chosen[0]['robot_initialization']['rejected_targets'][0]['asset_id']==a['asset_id']
    assert chosen[1]['robot_initialization']['selection_attempts']==1
    assert 'robot_initialization' not in a
    assert calls==[(a['asset_id'],0,11),(b['asset_id'],0,11),(c['asset_id'],1,12)]


def test_exhaustion_cannot_silently_change_the_scene_or_ignore_file_errors():
    a,b=record('A','one'),record('B','other')
    def blocked(*args):raise RuntimeError('No collision-free door reset after 65536 candidates')
    with pytest.raises(RuntimeError,match='grouped scene A for seed 19'):
        select_initialized_records([a],[a,b],[19],blocked,motion='pull')
    def missing(*args):raise FileNotFoundError('missing native CAD')
    with pytest.raises(FileNotFoundError):select_initialized_records([a],[a],[19],missing,motion='pull')


def test_joint_sampling_has_identical_individual_and_batched_results():
    defaults=torch.tensor([[0.,.5],[0.,.5],[0.,.5]])
    limits=torch.tensor([[-1.,1.],[.2,.7]])
    u=torch.tensor([[0.,.25],[.7,.5],[1.,.9]])
    batched=sample_initial_joint_positions(defaults,limits,delta=.25,margin=.05,uniform=u)
    individual=torch.cat([sample_initial_joint_positions(defaults[i:i+1],limits,delta=.25,margin=.05,uniform=u[i:i+1]) for i in range(3)])
    assert torch.equal(batched,individual)
    assert (batched>=limits[:,0]+.05).all() and (batched<=limits[:,1]-.05).all()
    torch.testing.assert_close(sample_initial_joint_positions(defaults,limits,delta=0.,margin=.05,uniform=u),defaults)
