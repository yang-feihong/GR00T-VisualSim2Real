"""A complete task owns the target geometry used to sample its destination."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.transfer_inputs import support_binding, validate_transfer_input
from gr00t.rl.pick.transfer_preparation import external_support_descriptor, prepare_transfer_batch


def task():
    e=dict(seed=7,scene_id='room',task_type='pick_basket',pick_operation='pick_place',
           asset=dict(name='box',size_m=[.12,.04,.05]),object_position=[1,2,.5],
           object_yaw=.2,support_z=.4,support_type='table',support_kind='furniture')
    e['external_support']=external_support_descriptor(e)
    return e


def test_cross_task_and_same_name_geometry_substitution_are_rejected(tmp_path):
    e=task();validate_transfer_input(e)
    in_place=deepcopy(e);in_place['asset']['size_m'][0]=.5
    with pytest.raises(NoValidInitialScene,match='geometry_mismatch'):validate_transfer_input(in_place)
    for field,value,reason in [('seed',8,'another_task'),('scene_id','other','another_task'),
                               ('asset',dict(name='box',size_m=[.04,.04,.12]),'geometry_mismatch')]:
        bad=deepcopy(e);bad[field]=value
        with pytest.raises(NoValidInitialScene,match=reason):validate_transfer_input(bad)
    # Same name and dimensions are insufficient: compare baked meshes too.
    usd=tmp_path/'object.usda';usd.write_text('#usda 1.0')
    np.save(tmp_path/'collision_support.npy',np.zeros((8,3)))
    np.save(tmp_path/'collision_faces.npy',np.zeros((12,3),dtype=np.int64))
    e['asset']['usd_path']=str(usd);e['external_support']=external_support_descriptor(e)
    validate_transfer_input(e)
    np.save(tmp_path/'collision_support.npy',np.ones((8,3)))
    with pytest.raises(NoValidInitialScene,match='geometry_mismatch'):validate_transfer_input(e)


@pytest.mark.parametrize('direction',['basket','external'])
def test_complete_task_is_generated_from_seed_without_historical_episode(monkeypatch,direction):
    from gr00t.rl.pick import transfer_preparation as t
    from gr00t.rl.pick.task_config import INITIAL_ARM_NOISE_RAD, MIDDLE_PRESET
    e=task();e.pop('external_support');e.pop('task_type');e.pop('pick_operation')
    e.update(arm_preset=list(MIDDLE_PRESET), initial_arm_joints=list(MIDDLE_PRESET),
             arm_joint_noise_rad=INITIAL_ARM_NOISE_RAD)
    e.update(base_xy=[0,0],base_yaw=0.,support_semantic=dict(category='wall_corner',region_id='corner'),
        support_sampling_config=dict(category_weights=dict(wall_corner=1)))
    original=deepcopy(e);calls=[]
    def external(seeds,scenes,cache,**options):
        calls.append((seeds,options['include_distractors']))
        return {7:deepcopy(original)}
    monkeypatch.setattr(t,'prepare_external_batch',external)
    monkeypatch.setattr(t,'episode_asset_pool',lambda seed:[original['asset']])
    basket=SimpleNamespace(boxes=torch.zeros(1),source='robot')
    monkeypatch.setattr(t.BasketGeometry,'from_robot_usd',lambda **kw:basket)
    def layouts(pools,basket,seeds,config,**kw):
        assert pools[0][0]==original['asset']
        assert kw['required_target_names']==['box']
        return [([dict(asset=pools[0][0],basket_local_position=[.1,0,.15],
                       basket_local_yaw=0.,support_z_local=.1,support_type='basket')],0,{})]
    monkeypatch.setattr(t,'sample_layouts',layouts)
    actual=prepare_transfer_batch([7],Path('/scenes'),SimpleNamespace(geometry=SimpleNamespace(device='cpu')),task=direction)[7]
    validate_transfer_input(actual,task=direction)
    assert actual['asset']==original['asset']
    for key in ('arm_preset', 'initial_arm_joints', 'arm_joint_noise_rad'):
        assert actual[key] == original[key]
    assert actual['external_support']['input_binding']['target']==support_binding(original)['target']
    assert actual['external_support']['object_position']==original['object_position']
    assert actual['external_support']['support_semantic']==original['support_semantic']
    assert actual['external_support']['support_sampling_config']==original['support_sampling_config']
    assert ('support_semantic' in actual)==(direction=='external')
    assert calls==[([7],direction=='external')]
    assert original==e


def test_binding_survives_world_translation_and_scene_descriptor_roundtrip():
    from gr00t.rl.pick.tensor_planning import episode_in_world
    from gr00t.rl.pick.prepare_batch import local_episode_descriptor
    e=task();e.update(base_xy=[0.,0.],station_xy=[0.,0.])
    world=episode_in_world(e,[100.,200.,0.])
    validate_transfer_input(world)
    assert local_episode_descriptor(world)==e


def test_external_retry_uses_same_target_and_original_episode_seed(monkeypatch):
    from gr00t.rl.pick import task_initialization as admission, randomization, distractors
    from gr00t.rl.simulator.isaacsim import vlnverse_scene, scene_sources
    e=task();e['task_type']='pick_external';e['scene_usd_path']='/scenes/room/scene.usda'
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    e['support_semantic']=dict(category='wall_beside',region_id='wall')
    e['support_sampling_config']=SemanticSamplingConfig((1,2,3,4,5,6)).serialize()
    e['distractors']=[];seen=[]
    monkeypatch.setattr(scene_sources,'original_scene_path',lambda p:Path(p))
    monkeypatch.setattr(admission,'discover_vlnverse_scenes',lambda *a,**kw:[SimpleNamespace(scene_id='room')])
    def candidates(record,assets,geometry,seeds,config,**kwargs):
        assert kwargs['semantic_requests']==[e['support_semantic']]
        assert config.semantic_sampling.serialize()==e['support_sampling_config']
        seen.extend(deepcopy(assets));return [{}]
    monkeypatch.setattr(admission,'sample_candidates_batch',candidates)
    from gr00t.rl.pick import spawn_collision
    filtered=[]
    class Spawn:
        def __init__(self,*args):pass
        def filter_candidates(self,candidates,assets):filtered.append(assets)
    monkeypatch.setattr(spawn_collision,'SpawnCollision',Spawn)
    replacement={k:deepcopy(e[k])for k in ('asset','scene_id','object_position','object_yaw','support_z','support_type','support_kind')}
    replacement.update(seed=123456,object_position=[3.,4.,.6],support_z=.5)
    monkeypatch.setattr(randomization,'select_and_serialize_batch',lambda *a:([replacement],{}))
    monkeypatch.setattr(distractors,'sample_nearby_objects_batch',lambda *a,**kw:[([], {})])
    result=admission._external_resample_proposals([e],[0],SimpleNamespace(get=lambda *a:None),2)[0]
    validate_transfer_input(result,task='external')
    assert result['seed']==7
    assert result['randomization_attempt_seed']!=7
    assert seen==[e['asset']]
    assert filtered==[[e['asset']]]
    assert result['asset']==e['asset']
    assert result['external_support']['input_binding']['seed']==7
    assert result['external_support']['object_position']==[3.,4.,.6]


def test_basket_layout_cannot_silently_substitute_a_different_geometry(monkeypatch):
    from gr00t.rl.pick import transfer_preparation as t
    e=task();e.update(base_xy=[0,0],base_yaw=0.)
    monkeypatch.setattr(t,'prepare_external_batch',lambda *a,**kw:{7:deepcopy(e)})
    monkeypatch.setattr(t,'episode_asset_pool',lambda seed:[e['asset']])
    monkeypatch.setattr(t.BasketGeometry,'from_robot_usd',lambda **kw:SimpleNamespace(boxes=torch.zeros(1)))
    wrong=deepcopy(e['asset']);wrong['size_m']=[.05,.05,.12]
    monkeypatch.setattr(t,'sample_layouts',lambda *a,**kw:[([dict(asset=wrong,basket_local_position=[0,0,.15],basket_local_yaw=0.,support_z_local=.1)],0,{})])
    with pytest.raises(NoValidInitialScene,match='geometry_mismatch'):
        t.prepare_transfer_batch([7],Path('/scenes'),SimpleNamespace(geometry=SimpleNamespace(device='cpu')),task='basket')
