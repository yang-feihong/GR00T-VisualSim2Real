"""Asset review owns pose discovery; runtime only selects and validates classes."""
import json
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from gr00t.rl.pick.settled_poses import catalog
from gr00t.rl.pick.settled_poses.initialization import SelectedSettledClasses
from gr00t.rl.pick.settled_poses import sampling
from gr00t.rl.pick.object_admission import target_admission


def test_published_review_complete_and_dice_has_six_faces():
    data=json.loads(catalog.REGISTRY.read_text())
    assert data['protocol']==catalog.PROTOCOL
    dice=data['assets']['062_dice']
    assert len(dice['classes'])==6
    normals=np.array([c['up_native'] for c in dice['classes']])
    assert set(np.argmax(abs(normals),1)*2+(normals[np.arange(6),np.argmax(abs(normals),1)]>0))==set(range(6))
    for entry in data['assets'].values():
        assert entry['measurement_complete']
        assert 0<entry['stable_trials']<=entry['physics_trials']
        assert sum(c['observed_trials'] for c in entry['classes'])==entry['stable_trials']
        for c in entry['classes']:
            r=np.array(c['rotation']);np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-5)
            assert c['gravity_span_deg']<=2 and c['position_span_m']<=.002


def test_classes_uniform_even_when_observation_frequency_differs(monkeypatch):
    rotations=Rotation.from_euler('x',[0,90,180,270],degrees=True).as_matrix()
    groups=[dict(class_id=i,rotation=r.tolist(),up_native=r[2].tolist(),observed_trials=1 if i else 1000) for i,r in enumerate(rotations)]
    monkeypatch.setattr(catalog,'classes_for_asset',lambda a:dict(classes=groups,catalog_id='fixture'))
    monkeypatch.setattr(sampling,'sampling_for_asset',lambda a,e:dict(sampling_id='fixture',groups=[dict(group_id=str(i),label=str(i),class_ids=[i],probability=.25) for i in range(4)]))
    rng=np.random.default_rng(41);counts=np.zeros(4,int)
    for _ in range(4000):
        _,meta=catalog.sample_class({},rng,[1,1,1]);counts[meta['class_id']]+=1
        assert meta['probability']==.25
    assert np.max(abs(counts-1000))<100


def test_missing_or_changed_review_fails_before_sampling(tmp_path,monkeypatch):
    with pytest.raises(catalog.MissingSettledPoseCatalog):catalog.classes_for_asset({'name':'new'},tmp_path/'none.json')
    path=tmp_path/'registry.json';path.write_text(json.dumps({'protocol':catalog.PROTOCOL,'assets':{'new':{'classes':[{}],'measurement_complete':True,'source_fingerprint':'old'}}}))
    from gr00t.rl.pick.object_benchmark import protocol
    monkeypatch.setattr(protocol,'source_fingerprint',lambda a:'new')
    with pytest.raises(catalog.MissingSettledPoseCatalog,match='changed'):catalog.classes_for_asset({'name':'new'},path)


def test_physical_count_not_capped_benchmark_count_controls_admission(monkeypatch):
    result=dict(measurement_complete=True,selected_pose_count=3,planned_trials=48,completed_trials=48,comfortable_attempts=40,complete_successes=34,native_size_m=[.03,.04,.1],source_fingerprint='a')
    entry=dict(classes=[{}]*4,catalog_id='x',source_fingerprint='a')
    monkeypatch.setattr(catalog,'reviewed_entry',lambda name:entry)
    assert target_admission({'name':'object'},registry={'object':result})['eligible']
    entry['classes']=[{}]*3
    assert not target_admission({'name':'object'},registry={'object':result})['eligible']


def test_scaled_baked_pose_world_gravity_check_is_vectorized(monkeypatch):
    r=Rotation.from_euler('xy',[90,0],degrees=True).as_matrix()
    entry={'classes':[dict(class_id=0,rotation=r.tolist(),up_native=r[2].tolist())],'catalog_id':'fixture'}
    monkeypatch.setattr(catalog,'classes_for_asset',lambda a:entry)
    monkeypatch.setattr(sampling,'sampling_for_asset',lambda a,e:dict(sampling_id='fixture',groups=[dict(group_id='one',label='one',class_ids=[0],probability=1.)]))
    scale=[.92,1.06,1.02];rotation,selected=catalog.sample_class({},np.random.default_rng(1),scale)
    selected.pop('group_id')  # Explicit legacy descriptor retains the fine-class check.
    episodes=[{'asset':{'randomization':{'canonical_rotation':rotation,'scale_xyz':scale,'settled_pose':selected}}}]*3
    check=SelectedSettledClasses(episodes,'cpu');state=torch.zeros(3,13);state[:,3]=1
    # A world yaw preserves the supported class; a 90-degree tip changes it.
    q=Rotation.from_euler('z',45,degrees=True).as_quat();state[1,3:7]=torch.tensor(q[[3,0,1,2]])
    q=Rotation.from_euler('x',90,degrees=True).as_quat();state[2,3:7]=torch.tensor(q[[3,0,1,2]])
    ok,angle=check.checks(state)
    assert ok.tolist()==[True,True,False]
    assert float(angle[2])>80


def test_runtime_uses_review_catalog_without_geometric_discovery(monkeypatch):
    import trimesh
    from gr00t.rl.pick.asset_library import installed_assets,variant_parameters
    assets={a['name']:a for a in installed_assets()}
    if '062_dice' not in assets:pytest.skip('Native assets not installed')
    def forbidden(*args,**kwargs):raise AssertionError('Runtime must not discover resting faces')
    monkeypatch.setattr(trimesh.Trimesh,'compute_stable_poses',forbidden)
    counts=np.zeros(6,int)
    for seed in range(600):
        p=variant_parameters(assets['062_dice'],seed)
        assert p==variant_parameters(assets['062_dice'],seed,placement_profile='basket')
        assert p['settled_pose']['class_count']==6
        counts[p['settled_pose']['class_id']]+=1
    assert np.max(abs(counts-100))<35


def test_all_sampling_reviews_partition_classes_without_changing_admission():
    data=json.loads(catalog.REGISTRY.read_text())['assets']
    policy=json.loads(sampling.PATH.read_text())
    assert set(policy['assets'])==set(data)
    for name,entry in data.items():
        review=sampling.sampling_for_asset({'name':name},entry)
        sampling.validate_partition(entry,review['groups'])
        total=sum(g['probability']/len(g['class_ids']) for g in review['groups'] for _ in g['class_ids'])
        assert abs(total-1)<1e-12
    assert [len(g['class_ids']) for g in policy['assets']['040_large_marker']['groups']]==[1,8]
    assert [len(g['class_ids']) for g in policy['assets']['005_tomato_soup_can']['groups']]==[1,1,13]
    assert [len(g['class_ids']) for g in policy['assets']['extwin_bottle_001']['groups']]==[1,10]
    assert len(policy['assets']['058_golf_ball']['groups'])==1
    from gr00t.rl.pick.object_admission import benchmark_registry
    assert sum(target_admission({'name':name})['eligible'] for name in benchmark_registry())==106


@pytest.mark.parametrize('name,expected',[('040_large_marker',2),('005_tomato_soup_can',3),('extwin_bottle_001',2),('058_golf_ball',1)])
def test_empirical_group_weights_not_proportional_to_fine_class_counts(name,expected):
    from collections import Counter
    entry=catalog.reviewed_entry(name)
    rng=np.random.default_rng(20261109);counts=Counter()
    for _ in range(12000):
        selected,meta=sampling.sample_member({'name':name},entry,rng)
        counts[meta['group_id']]+=1
        assert meta['group_count']==expected
        assert abs(meta['group_probability']-1/expected)<1e-12
        assert abs(meta['probability']-meta['group_probability']*meta['class_probability_within_group'])<1e-12
    assert len(counts)==expected
    assert all(abs(count/12000-1/expected)<.02 for count in counts.values())


def test_missing_or_stale_sampling_review_never_falls_back_to_fine_uniform(tmp_path):
    entry=catalog.reviewed_entry('040_large_marker')
    with pytest.raises(catalog.MissingSettledPoseCatalog):sampling.sampling_for_asset({'name':'040_large_marker'},entry,tmp_path/'missing')
    with pytest.raises(catalog.MissingSettledPoseCatalog):sampling.sampling_for_asset({'name':'040_large_marker'},{**entry,'catalog_id':'changed'})
    with pytest.raises(ValueError):sampling.validate_partition(entry,[dict(class_ids=[0,0],probability=1.)])


def test_lego_014_side_standing_and_leaning_are_distinct_groups():
    entry=catalog.reviewed_entry('073-a_lego_duplo')
    review=sampling.sampling_for_asset({'name':'073-a_lego_duplo'},entry)
    assert [g['class_ids'] for g in review['groups']]==[[0],[1],[2,3],[4,5]]
    assert [g['label'] for g in review['groups']]==['正放','倒放','侧立','斜靠']
    assert all(g['probability']==.25 for g in review['groups'])
