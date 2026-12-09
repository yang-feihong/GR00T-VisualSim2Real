"""The semantic draw precedes geometry admission and is invariant to batch layout."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
from gr00t.rl.pick.semantic_sampling_config import CATEGORIES, RELATIONS, SemanticSamplingConfig, load_sampling_config
from gr00t.rl.robot_control.tensor_random import episode_uniform
from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


def catalog(device='cpu', categories=range(6)):
    entries=[]; cells=[]
    for category in categories:
        # Unequal region counts and areas must not bias the category draw.
        for j in range(category+1):
            entries.append(dict(id=f'{category}_{j}', relation=RELATIONS[category],
                room_id='r', anchor_id=str(j), anchor_class='table'))
            cells.append(np.arange(10+category*10))
    return SemanticRegionCatalog(dict(shape=[20,20],x0=0.,y0=0.,step_m=.05),
        entries,cells,np.zeros((20,20)),device,'source')


def test_default_and_configuration_validation(tmp_path):
    assert load_sampling_config().weights == (1.,)*6
    for weights in [(0,)*6, (1,)*5, (1,1,1,1,1,-1), (1,1,1,1,1,float('nan'))]:
        with pytest.raises(ValueError):
            SemanticSamplingConfig(weights)
    p=tmp_path/'sampling.json'
    p.write_text('{"category_weights":'+str(dict(zip(CATEGORIES,[0,0,0,1,0,0]))).replace("'",'"')+',"assets_root":"assets"}')
    cfg=load_sampling_config(p)
    assert cfg.assets_root==str(tmp_path/'assets')
    assert SemanticSamplingConfig.from_dict(cfg.serialize())==cfg


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA'))])
def test_category_weights_region_uniformity_and_batch_determinism(device):
    cat=catalog(device)
    seeds=torch.arange(30000,device=device)
    cfg=SemanticSamplingConfig((1.,)*6)
    region,category,mass=cat.choose_regions(seeds,cfg)
    torch.testing.assert_close(mass,torch.full_like(mass,1/6))
    counts=torch.bincount(category,minlength=6).float()/len(seeds)
    assert ((counts-1/6).abs()<.012).all()
    # Six wall-corner entries are uniform within that class.
    subset=region[category==5]; count=torch.bincount(subset,minlength=len(cat.entries))[-6:]
    assert ((count.float()/count.sum()-1/6).abs()<.025).all()
    order=torch.tensor([28,2,417,0],device=device)
    r,c,_=cat.choose_regions(seeds[order],cfg)
    assert torch.equal(r,region[order]) and torch.equal(c,category[order])
    for i in order.tolist():
        r,c,_=cat.choose_regions(seeds[i:i+1],cfg)
        assert r[0]==region[i] and c[0]==category[i]
    _,category,mass=cat.choose_regions(seeds,SemanticSamplingConfig((0,1e300,0,3e300,0,0)))
    assert not ((category!=1)&(category!=3)).any()
    assert abs((category==3).float().mean().item()-.75)<.012
    limited=catalog(device,[0,3])
    _,_,mass=limited.choose_regions(seeds,cfg)
    torch.testing.assert_close(mass,torch.tensor([.5,0,0,.5,0,0],device=device))


def test_retry_preserves_identity_and_rejects_stale_or_disabled():
    cat=catalog(); cfg=SemanticSamplingConfig((1.,)*6)
    seeds=torch.tensor([1,3,17])
    region,category,mass=cat.choose_regions(seeds,cfg)
    fixed=[cat.descriptor(i,mass.tolist()) for i in region.tolist()]
    r,c,_=cat.choose_regions(seeds+100,cfg,fixed=fixed)
    assert torch.equal(region,r) and torch.equal(category,c)
    fixed[0]['source_sha256']='stale'
    with pytest.raises(NoSafeRobotSpawn,match='source version'):
        cat.choose_regions(seeds,cfg,fixed=fixed)
    fixed=[cat.descriptor(0,mass.tolist())]
    with pytest.raises(NoSafeRobotSpawn,match='mismatch'):
        cat.choose_regions(seeds[:1],SemanticSamplingConfig((0,1,1,1,1,1)),fixed=fixed)


def test_one_fixed_position_does_not_get_half_the_class_proposals():
    entries = [dict(id='pocket', relation='corner_floor', _fixed_center_cells=[1]),
               dict(id='long_domain', relation='corner_floor')]
    cat = SemanticRegionCatalog(dict(shape=[4, 400], x0=0., y0=0.,
        step_m=.00625, support_width_m=.05), entries,
        [np.array([1]), np.arange(16, 320)], np.zeros((4, 400)), 'cpu')
    region, category, mass = cat.choose_regions(torch.arange(30000),
        SemanticSamplingConfig((1.,)*6))
    assert (category == 4).all() and mass[4] == 1
    assert (region == 0).float().mean() < .05
    # This weighting does not certify the pocket; it still needs independent
    # semantic extent/admission review before entering a production catalog.


def test_duplicate_region_labels_share_the_same_physical_sampling_mass():
    entries = [dict(id=f'copy_{i}', relation='corner_floor') for i in range(10)]
    entries.append(dict(id='distinct', relation='corner_floor'))
    cells = [np.arange(80) for _ in range(10)] + [np.arange(160, 240)]
    cat = SemanticRegionCatalog(dict(shape=[4, 400], x0=0., y0=0.,
        step_m=.00625, support_width_m=.05), entries, cells,
        np.zeros((4, 400)), 'cpu')
    region, _, _ = cat.choose_regions(torch.arange(30000), SemanticSamplingConfig((1.,)*6))
    assert abs((region == 10).float().mean().item()-.5) < .02


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA'))])
def test_candidate_regions_span_one_category_and_preserve_batch_determinism(device):
    cat=catalog(device)
    seeds=torch.arange(24,device=device)
    cfg=SemanticSamplingConfig((1.,)*6)
    _,expected_category,_=cat.choose_regions(seeds,cfg)
    regions,category,_=cat.choose_regions(seeds,cfg,candidates=1000)
    assert regions.shape==(24,1000)
    assert torch.equal(category,expected_category)
    assert (cat.categories[regions]==category[:,None]).all()
    for row in range(len(seeds)):
        available=torch.where(cat.categories==category[row])[0]
        assert torch.equal(regions[row].unique(),available)
        counts=torch.bincount(regions[row],minlength=len(cat.entries))[available]
        assert ((counts.float()/1000-1/len(available)).abs()<.06).all()
    order=torch.tensor([18,2,7],device=device)
    selected,c,_=cat.choose_regions(seeds[order],cfg,candidates=1000)
    assert torch.equal(selected,regions[order]) and torch.equal(c,category[order])
    # Support requests must also constrain every candidate's region.
    selected,c,_=cat.choose_regions(seeds,cfg,request='floor',candidates=1000)
    assert not ((c==0)|(c==2)).any()
    assert (cat.categories[selected]==c[:,None]).all()
    fixed=[cat.descriptor(int(regions[i,9]),[1/6]*6) for i in range(len(seeds))]
    selected,c,_=cat.choose_regions(seeds+100,cfg,fixed=fixed,candidates=1000)
    assert torch.equal(selected,regions[:,9:10].expand_as(selected))
    assert torch.equal(c,category)


def test_region_membership_and_nonfloor_edge_inset():
    # One table: edge y=0, region occupies its first two 5cm rows.
    cat=SemanticRegionCatalog(dict(shape=[10,21],x0=0.,y0=0.,step_m=.05),
        [dict(id='table',relation='on',room_id='r',anchor_id='t')],
        [np.arange(42)],np.full((10,21),.6),'cpu')
    boundary=(torch.tensor([[[0.,0.,.6],[1.,0.,.6]]]),torch.tensor([[0.,1.]]),torch.tensor([1.]))
    cfg=SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1,0,0,0,0,0)),support_request='any',support_min_width_m=.04)
    seeds=torch.tensor([19,21]); random=episode_uniform(seeds,0x504C4143,128,12)
    contacts=torch.tensor([[[-.02,-.02,0],[.02,-.02,0],[.02,.02,0],[-.02,.02,0]]]).expand(2,-1,-1)
    xy,region,category,_=cat.sample_targets(seeds,random,boundary,contacts,cfg)
    assert (xy[...,1]>.022).all() and (xy[...,1]<.075001).all()
    assert cat.contains(region,xy).all()
    assert cat.contains(region,xy,torch.full((2,128),.6)).all()
    assert not cat.contains(region,xy,torch.zeros((2,128))).any()
    assert not cat.contains(torch.tensor([0]),torch.tensor([[2.,0.]])).any()


def test_missing_and_stale_scene_assets_fail_explicitly(tmp_path):
    import hashlib,json
    from gr00t.rl.pick.semantic_assets import load_scene_semantics
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    source=tmp_path/'room'/'start_result_navigation.usd';source.parent.mkdir();source.write_bytes(b'scene')
    record=SimpleNamespace(scene_id='room',usd_path=source)
    cfg=SemanticSamplingConfig((1,)*6)
    with pytest.raises(NoSafeRobotSpawn,match='Missing'):
        load_scene_semantics(record,cfg)
    d=source.parent/'support_semantics';(d/'geometry').mkdir(parents=True);(d/'support_grids').mkdir()
    (d/'semantic_index.json').write_text(json.dumps(dict(scene='room')))
    for path in [d/'geometry/room.json',d/'support_grids/room.json',d/'entities_geometry.json']:
        path.write_text(json.dumps(dict(source_sha256='outdated')))
    with pytest.raises(NoSafeRobotSpawn,match='Stale'):
        load_scene_semantics(record,cfg)
    (d/'semantic_index.json').write_text(json.dumps(dict(scene='another_room')))
    with pytest.raises(NoSafeRobotSpawn,match='identity'):
        load_scene_semantics(record,cfg)


def test_external_destination_retains_shared_sampling_descriptor():
    from gr00t.rl.pick.transfer_preparation import external_support_descriptor
    from gr00t.rl.tests.test_pick_transfer_inputs import task
    episode=task()
    episode['support_semantic']=dict(category='wall_corner',region_id='corner')
    episode['support_sampling_config']=SemanticSamplingConfig((1,)*6).serialize()
    episode['support_request']='any'
    result=external_support_descriptor(episode)
    assert result['support_semantic']==episode['support_semantic']
    assert result['support_sampling_config']==episode['support_sampling_config']
    result['support_semantic']['category']='changed'
    assert episode['support_semantic']['category']=='wall_corner'


def test_single_accessible_edge_uses_the_allowed_setback_range():
    from types import SimpleNamespace
    from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    grid = dict(shape=[61, 61], x0=0., y0=0., step_m=.00625)
    cells = np.arange(61*61)
    cat = SemanticRegionCatalog(grid,
        [dict(id='desk', relation='on', room_id='r', anchor_id='d')],
        [cells], np.full((61,61), .6), 'cpu')
    boundary = (torch.tensor([[[.15, 0., .6], [.19, 0., .6]]]),
        torch.tensor([[0., 1.]]), torch.tensor([1.]))
    cfg = SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1,)*6),
        support_request='any', support_min_width_m=.05, edge_setback_max_m=.16)
    seeds = torch.tensor([0])
    random = episode_uniform(seeds, 123, 1024, 12)
    contacts = torch.tensor([[[-.025,-.025,0.],[.025,-.025,0.],[.025,.025,0.],[-.025,.025,0.]]])
    xy, region, _, _ = cat.sample_targets(seeds, random, boundary, contacts, cfg)
    assert cat.contains(region, xy).all()
    assert float(xy[...,1].max()-xy[...,1].min()) > .10
    assert float(xy[...,1].max()) <= .160001
