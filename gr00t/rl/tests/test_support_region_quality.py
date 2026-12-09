import numpy as np
import pytest
from gr00t.rl.scene.support_region_quality import inspect_region, validate_review
from gr00t.rl.scene.base_support_semantics import base_regions
from shapely.geometry import box, mapping


def test_single_point_is_reported_without_mutating_the_domain():
    mask=np.zeros((5,5),bool);mask[2,2]=True;before=mask.copy()
    result=inspect_region(mask,.00625)
    assert result['requires_investigation'] and 'few_centers' in result['flags']
    assert result['points']==1 and np.array_equal(mask,before)
    with pytest.raises(ValueError,match='Unresolved'):
        validate_review(result,None)


def test_fragmented_domain_is_not_hidden_by_large_total_area():
    mask=np.zeros((21,21),bool);mask[::2,::2]=True
    result=inspect_region(mask,.02)
    assert result['center_area_m2']>.01 and 'fragmented' in result['flags']


def test_review_must_match_the_actual_mask_and_contain_evidence():
    q=inspect_region(np.ones((1,2),bool),.00625)
    review=dict(mask_sha256=q['mask_sha256'],status='verified_geometry',
                cause='support probe centers constrained by actual raised sides',
                evidence=['geometry/asset.json','filter_trace/region.json'])
    validate_review(q,review)
    review['mask_sha256']='stale'
    with pytest.raises(ValueError):validate_review(q,review)


def test_identical_cropped_bits_do_not_reuse_review_after_shift_or_source_change():
    from gr00t.rl.scene.support_region_quality import bind_quality_context
    quality=inspect_region(np.ones((1,2),bool),.00625)
    entry=dict(id='region',room_id='r',anchor_id='shelf',relation='on',
        bbox_grid_yx=[0,0,1,2],geometry_hash='geometry',rule={})
    grid=dict(x0=0.,y0=0.,step_m=.00625,shape=[10,10])
    original=bind_quality_context(quality,'scene',entry,grid,'oldsource')
    review=dict(mask_sha256=quality['mask_sha256'],context_sha256=original['context_sha256'],
        status='verified_geometry',cause='verified source',evidence=['trace.json'])
    validate_review(original,review)
    moved=bind_quality_context(quality,'scene',{**entry,'bbox_grid_yx':[1,1,2,3]},grid,'oldsource')
    changed=bind_quality_context(quality,'scene',entry,grid,'newsource')
    assert moved['mask_sha256']==changed['mask_sha256']==original['mask_sha256']
    for modified in [moved,changed]:
        with pytest.raises(ValueError):validate_review(modified,review)


def test_review_evidence_cannot_be_a_missing_or_changed_file(tmp_path):
    quality=inspect_region(np.ones((1,2),bool),.00625)
    review=dict(mask_sha256=quality['mask_sha256'],status='verified_geometry',
        cause='source trace',evidence=[dict(path='missing.json',sha256='x',role='region_trace')])
    with pytest.raises(ValueError,match='Missing or changed'):
        validate_review(quality,review,evidence_root=tmp_path)


@pytest.mark.parametrize('changed', ['source_sha256', 'cause'])
def test_checksum_alone_does_not_authorize_an_unrelated_trace(tmp_path, changed):
    import hashlib
    import json
    from gr00t.rl.scene.support_region_quality import bind_quality_context
    q=bind_quality_context(inspect_region(np.ones((1,2),bool),.00625),'scene',
        dict(id='region',room_id='r',anchor_id='shelf',relation='on',
             bbox_grid_yx=[0,0,1,2],geometry_hash='geometry',rule={}),
        dict(x0=0.,y0=0.,step_m=.00625,shape=[10,10]),'source')
    trace=dict(context_sha256=q['context_sha256'],source_sha256='source',
        cause='measured narrow support',stages=dict(qualified=2))
    trace[changed]='unrelated'
    path=tmp_path/'trace.json';path.write_text(json.dumps(trace))
    review=dict(mask_sha256=q['mask_sha256'],context_sha256=q['context_sha256'],
        status='verified_geometry',cause='measured narrow support',
        evidence=[dict(path='trace.json',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),role='region_trace')])
    with pytest.raises(ValueError,match='current source/region context'):
        validate_review(q,review,evidence_root=tmp_path)


def door_fixture(extra_obstacle=False):
    root='/Root/InteractiveDoors/Door_one'
    entities=[dict(id=root+'/door_panel/mesh',raw_class='unlabelled',
        authored_room_id=None,source_primitives=['panel'],footprint=mapping(box(0,0,1,.05)))]
    rooms=[dict(id='r',type_confirmed=True,geometry=mapping(box(0,0,1,1)))]
    door=dict(source_asset='door',id='D1',runtime_frame_root=root+'/source_frame',
        footprint=mapping(box(0,-.1,1,0)),center=[.5,0],normal=[0,1],
        tangent=[1,0],source_primitives=['frame'])
    footprints={entities[0]['id']:box(0,0,1,.05)}
    if extra_obstacle:footprints['unrelated_cabinet']=box(.45,.1,.55,.15)
    owner=np.zeros((12,12),int);height=np.zeros_like(owner,dtype=float)
    support=dict(objects=[dict(asset='floor',owner_id=0,raw_class='floor')])
    return entities,rooms,support,owner,height,[door],footprints


def test_own_door_panel_no_longer_blocks_the_entire_approach():
    e,r,s,o,h,d,p=door_fixture()
    candidates,_=base_regions(e,r,s,o,h,0,0,.1,d,p)
    mask=next(c['mask'] for c in candidates if c['relation']=='beside_door_floor')
    assert mask[2,5]
    assert not mask[0,5]  # Positions inside the assembly are not floor beside it.


def test_independent_obstacles_are_retained_when_own_door_is_target():
    e,r,s,o,h,d,p=door_fixture(True)
    candidates,_=base_regions(e,r,s,o,h,0,0,.1,d,p)
    mask=next(c['mask'] for c in candidates if c['relation']=='beside_door_floor')
    assert not mask[2,5] and mask[2,2]


def test_rebuild_keeps_newly_valid_cells_and_reports_small_domains(tmp_path):
    import hashlib
    from gr00t.rl.scene.support_semantics_builder import write_candidates
    from gr00t.rl.scene.support_semantics_publication import read_mask
    (tmp_path/'regions').mkdir()
    ident='sem_'+hashlib.sha256(b'scene|r|shelf|on').hexdigest()[:14]
    # Historical publication had just one cell; fresh physics has two.
    np.savez_compressed(tmp_path/'regions'/f'{ident}.npz',
        mask_bits=np.packbits([[True]],bitorder='little'),shape=[1,1],offset_yx=[0,0])
    mask=np.array([[True,True],[False,False]])
    candidate=dict(anchor=dict(id='shelf',label='置物架1',raw_class='shelf',
        geometry=mapping(box(0,0,1,1)),source_primitives=['shelf_mesh']),
        room_id='r',relation='on',mask=mask,rule={})
    entries,report=write_candidates(tmp_path,'scene',dict(step_m=.00625,x0=0.,y0=0.),
        [dict(id='r',label='厨房1')],dict(objects=[dict(owner_id=0,asset='shelf')]),
        np.zeros((2,2),int),np.zeros((2,2)),[candidate])
    assert entries[0]['qualified_centers']==2
    assert int(read_mask(tmp_path,entries[0]).sum())==2
    assert report['flagged_regions']==1
    assert entries[0]['label']=='厨房1的置物架1上'
