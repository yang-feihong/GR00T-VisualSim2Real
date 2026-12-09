import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gr00t.rl.scene import support_semantics_publication as pub


def fixture_scene(root):
    from pxr import Usd, UsdGeom, UsdPhysics
    import hashlib
    from shapely.geometry import box, mapping
    scene=root/'toy';scene.mkdir(parents=True)
    source=scene/'start_result_navigation.usd'
    stage=Usd.Stage.CreateNew(str(source));mesh=UsdGeom.Mesh.Define(stage,'/shelf')
    mesh.CreatePointsAttr([(0.,0.,.5),(1.,0.,.5),(1.,1.,.5),(0.,1.,.5)])
    mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save();sha=hashlib.sha256(source.read_bytes()).hexdigest()
    d=scene/'support_semantics'
    for folder in ['regions','geometry','support_grids']:(d/folder).mkdir(parents=True)
    def save(name,value):(d/name).write_text(json.dumps(value))
    ident='sem_'+hashlib.sha256(b'toy|r|/shelf|on').hexdigest()[:14]
    entry=dict(id=ident,room_id='r',relation='on',qualified_centers=1,
        region_file=f'regions/{ident}.npz',bbox_grid_yx=[0,0,1,1])
    save('semantic_index.json',dict(scene='toy',schema='structured_support_semantics_pilot_v1',
        grid=dict(shape=[2,2],step_m=.1,x0=.2,y0=.2),semantics=[entry]))
    save('pilot_rules.json',dict(schema='structured_support_semantics_pilot_v1',relations=list(pub.RELATIONS[:3])))
    for name in ['publication.json','geometry/toy.json']:save(name,dict(source_sha256=sha,scene='toy'))
    save('entities_geometry.json',dict(source_sha256=sha,entities=[dict(id='/shelf',raw_class='shelf',
        authored_room_id='r',min_xyz=[0,0,.5],max_xyz=[1,1,.5],
        footprint=mapping(box(0,0,1,1)),source_primitives=['/shelf'])]))
    save('support_grids/toy.json',dict(source_sha256=sha,
        support_width_m=.05,flatness_m=.006,
        objects=[dict(owner_id=0,asset='/shelf',raw_class='shelf')]))
    save('support_grid_domain_evidence.json',dict(source_sha256=sha,
        scope='synthetic fixture covers the complete source plane'))
    save('rooms.json',dict(rooms=[dict(id='r',label='房间',type_confirmed=True,geometry=mapping(box(0,0,1,1)))]))
    save('doors.json',dict(doors=[]))
    save('obstacle_geometry.json',dict(footprints={}))
    np.savez_compressed(d/entry['region_file'],mask_bits=np.packbits([[True]],bitorder='little'),
        shape=[1,1],offset_yx=[0,0])
    np.savez_compressed(d/'support_grids/toy.npz',owners=np.array([[0,0],[0,-1]]),heights=np.full((2,2),.5))
    return d,sha


def test_upgrade_rebuilds_from_current_support_and_is_resumable(tmp_path):
    from gr00t.rl.scene.support_region_quality import inspect_region
    root=tmp_path/'assets';d,sha=fixture_scene(root);release=tmp_path/'release';release.mkdir()
    old=json.loads((d/'semantic_index.json').read_text())['semantics'][0];original=(d/old['region_file']).read_bytes()
    preview=pub.upgrade_scene(root,release,'toy',stage_only=True)
    quality=json.loads((Path(preview['stage'])/'region_quality.json').read_text())['regions_quality'][0]['diagnostic']
    cause='synthetic source plane and current support grid contain three valid centers'
    evidence_path=d/'quality_evidence/region.json';evidence_path.parent.mkdir()
    evidence_path.write_text(json.dumps(dict(context_sha256=quality['context_sha256'],
        source_sha256=sha,cause=cause,stages=dict(current_qualified=3,historical=1))))
    reviews={old['id']:dict(mask_sha256=quality['mask_sha256'],context_sha256=quality['context_sha256'],
        status='verified_geometry',cause=cause,
        evidence=[dict(path='quality_evidence/region.json',role='region_trace',
            sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest())])}
    result=pub.upgrade_scene(root,release,'toy',quality_reviews=reviews)
    assert result['counts']=={'on':1}
    assert (root/'.support_semantics_backups/release/toy'/old['region_file']).read_bytes()==original
    entry=json.loads((d/'semantic_index.json').read_text())['semantics'][0]
    assert entry['qualified_centers']==3  # New cells must not be intersected with history.
    assert pub.validate(d,sha,require_review=True)==result['counts']
    assert pub.upgrade_scene(root,release,'toy')['counts']==result['counts']
    publication_path=d/'publication.json';published=publication_path.read_text()
    stale=json.loads(published);stale['generation_recipe']['generators']['base_support_semantics']='old'
    publication_path.write_text(json.dumps(stale))
    with pytest.raises(AssertionError,match='Stale semantic generation recipe'):
        pub.upgrade_scene(root,release,'toy')
    publication_path.write_text(published)
    from gr00t.rl.pick.semantic_assets import load_scene_semantics
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    g,entries,cells,heights,_=load_scene_semantics(SimpleNamespace(scene_id='toy',usd_path=root/'toy/start_result_navigation.usd'),SemanticSamplingConfig((1,)*6))
    assert len(entries)==1 and len(cells[0])==3
    rules=json.loads((d/'pilot_rules.json').read_text());rules['relations'].remove('windowsill_on');(d/'pilot_rules.json').write_text(json.dumps(rules))
    with pytest.raises(ValueError,match='offline upgrade'):
        load_scene_semantics(SimpleNamespace(scene_id='toy',usd_path=root/'toy/start_result_navigation.usd'),SemanticSamplingConfig((1,)*6))
    assert not (d/'derived').exists()


def test_unreviewed_anomaly_blocks_publication_and_stage_only_preserves_formal_data(tmp_path):
    root=tmp_path/'assets';d,_=fixture_scene(root);release=tmp_path/'release';release.mkdir()
    before=(d/'semantic_index.json').read_bytes()
    with pytest.raises(ValueError,match='Unresolved'):
        pub.upgrade_scene(root,release,'toy')
    assert (d/'semantic_index.json').read_bytes()==before
    result=pub.upgrade_scene(root,release,'toy',stage_only=True)
    assert result['status']=='staged_for_quality_review'
    assert result['quality_findings']==1 and (d/'semantic_index.json').read_bytes()==before
    prepared=json.loads((Path(result['stage'])/'semantic_index.json').read_text())
    assert prepared['semantics'][0]['qualified_centers']==3


def test_stale_scene_is_rejected_without_replacing_assets(tmp_path):
    root=tmp_path/'assets';d,_=fixture_scene(root);release=tmp_path/'release';release.mkdir()
    (root/'toy/start_result_navigation.usd').write_bytes(b'changed source')
    with pytest.raises(AssertionError):pub.upgrade_scene(root,release,'toy')
    assert json.loads((d/'semantic_index.json').read_text())['schema'].endswith('pilot_v1')


def test_loader_never_builds_legacy_architecture_at_runtime(tmp_path,monkeypatch):
    root=tmp_path/'assets';d,_=fixture_scene(root)
    from gr00t.rl.pick.semantic_assets import load_scene_semantics
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    from gr00t.rl.scene import architectural_support_semantics
    monkeypatch.setattr(architectural_support_semantics,'architectural_regions',lambda *a:pytest.fail('runtime must not generate semantic assets'))
    with pytest.raises(ValueError,match='offline upgrade'):
        load_scene_semantics(SimpleNamespace(scene_id='toy',usd_path=root/'toy/start_result_navigation.usd'),SemanticSamplingConfig((1,)*6))
    assert not (d/'derived').exists()


def test_publication_does_not_call_a_floor_backed_furniture_foot_a_top(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from shapely.geometry import box,mapping
    root=tmp_path/'assets';d,_=fixture_scene(root)
    source=root/'toy/start_result_navigation.usd';stage=Usd.Stage.Open(str(source))
    UsdGeom.Mesh(stage.GetPrimAtPath('/shelf')).GetPointsAttr().Set([
        (.195,.195,.001),(.205,.195,.001),(.205,.205,.001),(.195,.205,.001)])
    floor=UsdGeom.Mesh.Define(stage,'/floor');floor.CreatePointsAttr([
        (0.,0.,0.),(1.,0.,0.),(1.,1.,0.),(0.,1.,0.)])
    floor.CreateFaceVertexCountsAttr([3,3]);floor.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save();sha=hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ['publication.json','geometry/toy.json','entities_geometry.json','support_grids/toy.json']:
        path=d/name;info=json.loads(path.read_text());info['source_sha256']=sha
        if name=='entities_geometry.json':
            info['entities'][0].update(footprint=mapping(box(.195,.195,.205,.205)),
                min_xyz=[.195,.195,.001],max_xyz=[.205,.205,.001])
            info['entities'].append(dict(id='/floor',raw_class='floor',authored_room_id='r',
                min_xyz=[0,0,0],max_xyz=[1,1,0],footprint=mapping(box(0,0,1,1)),source_primitives=['/floor']))
        if name=='support_grids/toy.json':
            info['objects'].append(dict(owner_id=1,asset='/floor',raw_class='floor'))
        path.write_text(json.dumps(info))
    np.savez_compressed(d/'support_grids/toy.npz',owners=np.array([[0,1],[1,1]]),
        heights=np.array([[.001,0.],[0.,0.]]))
    release=tmp_path/'release';release.mkdir()
    preview=pub.upgrade_scene(root,release,'toy',stage_only=True)
    assert preview['counts'].get('on',0)==0
    evidence=json.loads((Path(preview['stage'])/'source_support_evidence.json').read_text())
    assert evidence['assets'][0]['scene_qualified_centers']==1
    assert evidence['assets'][0]['source_backed_centers']==0


def test_old_physical_grid_cannot_be_relabelled_as_current_semantics(tmp_path):
    from gr00t.rl.scene.support_semantics_builder import rebuild_semantics
    root=tmp_path/'assets';directory,_=fixture_scene(root)
    path=directory/'support_grids/toy.json';support=json.loads(path.read_text())
    support['physical_support_reprobed']=True
    support['geometry_reader_sha256']='pre-effective-handedness-reader'
    path.write_text(json.dumps(support))
    before=(directory/'semantic_index.json').read_bytes()
    with pytest.raises(ValueError,match='Stale physical support grid'):
        rebuild_semantics(directory,root/'toy/start_result_navigation.usd')
    assert (directory/'semantic_index.json').read_bytes()==before
