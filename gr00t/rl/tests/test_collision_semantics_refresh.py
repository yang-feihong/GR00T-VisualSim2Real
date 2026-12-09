"""Exercise the canonical collider reprobe through quality review and resume."""
import hashlib
import json
import shutil

import numpy as np
import pytest
import torch

from gr00t.rl.scene import collision_semantics_refresh as refresh
from gr00t.rl.tests.test_support_semantics_publication import fixture_scene


@pytest.mark.skipif(not torch.cuda.is_available(),reason='canonical refresh uses CUDA')
@pytest.mark.parametrize('left,mirror',[(False,False),(False,True),(True,False),(True,True)])
def test_canonical_reprobe_restores_cells_and_resumes_only_current_review(tmp_path,left,mirror):
    root=tmp_path/'assets';directory,source_sha=fixture_scene(root)
    if left or mirror:
        from pxr import Usd,UsdGeom,Gf
        source=root/'toy/start_result_navigation.usd';stage=Usd.Stage.Open(str(source))
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/shelf'))
        if mirror:
            mesh.AddTranslateOp().Set((1.,0.,0.));mesh.AddScaleOp().Set(Gf.Vec3f(-1,1,1))
        if left:
            mesh.CreateOrientationAttr('leftHanded')
            mesh.GetFaceVertexIndicesAttr().Set([0,2,1,0,3,2])
        stage.GetRootLayer().Save();source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        for name in ['publication.json','geometry/toy.json','entities_geometry.json','support_grids/toy.json']:
            p=directory/name;value=json.loads(p.read_text());value['source_sha256']=source_sha
            p.write_text(json.dumps(value))
    release=tmp_path/'release';(release/'toy').mkdir(parents=True)
    canonical=release/'toy/canonical.usdc'
    shutil.copyfile(root/'toy/start_result_navigation.usd',canonical)
    # 11x11 ray hits, eroded by the actual 9x9 flat-support qualification:
    # exactly 3x3 valid centers remain. Historical output has only one cell.
    index=json.loads((directory/'semantic_index.json').read_text())
    index['grid']=dict(shape=[11,11],step_m=.05,x0=.05,y0=.05)
    (directory/'semantic_index.json').write_text(json.dumps(index))
    np.savez_compressed(directory/'support_grids/toy.npz',owners=np.zeros((11,11),np.int32),
        heights=np.full((11,11),.5,np.float32),coarse=np.full((11,11),5,np.int8))
    info=dict(source_sha256=source_sha,mesh_catalog=[dict(path='/shelf',asset='/shelf',raw_class='shelf')])
    (directory/'geometry/toy.json').write_text(json.dumps(info))
    (release/'recipe').mkdir()
    (release/'recipe/support_semantic_categories.json').write_text(json.dumps(dict(mapping={},default='other')))
    (release/'toy/usd_status.json').write_text(json.dumps(dict(status='verified',
        publication_recipe_version=refresh.PUBLICATION_RECIPE_VERSION,
        canonical_sha256=source_sha,source_sha256=source_sha,release_id='test')))
    first=refresh.refresh_scene(release,root,'toy')
    assert first['physical_support_verified'] and not first['verified']
    assert first['qualified_support_cells']==9 and first['added_region_cells']==9
    assert index==json.loads((directory/'semantic_index.json').read_text())
    stage=release/'toy/support_semantics'
    for name in ('sampling_position_groups.json', 'sampling_quick_review.json', 'sampling_admission.json'):
        assert (stage/name).is_file()
    row=json.loads((stage/'region_quality.json').read_text())['regions_quality'][0]
    q=row['diagnostic'];cause='9x9 flat-support qualification leaves the central 3x3 ray hits'
    evidence=directory/'quality_evidence/reprobe.json';evidence.parent.mkdir()
    evidence.write_text(json.dumps(dict(context_sha256=q['context_sha256'],source_sha256=source_sha,
        cause=cause,stages=dict(ray_hits=121,qualified=9))))
    reviews={row['id']:dict(mask_sha256=q['mask_sha256'],context_sha256=q['context_sha256'],
        status='verified_geometry',cause=cause,evidence=[dict(path='quality_evidence/reprobe.json',
            role='region_trace',sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())])}
    reviewed=refresh.refresh_scene(release,root,'toy',reviews)
    assert reviewed['verified'] and reviewed['qualified_support_cells']==9
    assert refresh.refresh_scene(release,root,'toy',reviews)==reviewed
    # Removing a review must not reuse a receipt that claimed reviewed quality.
    assert not refresh.refresh_scene(release,root,'toy')['verified']
    evidence.write_text('{}')
    with pytest.raises(ValueError,match='Missing or changed'):
        refresh.refresh_scene(release,root,'toy',reviews)
