"""Physics contexts retain real blockers and exclude only the replaced door."""
import json
import numpy as np
from pxr import Usd,UsdPhysics
from gr00t.rl.tests.test_vlnverse_native_articulation import native_fixture
from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.scripts.build_vlnverse_physics_contexts import build_scene


def test_full_swing_context_preserves_floor_wall_and_neighbor_door(tmp_path,monkeypatch):
    checkpoint,_=native_fixture(tmp_path,0.)
    saved=tmp_path/'checkpoint.json';saved.write_text(json.dumps(checkpoint))
    scene=Usd.Stage.CreateNew(str(tmp_path/'scene.usda'))
    shapes={
        '/Door/leaf':([2.5,-3.,1.],[.5,.02,1.]),
        '/Door2/leaf':([2.5,-2.5,1.],[.3,.02,1.]),
        '/Floor':([2.,-3.,.35],[10.,10.,.01]),
        '/Wall':([2.5,-3.8,1.],[.5,.02,1.]),
        '/Far':([30.,30.,1.],[1.,1.,1.]),
        '/Disabled':([2.5,-3.,1.],[.3,.3,.3]),
    }
    for path,(center,half) in shapes.items():
        box(scene,path,center,half)
        UsdPhysics.CollisionAPI.Apply(scene.GetPrimAtPath(path)).CreateCollisionEnabledAttr(path!='/Disabled')
    scene.GetRootLayer().Save()
    record=dict(asset_id='fixture:native',source_checkpoint=str(saved),source_prim='/Door',
                source_structure=dict(source_usd=str(tmp_path/'scene.usda'),hinge_marker=checkpoint['hinge_markers'][0]['path']))
    result=tmp_path/'result.json';result.write_text(json.dumps(record))
    rows=build_scene(('fixture',[dict(result_path=str(result))],str(tmp_path/'contexts')))
    meta=json.loads((tmp_path/'contexts/fixture/native.json').read_text())
    kept={r['source_prim'] for r in meta['source_collision_meshes']}
    assert kept=={'/Door2/leaf','/Floor','/Wall'}
    with np.load(rows[0]['context_npz']) as context:
        assert np.allclose(context['hinge_world_m'],checkpoint['hinge_markers'][0]['world_position_m'])
        assert len(context['triangles'])>0
        # Large floor triangles remain whole; no synthetic clipped boundary.
        assert np.ptp(context['triangles'][:,:,0])>=19.
    # Mandatory scene preprocessing must also be used by physical acceptance,
    # rather than being bypassed by opening the downloaded scene directly.
    from pxr import Sdf
    overlay=Sdf.Layer.CreateAnonymous('canonical_scene.usda')
    overlay.subLayerPaths=[str(tmp_path/'scene.usda')]
    canonical=Usd.Stage.Open(overlay);canonical.GetPrimAtPath('/Wall').SetActive(False)
    canonical_path=tmp_path/'canonical.usda';overlay.Export(str(canonical_path))
    monkeypatch.setattr('gr00t.rl.simulator.isaacsim.scene_assets.resolved_vlnverse_scene_path',lambda _:canonical_path)
    build_scene(('fixture',[dict(result_path=str(result))],str(tmp_path/'canonical_contexts')))
    revised=json.loads((tmp_path/'canonical_contexts/fixture/native.json').read_text())
    assert revised['mandatory_scene_corrections'] is True
    assert {r['source_prim'] for r in revised['source_collision_meshes']}=={'/Door2/leaf','/Floor'}
    assert Usd.Stage.Open(str(tmp_path/'scene.usda')).GetPrimAtPath('/Wall').IsActive()
