"""Permanent bans override copied inventories, explicit IDs and replay records."""
import hashlib
import json

import pytest

from gr00t.rl.vlnverse_doors import final_selection, runtime
from gr00t.rl.vlnverse_doors.exclusions import EXCLUDED_DOORS, annotate_catalog


@pytest.mark.parametrize('asset_id', sorted(EXCLUDED_DOORS))
def test_old_catalog_and_explicit_id_cannot_select_banned_target(asset_id):
    rows = [dict(id=key, asset_id=key, scene_id='scene',
                 task_environment=dict(classification='interior'))
            for key in (asset_id, 'allowed')]
    # A stale catalog lacks both exclusion annotations and current contract.
    data = dict(doorways=rows)
    assert [r['id'] for r in runtime.catalog_candidates(data, 'push')] == ['allowed']
    assert runtime.catalog_candidates(data, 'push', doorway_id=asset_id) == []
    assert [r['id'] for r in runtime.catalog_candidates(data, 'pull', scene_id='scene')] == ['allowed']


@pytest.mark.parametrize('asset_id', sorted(EXCLUDED_DOORS))
@pytest.mark.parametrize('alias', ['id', 'asset_id'])
def test_recorded_replay_and_direct_binding_are_rejected_before_asset_io(asset_id, alias):
    from gr00t.rl.vlnverse_doors.native_install import load_native_binding, configure_native_asset
    row = {alias: asset_id}
    for call in (lambda: runtime.resolve_records([row]),
                 lambda: load_native_binding(row),
                 lambda: configure_native_asset(None, row, None, None)):
        with pytest.raises(ValueError, match='Permanently excluded'):
            call()


def test_frozen_inventory_is_verified_then_filtered(tmp_path, monkeypatch):
    ids = list(EXCLUDED_DOORS) + [str(i) for i in range(1185)]
    rows = [dict(id=key, asset_id=key, native_candidate_result='candidate.json',
                 initial_clearance=dict(rule=final_selection.INITIAL_CLEARANCE_RULE,
                                        geometric_verification_passed=True),
                 task_environment=dict(classification='interior')) for key in ids]
    data = dict(schema='vlnverse_doorways_v1', selection_contract='user_final_1187_v1',
                initial_clearance_rule=final_selection.INITIAL_CLEARANCE_RULE, doorways=rows)
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(data))
    monkeypatch.setattr(final_selection, 'FINAL_CATALOG_PATH', path)
    monkeypatch.setattr(final_selection, 'FINAL_SELECTION_SHA256',
                        hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest())
    loaded = final_selection.load_final_catalog()
    assert len(loaded['doorways']) == loaded['eligible_target_count'] == 1185
    assert not set(EXCLUDED_DOORS) & {r['asset_id'] for r in loaded['doorways']}
    assert json.loads(path.read_text()) == data
    annotated = annotate_catalog(data)
    assert annotated['doorways'][0]['target_eligibility']['allowed'] is False
    assert annotated['doorways'][1]['target_eligibility']['permanent'] is True
    assert annotated['doorways'][2:] == rows[2:]
    # Metadata cannot re-enable a banned ID.
    rows[0]['target_eligibility'] = {'allowed': True}
    assert annotate_catalog(data)['doorways'][0]['target_eligibility']['allowed'] is False


def test_actual_preferred_pool_filters_banned_id_without_changing_frozen_identity():
    preferred = json.loads(final_selection.PREFERRED_APPROACH_PATH.read_text())
    data = dict(doorways=[row for row in preferred['doors'] if row['asset_id'] not in EXCLUDED_DOORS])
    selected = final_selection.preferred_approach_ids(data)
    assert len(selected) == 539
    assert not selected & set(EXCLUDED_DOORS)


@pytest.mark.parametrize('asset_id',sorted(EXCLUDED_DOORS))
def test_shared_scene_activation_cannot_bypass_the_target_ban(asset_id):
    from pxr import Usd,UsdGeom,Vt
    from gr00t.rl.scene.mechanism_assets import (
        MECHANISM_SCHEMA,set_mechanism_physics,activate_scene_mechanisms)
    stage=Usd.Stage.CreateInMemory()
    root=UsdGeom.Xform.Define(stage,'/Root').GetPrim()
    root.SetCustomDataByKey('compiled_scene_mechanisms','v1')
    root.SetCustomDataByKey('scene_mechanism_paths',Vt.StringArray(['/InteractiveDoors/Bad']))
    prim=UsdGeom.Xform.Define(stage,'/Root/InteractiveDoors/Bad').GetPrim()
    prim.SetCustomDataByKey('scene_mechanism_schema',MECHANISM_SCHEMA)
    prim.SetCustomDataByKey('scene_mechanism_asset_id',asset_id)
    variants=prim.GetVariantSets().AddVariantSet('mechanismPhysics')
    for name in ('static','dynamic'):variants.AddVariant(name)
    variants.SetVariantSelection('static')
    with pytest.raises(ValueError,match='Permanently excluded'):
        set_mechanism_physics(prim,'dynamic')
    with pytest.raises(ValueError,match='Permanently excluded'):
        activate_scene_mechanisms(stage,'/Root',['/InteractiveDoors/Bad'])
    assert variants.GetVariantSelection()=='static'
    set_mechanism_physics(prim,'static')


@pytest.mark.parametrize('asset_id',sorted(EXCLUDED_DOORS))
def test_legacy_record_alias_cannot_hide_a_banned_native_candidate(tmp_path,asset_id):
    from gr00t.rl.vlnverse_doors.native_install import load_native_binding
    candidate=tmp_path/'candidate.json'
    candidate.write_text(json.dumps({'asset_id':asset_id}))
    with pytest.raises(ValueError,match='Permanently excluded'):
        load_native_binding(dict(id='legacy-label',native_candidate_result=str(candidate)))
