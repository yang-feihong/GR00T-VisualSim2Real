"""Brightness is episode-owned, deterministic, and independent of render quality."""
import json
import random

import pytest

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdLux

from gr00t.rl.simulator.isaacsim.scene_brightness import (
    EV_RANGE, randomize_scene_brightness, sample_brightness,
)


def room(stage, path):
    UsdGeom.Xform.Define(stage, path)
    for name, exposure in [('main', 1.5), ('accent', -0.5)]:
        light = UsdLux.RectLight.Define(stage, path + '/' + name)
        light.CreateIntensityAttr(100.)
        light.CreateExposureAttr(exposure)
        light.CreateColorAttr(Gf.Vec3f(.7, .8, .9))
        light.CreateWidthAttr(2.)
        light.CreateHeightAttr(1.)
    return path, 'room.usda'


def test_sampler_is_repeatable_independent_and_continuous():
    before = random.getstate()
    records = [sample_brightness(seed) for seed in range(1000)]
    assert random.getstate() == before
    assert sample_brightness(42) == sample_brightness(42)
    assert len({r['delta_ev'] for r in records}) == 1000
    assert all(EV_RANGE[0] <= r['delta_ev'] <= EV_RANGE[1] for r in records)
    assert min(r['delta_ev'] for r in records) < -1.45
    assert max(r['delta_ev'] for r in records) > .95


def test_one_offset_preserves_light_ratios_and_all_other_parameters():
    stage = Usd.Stage.CreateInMemory()
    roots = [room(stage, '/World/envs/env_0/Scene')]
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    camera_before = camera.GetPrim().GetPrimStack()[0].GetAsText()
    other = UsdLux.SphereLight.Define(stage, '/World/OutsideLight')
    other_before = other.GetPrim().GetPrimStack()[0].GetAsText()
    record, = randomize_scene_brightness(stage, roots, [42])
    assert record['brightness_multiplier'] == 2 ** record['delta_ev']
    assert len(record['lights']) == 2
    for info in record['lights']:
        light = UsdLux.RectLight(stage.GetPrimAtPath(roots[0][0] + '/' + info['path']))
        assert light.GetExposureAttr().Get() == pytest.approx(info['original_exposure'] + record['delta_ev'])
        assert light.GetIntensityAttr().Get() == 100.
        assert light.GetColorAttr().Get() == Gf.Vec3f(.7, .8, .9)
        assert light.GetWidthAttr().Get() == 2.
        assert light.GetHeightAttr().Get() == 1.
    assert camera.GetPrim().GetPrimStack()[0].GetAsText() == camera_before
    assert other.GetPrim().GetPrimStack()[0].GetAsText() == other_before
    assert not stage.GetPrimAtPath('/World/DomeLight')
    encoded = stage.GetPrimAtPath(roots[0][0]).GetCustomDataByKey('collection_scene_brightness')
    assert json.loads(encoded) == record


def test_reapplication_and_snapshot_reload_never_compound_exposure():
    stage = Usd.Stage.CreateInMemory()
    roots = [room(stage, '/Room')]
    first = randomize_scene_brightness(stage, roots, [42])
    assert randomize_scene_brightness(stage, roots, [42]) == first
    restored = Usd.Stage.CreateInMemory()
    restored.GetRootLayer().ImportFromString(stage.GetRootLayer().ExportToString())
    assert randomize_scene_brightness(restored, roots, [42]) == first
    changed, = randomize_scene_brightness(restored, roots, [43])
    assert changed['lights'][0]['original_exposure'] == 1.5
    assert changed['lights'][0]['exposure'] == pytest.approx(1.5 + sample_brightness(43)['delta_ev'])


def test_environment_order_and_batch_size_do_not_change_seed_result():
    stage = Usd.Stage.CreateInMemory()
    roots = [room(stage, f'/World/envs/env_{row}/Room') for row in range(2)]
    forward = randomize_scene_brightness(stage, roots, [100, 101])
    reverse = randomize_scene_brightness(stage, roots[::-1], [101, 100])
    assert forward == reverse[::-1]
    single = randomize_scene_brightness(stage, roots[:1], [100])
    assert single == forward[:1]
    assert forward[0]['delta_ev'] != forward[1]['delta_ev']


def test_missing_lights_is_explicit_and_seed_count_is_validated():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/Room')
    record, = randomize_scene_brightness(stage, [('/Room', '')], [1])
    assert record['lights'] == []
    with pytest.raises(ValueError, match='match scene roots'):
        randomize_scene_brightness(stage, [('/Room', '')], [])


def test_replay_restores_recorded_values_instead_of_resampling():
    stage = Usd.Stage.CreateInMemory()
    roots = [room(stage, '/Room')]
    records = randomize_scene_brightness(stage, roots, [42])
    fresh = Usd.Stage.CreateInMemory()
    room(fresh, '/Room')
    assert randomize_scene_brightness(fresh, roots, [99], recorded=records) == records


def test_historical_replay_does_not_modify_any_light_specs():
    stage = Usd.Stage.CreateInMemory()
    roots = [room(stage, '/Room')]
    before = stage.GetRootLayer().ExportToString()
    assert randomize_scene_brightness(stage, roots, [42], recorded=[None]) == [None]
    assert stage.GetRootLayer().ExportToString() == before
