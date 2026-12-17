"""Episode-stable brightness offsets, independent of renderer and task settings."""

import hashlib
import json
import math
import random

VERSION = 'scene_brightness_ev_v1'
EV_RANGE = (-1.5, 1.0)
_BASELINE_KEY = 'collection_brightness_baseline_exposure'


def sample_brightness(seed):
    # A private stream must not consume robot, object, or material RNG state.
    digest = hashlib.sha256(f'{VERSION}:{int(seed)}'.encode('ascii')).digest()
    delta = random.Random(int.from_bytes(digest, 'big')).uniform(*EV_RANGE)
    return dict(version=VERSION, episode_seed=int(seed), delta_ev=delta,
                brightness_multiplier=2.0 ** delta, ev_range=list(EV_RANGE))


def randomize_scene_brightness(stage, scene_roots, episode_seeds, *, recorded=None):
    """Apply one offset per root; authored baselines make reapplication idempotent.

    Only in-memory stage overrides are authored. Baselines also survive task
    asset snapshots, so restoring an already-randomized asset cannot compound EV.
    """
    from pxr import Usd, UsdLux

    roots, seeds = tuple(scene_roots), tuple(episode_seeds)
    if len(roots) != len(seeds):
        raise ValueError('Brightness seeds must match scene roots')
    if recorded is not None and len(recorded) != len(roots):
        raise ValueError('Recorded brightness must match scene roots')
    records = []
    for row, ((root_path, _), seed) in enumerate(zip(roots, seeds, strict=True)):
        if recorded is not None and recorded[row] is None:
            # Historical episodes without this feature retain their source lights.
            records.append(None)
            continue
        root = stage.GetPrimAtPath(root_path)
        if not root:
            raise ValueError('Missing brightness scene root: ' + str(root_path))
        record = sample_brightness(seed) if recorded is None else dict(recorded[row])
        if record['version'] != VERSION or not math.isfinite(record['delta_ev']):
            raise ValueError('Unsupported or invalid recorded scene brightness')
        originals = {} if recorded is None else {
            item['path']: item['original_exposure'] for item in record['lights']}
        record['lights'] = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            if prim.IsInstanceProxy():
                raise ValueError('Cannot override instanced scene light: ' + str(prim.GetPath()))
            light = UsdLux.LightAPI(prim)
            relative = str(prim.GetPath().MakeRelativePath(root.GetPath()))
            baseline = prim.GetCustomDataByKey(_BASELINE_KEY)
            if recorded is not None:
                baseline = originals[relative]
            if baseline is None:
                baseline = float(light.GetExposureAttr().Get())
            if not math.isfinite(baseline):
                raise ValueError('Nonfinite light exposure: ' + str(prim.GetPath()))
            prim.SetCustomDataByKey(_BASELINE_KEY, float(baseline))
            final = float(baseline) + record['delta_ev']
            light.CreateExposureAttr(final)
            record['lights'].append(dict(
                path=relative,
                original_exposure=float(baseline), exposure=float(light.GetExposureAttr().Get()),
                intensity=float(light.GetIntensityAttr().Get()),
            ))
        root.SetCustomDataByKey('collection_scene_brightness', json.dumps(record, sort_keys=True))
        records.append(record)
    return records
