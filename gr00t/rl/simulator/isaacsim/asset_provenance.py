"""Typed USD asset provenance shared independently of scene and task."""

import hashlib
import json
import os

import numpy as np


def reference_asset_snapshots(row, *, path, pointer_prefix, reference_prefix=None):
    """Keep report provenance, referring to complete immutable shard snapshots.

    Snapshot hashes and all other provenance stay available. Only the duplicate
    prim payload is replaced; callers write the complete snapshot separately.
    Existing relative references are rebased when aggregating dataset shards.
    """
    from pathlib import PurePosixPath

    provenance = row.get('provenance', {})
    replacements = {}
    def rebase(value):
        if isinstance(value, dict):
            key = ('snapshot_reference' if 'snapshot_reference' in value
                   else 'asset_array' if set(value) == {'asset_array'} else None)
            if key:
                reference = dict(value[key])
                reference['path'] = str(PurePosixPath(reference_prefix)/reference['path'])
                return {**value, key: reference}
            return {name: rebase(item) for name, item in value.items()}
        if isinstance(value, list):
            return [rebase(item) for item in value]
        return value
    for key, value in provenance.items():
        if not isinstance(value, dict):
            continue
        if 'prims' in value and 'stage_prim_path' in value and 'sha256' in value:
            descriptor = {name: item for name, item in value.items() if name != 'prims'}
            escaped = key.replace('~', '~0').replace('/', '~1')
            descriptor['snapshot_reference'] = dict(path=path, json_pointer=pointer_prefix+'/'+escaped)
            replacements[key] = descriptor
        elif reference_prefix is not None:
            replacements[key] = rebase(value)
    if not replacements:
        return row
    return {**row, 'provenance': {**provenance, **replacements}}


def usd_json_value(value):
    """Convert authored USD values to stable JSON without changing the stage."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): usd_json_value(item) for key, item in value.items()}
    if hasattr(value, "path"):
        return str(value.path)
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        imaginary = value.GetImaginary()
        return {
            "real": float(value.GetReal()),
            "imaginary": [float(component) for component in imaginary],
        }
    # Numeric USD/Gf arrays expose a buffer; convert in C rather than visiting
    # every mesh scalar through Python. Keep tokens, assets and quaternions on
    # the existing path so serialized provenance remains byte-compatible.
    if type(value).__module__ in ("pxr.Vt", "pxr.Gf") and "Quat" not in type(value).__name__:
        try:
            array = np.asarray(value)
            if array.dtype.kind in "biuf" and array.ndim > 0:
                return array.tolist()
        except (TypeError, ValueError):
            pass
    try:
        return [usd_json_value(item) for item in value]
    except TypeError:
        return str(value)


def asset_stage_snapshot(stage, door_prim, *, attribute_cache=None, store=None):
    """Describe and hash a composed task asset without changing its stage.

    An attribute cache may be shared only while authored USD data is immutable,
    as in one initialization batch. Numeric arrays also share identical values
    across copied USD specifications without sharing different overrides.
    """
    from pxr import Usd, UsdPhysics

    prims = []
    for prim in Usd.PrimRange(door_prim, Usd.TraverseInstanceProxies()):
        attributes = {}
        for attribute in prim.GetAttributes():
            if attribute.HasAuthoredValueOpinion():
                key = None
                raw = attribute.Get()
                if attribute_cache is not None and attribute.GetTypeName().isArray:
                    try:
                        array = np.asarray(raw)
                    except (TypeError, ValueError):
                        array = None
                    if array is not None and array.dtype.kind in 'biuf' and 'Quat' not in type(raw).__name__:
                        array = np.ascontiguousarray(array)
                        key = ('numeric_content', str(attribute.GetTypeName()),
                               array.dtype.str, array.shape,
                               hashlib.sha256(memoryview(array).cast('B') if array.size else b'').digest())
                    else:
                        key = (str(attribute.GetTypeName()), tuple(
                            (spec.layer.identifier, str(spec.path))
                            for spec in attribute.GetPropertyStack()))
                if key is not None and key in attribute_cache:
                    value = attribute_cache[key]
                else:
                    value = usd_json_value(raw)
                    if key is not None:
                        attribute_cache[key] = value
                if store is not None and key is not None:
                    # Shared immutable arrays are converted and written once
                    # per batch, including when USD specs were copied per env.
                    packed_key = ('recorded_array', key, str(store.directory.resolve()),
                                  os.path.relpath(store.directory, store.root))
                    if packed_key not in attribute_cache:
                        attribute_cache[packed_key] = store.pack(value)
                    value = attribute_cache[packed_key]
                attributes[attribute.GetName()] = value
        # CollisionAPI's schema default is True even without an authored
        # opinion. Preserve its effective value so offline consumers can
        # distinguish colliders from visual-only geometry.
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            attributes['physics:collisionEnabled']=bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        relationships = {}
        for relationship in prim.GetRelationships():
            targets = relationship.GetTargets()
            if targets:
                relationships[relationship.GetName()] = [str(path) for path in targets]
        prims.append(
            {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "applied_schemas": list(prim.GetAppliedSchemas()),
                "attributes": attributes,
                "relationships": relationships,
                "custom_data": usd_json_value(prim.GetCustomData()),
            }
        )
    payload = {
        "stage_prim_path": str(door_prim.GetPath()),
        "prims": prims,
    }
    if store is not None:
        # Hash compact references instead of formatting every mesh scalar again.
        payload = store.pack(payload)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    return store.pack(payload) if store is not None else payload
