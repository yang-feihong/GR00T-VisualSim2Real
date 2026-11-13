"""Resolve scene assets by provider; source files remain untouched."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

SCENE_PROVIDERS = ("vlnverse", "doorman")


def vlnverse_map_bounds(usd_path):
    """Use native navigation bounds; recover architecture only when absent."""
    import numpy as np
    from .vlnverse_scene import read_occupancy_metadata
    from .vlnverse_corrections import _canonical_scene_source

    source = _canonical_scene_source(usd_path) or Path(usd_path).resolve()
    metadata_path = source.parent / 'occupancy.json'
    if metadata_path.is_file():
        metadata = read_occupancy_metadata(metadata_path)
        return np.asarray(metadata['lower'][:2]), np.asarray(metadata['upper'][:2])
    return _vlnverse_architectural_bounds(source)


def _vlnverse_architectural_bounds(usd_path):
    """Recover atlas bounds from enabled walls and original room polygons."""
    import re
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from .vlnverse_corrections import _canonical_scene_source

    source = Path(usd_path).resolve()
    stage = Usd.Stage.Open(str(resolved_vlnverse_scene_path(source)))
    transforms = UsdGeom.XformCache()
    bounds = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        name = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or not ('/wall/' in name or re.search(r'/wall_\d+', name)):
            continue
        collider = prim
        while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):
            collider = collider.GetParent()
        if not collider or UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if not len(points) or not len(indices):
            continue
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
        world = points[np.unique(indices)] @ matrix[:3, :3] + matrix[3, :3]
        bounds.extend((world[:, :2].min(0), world[:, :2].max(0)))
    canonical = _canonical_scene_source(source) or source
    rooms_path = canonical.parent / 'rooms.json'
    if rooms_path.is_file():
        for room in json.loads(rooms_path.read_text()):
            polygon = np.asarray(room.get('polygon', []), dtype=float)
            if len(polygon):
                bounds.extend((polygon[:, :2].min(0), polygon[:, :2].max(0)))
    if not bounds:
        raise ValueError('No architectural bounds for oversized VLNVerse grid: ' + str(source))
    bounds = np.asarray(bounds)
    return bounds.min(0), bounds.max(0)


def resolve_scene_asset(usd_path, *, provider):
    """Physics, rendering and planning must read the same resolved scene."""
    if provider == "vlnverse":
        return resolved_vlnverse_scene_path(usd_path)
    if provider == "doorman":
        return Path(usd_path).resolve()
    raise ValueError(f"Unsupported scene provider: {provider}")


def resolved_vlnverse_scene_path(usd_path):
    """Keep mandatory corrections and repair exact scene-relative stale paths.

    Only nonexistent references with an existing, exact scene-relative identity
    are replaced. Valid references, prim paths, offsets and scene opinions stay
    unchanged. This scene-level wrapper is shared by every VLNVerse task.
    """
    from pxr import Sdf
    from gr00t.rl.simulator.isaacsim.vlnverse_corrections import corrected_scene_path

    source = Path(corrected_scene_path(usd_path)).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    cache = derived_cache_directory('portable_scenes')
    directory = cache / hashlib.sha256(str(source).encode()).hexdigest()[:16] / digest
    receipt_path = directory / 'references.json'
    destination = directory / 'portable.usda'
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if all(Path(r['replacement']).is_file() for r in receipt['repairs']):
            if not receipt['repairs']:
                return source
            if destination.is_file():
                return destination
    layer = Sdf.Layer.FindOrOpen(str(source))
    repairs = []
    edits = []
    scene = source.parent.name

    def inspect(path):
        spec = layer.GetObjectAtPath(path)
        if not isinstance(spec, Sdf.PrimSpec):
            return
        for field in ('referenceList', 'payloadList'):
            proxy = getattr(spec, field)
            replacements = {}
            for arc in proxy.GetAppliedItems():
                if not arc.assetPath:
                    continue
                resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, arc.assetPath)
                if Path(resolved).is_file():
                    continue
                normalized = arc.assetPath.replace('\\', '/')
                marker = '/' + scene + '/'
                if marker not in normalized:
                    continue
                suffix = normalized.split(marker, 1)[1]
                if '..' in Path(suffix).parts:
                    continue
                local = source.parent / suffix
                if local.is_file():
                    replacements[arc.assetPath] = str(local)
                    repairs.append(dict(prim=str(path), field=field,
                                        original=arc.assetPath, replacement=str(local)))
            if replacements:
                # Root-layer applied items are complete only without sublayers.
                # Fail visibly rather than drop a weaker sublayer reference.
                if layer.subLayerPaths:
                    raise RuntimeError('Portable reference repair requires composed sublayer audit: ' + str(source))
                values = []
                for arc in proxy.GetAppliedItems():
                    asset = arc.assetPath
                    if asset:
                        asset = replacements.get(asset, Sdf.ComputeAssetPathRelativeToLayer(layer, asset))
                    if field == 'referenceList':
                        values.append(Sdf.Reference(asset, arc.primPath, arc.layerOffset, arc.customData))
                    else:
                        values.append(Sdf.Payload(asset, arc.primPath, arc.layerOffset))
                edits.append((path, field, values))

    layer.Traverse(Sdf.Path.absoluteRootPath, inspect)
    directory.mkdir(parents=True, exist_ok=True)
    if edits:
        overlay = Sdf.Layer.CreateAnonymous('portable.usda')
        overlay.subLayerPaths = [str(source)]
        overlay.defaultPrim = layer.defaultPrim
        overlay.customLayerData = {'source_scene_path': str(source), 'source_sha256': digest}
        for path, field, values in edits:
            getattr(Sdf.CreatePrimInLayer(overlay, path), field).explicitItems = values
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.usda', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            overlay.Export(str(temporary))
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    receipt = dict(source=str(source), source_sha256=digest, repairs=repairs,
                   source_modified=False, runtime_asset_specific_rules=False)
    with tempfile.NamedTemporaryFile(mode='w', dir=directory, suffix='.json', delete=False) as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    os.replace(temporary, receipt_path)
    return destination if edits else source
