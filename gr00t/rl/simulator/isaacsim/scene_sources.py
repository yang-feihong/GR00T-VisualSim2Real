"""Resolve scene provenance through collision overlays and historical records."""

from pathlib import Path


def _canonical_scene_source(path, seen=None):
    """Follow collision overlays back to their scene, without task assumptions."""
    path = Path(path).resolve()
    if path.name == 'start_result_navigation.usd':
        return path
    seen = set() if seen is None else seen
    if path in seen:
        return None
    seen.add(path)
    from pxr import Sdf
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        return None
    declared = layer.customLayerData.get('source_scene_path')
    if declared:
        found = _canonical_scene_source(declared, seen)
        if found is not None:
            return found
    for sublayer in layer.subLayerPaths:
        asset = Sdf.ComputeAssetPathRelativeToLayer(layer, sublayer)
        found = _canonical_scene_source(asset, seen)
        if found is not None:
            return found
    return None


def original_scene_path(usd_path):
    """Read provenance of historical correction layers; never create new ones."""
    path = Path(usd_path).resolve()
    if path.name != "start_result_navigation.autocollect_v1.usda":
        return path
    from pxr import Sdf

    return Path(Sdf.Layer.FindOrOpen(str(path)).customLayerData["source_scene_path"])
