"""Small, reproducible USD overlays; downloaded VLNVerse assets stay intact."""

import hashlib
import os
from pathlib import Path
import tempfile

from .scene_lighting import _rect_light_extent


REMOVED_PRIMS = {
    "kujiale_0100": (
        "/Root/Meshes/other/wine_set_0002",
        "/Root/Meshes/other/kitchenware_0000",
        "/Root/Meshes/other/kitchenware_0001",
    ),
    "kujiale_0198": (
        "/Root/Meshes/other/cabinet_0014/Meshes/cabinet_0014/group_0000/mesh_0030/SM_Cabinet_0571",
    ),
}


def original_scene_path(usd_path):
    path = Path(usd_path).resolve()
    if path.name != "start_result_navigation.autocollect_v1.usda":
        return path
    from pxr import Sdf

    return Path(Sdf.Layer.FindOrOpen(str(path)).customLayerData["source_scene_path"])


def corrected_scene_path(usd_path):
    source = Path(usd_path).resolve()
    scene = source.parent.name
    if source.name != "start_result_navigation.usd" or scene not in (*REMOVED_PRIMS, "kujiale_0024"):
        return source
    identity = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    directory = (Path(__file__).resolve().parents[4] / "datasets/pick/.cache/scene_overlays"
                 / identity / scene)
    destination = directory / "start_result_navigation.autocollect_v1.usda"
    if destination.is_file() and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return destination
    from pxr import Sdf, Usd, UsdLux

    layer = Sdf.Layer.CreateAnonymous("scene_correction.usda")
    layer.subLayerPaths = [str(source)]
    source_layer = Sdf.Layer.FindOrOpen(str(source))
    layer.defaultPrim = source_layer.defaultPrim
    layer.customLayerData = {"source_scene_path": str(source)}
    for key in ("upAxis", "metersPerUnit", "kilogramsPerUnit", "timeCodesPerSecond"):
        if source_layer.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, source_layer.pseudoRoot.GetInfo(key))
    stage = Usd.Stage.Open(layer)
    for path in REMOVED_PRIMS.get(scene, ()):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"Missing VLNVerse correction target: {source}:{path}")
        prim.SetActive(False)
    if scene == "kujiale_0024":
        for path in ("/Root/Rendering/Lights/RectLight", "/Root/Rendering/Lights/RectLight_01"):
            light = UsdLux.RectLight(stage.GetPrimAtPath(path))
            if not light:
                raise RuntimeError(f"Missing VLNVerse light: {source}:{path}")
            _rect_light_extent(light.GetPrim())
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".usda", delete=False) as stream:
            temporary = Path(stream.name)
        layer.Export(str(temporary))
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
