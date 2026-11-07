"""Small, reproducible USD overlays; downloaded VLNVerse assets stay intact."""

import hashlib
import os
from pathlib import Path
import tempfile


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


def _rect_light_extent(prim):
    from pxr import Gf, UsdLux

    light = UsdLux.RectLight(prim)
    if not light:
        return
    width, height = light.GetWidthAttr().Get(), light.GetHeightAttr().Get()
    prim.GetAttribute("extent").Set([
        Gf.Vec3f(-width / 2, -height / 2, 0),
        Gf.Vec3f(width / 2, height / 2, 0),
    ])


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


def scope_scene_lights(stage, scene_roots, *, explicit_renderables=False):
    """Link illumination and shadows to the owning episode, including its robot."""
    from pxr import Usd, UsdGeom, UsdLux

    paths_by_asset = {}
    for root_path, asset in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if asset not in paths_by_asset:
            paths_by_asset[asset] = [
                prim.GetPath().MakeRelativePath(root.GetPath())
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdLux.LightAPI)
            ]
        environment = root.GetPath().GetParentPath()
        members = [environment]
        if explicit_renderables:
            # FSD expands ancestor links over the whole heterogeneous stage.
            # Exact geometry paths preserve illumination/shadow membership
            # without that expansion, including meshes in instance proxies.
            members = [
                prim.GetPath()
                for prim in Usd.PrimRange(
                    stage.GetPrimAtPath(environment), Usd.TraverseInstanceProxies()
                )
                if prim.IsA(UsdGeom.Gprim)
            ]
        for relative in paths_by_asset[asset]:
            light = UsdLux.LightAPI(stage.GetPrimAtPath(root.GetPath().AppendPath(relative)))
            _rect_light_extent(light.GetPrim())
            for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
                collection.CreateIncludeRootAttr(False)
                if explicit_renderables:
                    collection.CreateExpansionRuleAttr(Usd.Tokens.explicitOnly)
                collection.CreateIncludesRel().SetTargets(members)
                collection.CreateExcludesRel().SetTargets([])
