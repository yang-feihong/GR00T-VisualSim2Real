"""Physics ownership and cloning for imported rooms, independent of task."""

def disable_embedded_physics_scenes(stage, scene_roots):
    """Inspect each unique USD hierarchy once, then author only the necessary overrides."""
    from pxr import Usd, UsdPhysics

    relative_paths = {}
    disabled = 0
    for root_path, asset_path in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            raise RuntimeError(f"Missing imported scene root: {root_path}")
        if asset_path not in relative_paths:
            relative_paths[asset_path] = [
                prim.GetPath().MakeRelativePath(root.GetPath())
                for prim in Usd.PrimRange(root)
                if prim.IsA(UsdPhysics.Scene)
            ]
        for relative in relative_paths[asset_path]:
            stage.GetPrimAtPath(root.GetPath().AppendPath(relative)).SetActive(False)
            disabled += 1
    return disabled


def clone_preserving_asset_specs(stage, paths, clone, *, isolate_paths=()):
    """Preserve typed USD specs without serializing geometry through JSON.

    Isolated asset roots also mask children inherited from env0 that were not
    present in that episode. USD arrays, schemas and references retain types.
    """
    from pxr import Sdf, Usd

    paths = tuple(paths)
    before = {
        path: {prim.GetPath() for prim in Usd.PrimRange(stage.GetPrimAtPath(path))}
        for path in isolate_paths
    }
    layer = stage.GetRootLayer()
    saved = Sdf.Layer.CreateAnonymous("episode_assets.usda")
    with Sdf.ChangeBlock():
        for path in paths:
            Sdf.CreatePrimInLayer(saved, Sdf.Path(path).GetParentPath())
            if not Sdf.CopySpec(layer, path, saved, path):
                raise RuntimeError("Could not preserve native asset: " + path)
    result = clone()
    with Sdf.ChangeBlock():
        for path in paths:
            if not Sdf.CopySpec(saved, path, layer, path):
                raise RuntimeError("Could not restore native asset: " + path)
    extras = set()
    for path, expected in before.items():
        extras.update(prim.GetPath() for prim in Usd.PrimRange(stage.GetPrimAtPath(path))
                      if prim.GetPath() not in expected)
    with Sdf.ChangeBlock():
        for path in sorted(extras):
            Sdf.CreatePrimInLayer(layer, path).SetInfo("active", False)
    return result
