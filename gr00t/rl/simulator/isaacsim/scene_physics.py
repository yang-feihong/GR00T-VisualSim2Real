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


def clone_preserving_asset_specs(stage,paths,clone):
    """Preserve physics schemas, references and values across env0 cloning."""
    from pxr import Sdf
    layer=stage.GetRootLayer()
    saved=Sdf.Layer.CreateAnonymous('native_room_assets.usda')
    for path in paths:
        Sdf.CreatePrimInLayer(saved,Sdf.Path(path).GetParentPath())
        if not Sdf.CopySpec(layer,path,saved,path):
            raise RuntimeError('Could not preserve native room asset: '+path)
    result=clone()
    for path in paths:
        if not Sdf.CopySpec(saved,path,layer,path):
            raise RuntimeError('Could not restore native room asset: '+path)
    return result
