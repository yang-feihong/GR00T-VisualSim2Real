"""Scene-owned illumination and shadow isolation for any scene provider."""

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
