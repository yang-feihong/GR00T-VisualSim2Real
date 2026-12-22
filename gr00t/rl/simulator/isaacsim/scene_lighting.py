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

    for root_path, _ in scene_roots:
        root = stage.GetPrimAtPath(root_path)
        # Episodes sharing an asset can deactivate different replacement or
        # mechanism subtrees. Resolve each composed root's active lights.
        light_paths = [
            prim.GetPath()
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
        if explicit_renderables:
            # Resolve one shared membership set per environment. Repeating the
            # full geometry list on every light makes large scenes expensive
            # for both USD serialization and Hydra/Fabric light-link import.
            renderables = Usd.CollectionAPI.Apply(stage.GetPrimAtPath(environment), 'sceneRenderables')
            renderables.CreateIncludeRootAttr(False)
            renderables.CreateExpansionRuleAttr(Usd.Tokens.explicitOnly)
            renderables.CreateIncludesRel().SetTargets(members)
            renderables.CreateExcludesRel().SetTargets([])
            members = [renderables.GetCollectionPath()]
        for light_path in light_paths:
            light = UsdLux.LightAPI(stage.GetPrimAtPath(light_path))
            _rect_light_extent(light.GetPrim())
            for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
                collection.CreateIncludeRootAttr(False)
                if explicit_renderables:
                    collection.CreateExpansionRuleAttr(Usd.Tokens.explicitOnly)
                collection.CreateIncludesRel().SetTargets(members)
                collection.CreateExcludesRel().SetTargets([])
