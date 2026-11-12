"""Rendering corrections shared by tasks that load native room geometry."""


def hide_auxiliary_ground_mesh(stage, terrain_prim_path):
    """Show the native floor while preserving both sources of ground collision."""
    from pxr import UsdGeom, UsdPhysics

    path = f"{terrain_prim_path}/terrain/Environment/Geometry"
    mesh = stage.GetPrimAtPath(path)
    if not mesh.IsValid():
        # Physics-only terrain uses a single mesh for support and display.
        # Visibility may change; its collision schema and attributes may not.
        headless_path = f"{terrain_prim_path}/terrain/Environment"
        mesh = stage.GetPrimAtPath(headless_path)
        if not (mesh.IsValid() and mesh.IsA(UsdGeom.Mesh)
                and mesh.HasAPI(UsdPhysics.CollisionAPI)):
            raise RuntimeError(f"Expected auxiliary ground visual mesh at {path}")
    if not mesh.IsA(UsdGeom.Mesh):
        raise RuntimeError(f"Expected auxiliary ground visual mesh at {path}")
    # The sibling GroundPlane collider and native scene floor remain untouched.
    UsdGeom.Imageable(mesh).MakeInvisible()


def disable_task_camera_lights(stage):
    """A diagnostic camera must not change a scene provider's illumination."""
    from pxr import Usd, UsdLux
    camera_root = stage.GetPrimAtPath("/World/RGBCameras")
    if camera_root.IsValid():
        auxiliary = [
            prim for prim in Usd.PrimRange(camera_root)
            if prim.HasAPI(UsdLux.LightAPI)
        ]
        for prim in auxiliary:
            prim.SetActive(False)


def configure_vlnverse_scene_rendering(
    stage, terrain_prim_path, scene_roots, *, explicit_renderables=False
):
    """Use native room floors and lights for every VLNVerse task and replay."""
    from pxr import UsdLux

    from .scene_lighting import scope_scene_lights

    hide_auxiliary_ground_mesh(stage, terrain_prim_path)
    disable_task_camera_lights(stage)
    dome = stage.GetPrimAtPath("/World/DomeLight")
    if dome.IsValid() and dome.HasAPI(UsdLux.LightAPI):
        dome.SetActive(False)
    # Resolve links after robots, objects, doors and cameras have been created.
    scope_scene_lights(stage, scene_roots, explicit_renderables=explicit_renderables)
