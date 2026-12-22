"""Native box floors and the portico are support, while box walls stay obstacles."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.scene.collision_grid import read_collision_surfaces
from gr00t.rl.scene.scene_geometry import surface_type
from gr00t.rl.simulator.isaacsim.scene_semantics import is_walkable_ground_path


def test_three_ground_levels_and_box_wall_share_the_native_query_reader(tmp_path):
    path = tmp_path / 'scene.usda'
    stage = Usd.Stage.CreateNew(str(path))
    def box(name, half, center):
        cube = UsdGeom.Cube.Define(stage, name)
        cube.CreateSizeAttr(2.)
        cube.AddTranslateOp().Set(center)
        cube.AddScaleOp().Set(half)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube
    box('/Root/Office/Floors_219/Tile/Collider', (5., 5., .0025), (0., 0., -.0025))
    box('/Root/Outdoor_ground/Collider', (5., 5., .25), (0., 0., -.27))
    # Source portico uses a Mesh rather than a native Cube.
    portico = UsdGeom.Mesh.Define(stage, '/Root/BuildingRectExpansion/EntrancePorticoFloor')
    portico.CreatePointsAttr([(-2.,-2.,.005),(2.,-2.,.005),(2.,2.,.005),(-2.,2.,.005)])
    portico.CreateFaceVertexCountsAttr([4]);portico.CreateFaceVertexIndicesAttr([0,1,2,3])
    UsdPhysics.CollisionAPI.Apply(portico.GetPrim())
    box('/Root/Wall/Collider', (.1, 2., .5), (3., 0., .5))
    stage.GetRootLayer().Save()
    before = path.read_bytes()
    obstacles, support, _ = read_collision_surfaces(path, include_support=True)
    # The two bottom triangles at ground level are admitted ground.
    assert len(obstacles) == 10
    assert (obstacles[:,:,0].min() > 2.8)
    levels = np.unique(np.round(support[:,:,2].mean(-1), 4))
    for z in (-.02, 0., .005):
        assert np.isclose(levels, z).any()
    assert path.read_bytes() == before
    assert stage.GetPrimAtPath('/Root/Wall/Collider').IsA(UsdGeom.Cube)


def test_native_ground_names_do_not_include_floor_lamps():
    paths = ['/World/Office/Floors_219/Floor_12x4/Collider_215',
             '/World/Outdoor_ground/Collider_3079',
             '/World/BuildingRectExpansion/EntrancePorticoFloor']
    for path in paths:
        assert is_walkable_ground_path(path)
        assert surface_type(path) == 0
    assert not is_walkable_ground_path('/World/floor_lamp_001')
