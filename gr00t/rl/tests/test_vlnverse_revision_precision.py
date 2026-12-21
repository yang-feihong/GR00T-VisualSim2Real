"""Large CAD origins must not weaken the one-micrometre export budget."""
import numpy as np
from pxr import Gf,Usd,UsdGeom,UsdPhysics

from gr00t.rl.vlnverse_doors.revision_precision import write_collision_precise
from gr00t.rl.vlnverse_doors.initial_clearance import collision_triangles


def test_centered_child_preserves_source_points_and_large_origin_accuracy():
    stage=Usd.Stage.CreateInMemory()
    mesh=UsdGeom.Mesh.Define(stage,'/Root/Wall')
    points=np.array([[1e6,0,0],[1.002e6,0,0],[1e6,2000,0]],dtype=np.float32)
    mesh.CreatePointsAttr(points.tolist());mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0,1,2])
    UsdGeom.Xformable(mesh).AddScaleOp().Set(Gf.Vec3f(.001,.001,.001))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    intended=np.array([[[1000.000123,.2,0],[1001.1,.2,0],[1000.000123,1.3,0]]])
    result=write_collision_precise(stage,mesh.GetPrim(),intended)
    assert result['precision_export']=='centered_local_points_double_translation_v1'
    assert result['maximum_roundtrip_error_m']<=1e-6
    np.testing.assert_array_equal(np.asarray(mesh.GetPointsAttr().Get()),points)
    actual=collision_triangles(stage.GetPrimAtPath(result['collision']),UsdGeom.XformCache())
    np.testing.assert_allclose(actual,intended,rtol=0,atol=1e-6)
    assert UsdPhysics.CollisionAPI(mesh.GetPrim()).GetCollisionEnabledAttr().Get() is False
