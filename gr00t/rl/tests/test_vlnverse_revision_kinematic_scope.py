"""Static kinematic background and moving mechanism roles remain distinct."""
from pxr import Usd,UsdGeom,UsdPhysics

from gr00t.rl.vlnverse_doors.revision_kinematic_scope import background_kinematic,protected_for_clearance


def test_kinematic_background_is_static_but_registered_moving_door_is_protected():
    stage=Usd.Stage.CreateInMemory()
    for name in ('Cabinet','Dynamic'):
        prim=UsdGeom.Xform.Define(stage,'/Root/'+name).GetPrim()
        api=UsdPhysics.RigidBodyAPI.Apply(prim)
        api.CreateRigidBodyEnabledAttr(True)
        api.CreateKinematicEnabledAttr(name=='Cabinet')
        mesh=UsdGeom.Mesh.Define(stage,'/Root/'+name+'/Mesh').GetPrim()
        assert background_kinematic(mesh)==(name=='Cabinet')
        assert protected_for_clearance(mesh)==(name=='Dynamic')
    prim=UsdGeom.Xform.Define(stage,'/Root/InteractiveDoors/Door_a/door_panel').GetPrim()
    api=UsdPhysics.RigidBodyAPI.Apply(prim);api.CreateKinematicEnabledAttr(True)
    mesh=UsdGeom.Mesh.Define(stage,str(prim.GetPath())+'/Mesh').GetPrim()
    assert not background_kinematic(mesh)
    assert protected_for_clearance(mesh)
