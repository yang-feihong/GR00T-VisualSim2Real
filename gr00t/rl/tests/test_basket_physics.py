"""Real-asset invariants for the independent basket collision body."""
import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from gr00t.rl.robot_control.basket_physics import install_basket_body
from gr00t.rl.utils.b2z1_asset import ROBOT_USD

pytestmark = pytest.mark.usefixtures('physx_schema')


def mass_properties(prim):
    api = UsdPhysics.MassAPI(prim)
    axes = np.asarray(Gf.Matrix3d(Gf.Quatd(api.GetPrincipalAxesAttr().Get()))).T
    return (float(api.GetMassAttr().Get()), np.array(api.GetCenterOfMassAttr().Get()),
            axes @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ axes.T)


def test_real_basket_shapes_mass_and_filtering():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/World/Robot').GetPrim()
    root.GetReferences().AddReference(str(ROBOT_USD))
    base = stage.GetPrimAtPath('/World/Robot/base_link')
    before = mass_properties(base)
    cache = UsdGeom.XformCache()
    source = stage.GetPrimAtPath('/World/Robot/base_link/back_box_collisions')
    original = {p.GetName(): (float(UsdGeom.Cube(p).GetSizeAttr().Get()),
                             np.array(cache.GetLocalToWorldTransform(p)))
                for p in Usd.PrimRange(source) if p.HasAPI(UsdPhysics.CollisionAPI)}
    visual_before = str(stage.GetPrimAtPath('/World/Robot/base_link/visuals/back_box').GetPrimStack())
    assert install_basket_body(stage, '/World/Robot')
    assert len(original) == 63
    basket = stage.GetPrimAtPath('/World/RobotBasket')
    assert basket.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdGeom.Imageable(basket).ComputeVisibility() == 'invisible'
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/RobotBasket/Mount'))
    assert joint.GetExcludeFromArticulationAttr().Get() is True
    assert joint.GetCollisionEnabledAttr().Get() is False
    assert [str(p) for p in joint.GetBody0Rel().GetTargets()] == ['/World/Robot/base_link']
    assert base.GetAttribute('physxArticulation:enabledSelfCollisions').Get() is False
    cache.Clear()
    for name, (size, matrix) in original.items():
        old = stage.GetPrimAtPath(str(source.GetPath())+'/'+name)
        new = stage.GetPrimAtPath('/World/RobotBasket/'+name)
        assert UsdPhysics.CollisionAPI(old).GetCollisionEnabledAttr().Get() is False
        assert UsdPhysics.CollisionAPI(new).GetCollisionEnabledAttr().Get() is True
        assert UsdGeom.Cube(new).GetSizeAttr().Get() == size
        np.testing.assert_allclose(cache.GetLocalToWorldTransform(new), matrix, atol=1e-8)
    assert str(stage.GetPrimAtPath('/World/Robot/base_link/visuals/back_box').GetPrimStack()) == visual_before
    first, second = mass_properties(base), mass_properties(basket)
    mass, center, tensor = before
    assert first[0] + second[0] == pytest.approx(mass, abs=2e-6)
    np.testing.assert_allclose((first[0]*first[1]+second[0]*second[1])/mass, center, atol=1e-8)
    combined = np.zeros((3,3))
    for m,c,i in [first, second]:
        d=c-center
        combined += i + m*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
        assert np.linalg.eigvalsh(i).min()>0
    np.testing.assert_allclose(combined,tensor,atol=5e-7)


def test_robot_without_basket_is_unchanged():
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage,'/Robot/base_link')
    before=stage.GetRootLayer().ExportToString()
    assert install_basket_body(stage,'/Robot') is False
    assert stage.GetRootLayer().ExportToString()==before


def test_inherited_environment_does_not_partition_base_mass_twice():
    stage = Usd.Stage.CreateInMemory()
    robot = UsdGeom.Xform.Define(stage, '/World/env_0/Robot').GetPrim()
    robot.GetReferences().AddReference(str(ROBOT_USD))
    inherited = UsdGeom.Xform.Define(stage, '/World/env_1/Robot').GetPrim()
    inherited.GetInherits().AddInherit(robot.GetPath())
    assert install_basket_body(stage, '/World/env_0/Robot')
    assert install_basket_body(stage, '/World/env_1/Robot')
    first = mass_properties(stage.GetPrimAtPath('/World/env_0/Robot/base_link'))
    second = mass_properties(stage.GetPrimAtPath('/World/env_1/Robot/base_link'))
    for a,b in zip(first,second):
        np.testing.assert_allclose(a,b,atol=1e-7)


@pytest.mark.parametrize('count', [1, 3])
def test_camera_restore_keeps_external_basket_on_recorded_base_without_physics(count):
    import torch
    from types import SimpleNamespace
    from gr00t.rl.pick.replay import restore_frame
    class Body:
        def write_root_state_to_sim(self, state):
            self.state = state.clone()
        def write_joint_state_to_sim(self, q, qd):
            pass
        def update(self, dt):
            pass
    env = SimpleNamespace(robot=Body(), robot_basket=Body(), pick_object=Body(),
                          pick_distractors=[], dt=.02,
                          sim=SimpleNamespace(forward=lambda: None,
                              step=lambda: pytest.fail('Replay must not step physics')))
    roots = torch.zeros(1, count, 13)
    roots[..., 0] = torch.arange(count) + 17.
    roots[..., 3] = 1
    pre = dict(root_states=roots, object_state=roots+2,
               dof_pos=torch.zeros(1,count,19), dof_vel=torch.zeros(1,count,19))
    restore_frame(env, pre, 0)
    torch.testing.assert_close(env.robot_basket.state, roots[0])
    torch.testing.assert_close(env.robot_basket.state, env.robot.state)


def test_whole_environment_clone_reuses_inherited_basket_without_double_partition():
    stage = Usd.Stage.CreateInMemory()
    env0 = UsdGeom.Xform.Define(stage, '/World/envs/env_0').GetPrim()
    robot = UsdGeom.Xform.Define(stage, '/World/envs/env_0/Robot').GetPrim()
    robot.GetReferences().AddReference(str(ROBOT_USD))
    env1 = UsdGeom.Xform.Define(stage, '/World/envs/env_1').GetPrim()
    env1.GetInherits().AddInherit(env0.GetPath())
    assert install_basket_body(stage, '/World/envs/env_0/Robot')
    before = stage.GetRootLayer().ExportToString()
    assert install_basket_body(stage, '/World/envs/env_1/Robot')
    assert stage.GetRootLayer().ExportToString() == before
    for body in ('Robot/base_link', 'RobotBasket'):
        first = mass_properties(stage.GetPrimAtPath('/World/envs/env_0/' + body))
        second = mass_properties(stage.GetPrimAtPath('/World/envs/env_1/' + body))
        for a, b in zip(first, second):
            np.testing.assert_allclose(a, b)
    mount = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/envs/env_1/RobotBasket/Mount'))
    assert list(map(str, mount.GetBody0Rel().GetTargets())) == ['/World/envs/env_1/Robot/base_link']
    assert list(map(str, mount.GetBody1Rel().GetTargets())) == ['/World/envs/env_1/RobotBasket']
    with pytest.raises(ValueError, match='already installed'):
        install_basket_body(stage, '/World/envs/env_0/Robot')
