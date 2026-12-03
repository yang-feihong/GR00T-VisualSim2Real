"""Arm colliders sharing link06 never become jaw geometry."""
import numpy as np
import torch
from pxr import Usd, UsdGeom

from gr00t.rl.robot_control.geometry import read_gripper_colliders, is_gripper_collider
from gr00t.rl.utils.b2z1_asset import ROBOT_USD


def _jaws(stage):
    return read_gripper_colliders(stage)


def test_authored_jaw_topology_ignores_changes_to_shared_arm_body():
    stage = Usd.Stage.Open(str(ROBOT_USD))
    stage.SetEditTarget(stage.GetSessionLayer())
    original = _jaws(stage)
    assert 'wrist' not in original
    assert len(original['fixed_contact_surfaces'].convex_parts_body) == 25
    assert len(original['moving_contact_surfaces'].convex_parts_body) == 24
    stage.GetPrimAtPath('/b2_description/link06/collisions').SetInstanceable(False)
    arm = stage.GetPrimAtPath('/b2_description/link06/collisions/arm_link06_0')
    assert arm.IsA(UsdGeom.Cylinder)
    assert not is_gripper_collider(arm.GetPath())
    UsdGeom.Cylinder(arm).GetRadiusAttr().Set(1.0)
    UsdGeom.Cylinder(arm).GetHeightAttr().Set(2.0)
    changed = _jaws(stage)
    for label, before in original.items():
        after = changed[label]
        assert before.source_paths == after.source_paths
        np.testing.assert_array_equal(before.points_body, after.points_body)
        for a, b in zip(before.convex_parts_body, after.convex_parts_body, strict=True):
            np.testing.assert_array_equal(a, b)
        assert all(is_gripper_collider(path) for path in after.source_paths)


def test_pick_keeps_arm_and_jaws_in_separate_parts():
    from gr00t.rl.pick.collision import ArmCollisionSamples
    model = ArmCollisionSamples.from_robot_usd(device='cpu')
    assert [i for i, _ in model.parts[:model.gripper_part_start]] == [0, 2, 3, 4, 6]
    stage = Usd.Stage.Open(str(ROBOT_USD))
    fixed = _jaws(stage)['fixed_contact_surfaces']
    torch.testing.assert_close(model.gripper_surface[0], torch.tensor(fixed.points_body))
    class Scene:
        def rigid_surface_clearance(self, p, q, local, **kwargs):
            seen.append(local)
            return p.new_ones(p.shape[:-1])
    seen = []
    roots = torch.zeros(1, 1, 13); roots[..., 3] = 1
    model.clearance(Scene(), roots, torch.zeros(1, 1, 6), include_gripper=False)
    assert len(seen) == model.gripper_part_start
    assert any(i == 6 for i, _ in model.parts[:model.gripper_part_start])


def test_shared_reader_respects_robot_root_and_semantic_scope():
    stage = Usd.Stage.CreateInMemory()
    for name in ('first', 'second'):
        root = stage.DefinePrim('/World/' + name, 'Xform')
        root.GetReferences().AddReference(str(ROBOT_USD))
    root = stage.GetPrimAtPath('/World/second')
    geometry = read_gripper_colliders(stage, root, scopes=('moving_finger',))
    assert list(geometry) == ['moving_finger']
    assert all(path.startswith('/World/second/') for path in geometry['moving_finger'].source_paths)


def test_whole_robot_keeps_arm_and_jaws_distinct_on_link06():
    from pxr import UsdPhysics
    from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel
    stage = Usd.Stage.Open(str(ROBOT_USD))
    joints = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    model = RobotCollisionModel(joints, 'cpu')
    shared_body = model.body_indices == model.names.index('link06')
    assert model.gripper_parts[shared_body].sum() == 25
    assert (~model.gripper_parts[shared_body]).sum() == 1
