"""All deployment variants share the same minimally lowered torso top."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.utils.b2z1_asset import ROBOT_USD, ROBOT_URDF


@pytest.mark.parametrize('name', [
    'b2z1.usd', 'b2z1_mount_0_x0p22_y0_z0p17.usd',
    'b2z1_mount_90_x0p22_y0_z0p17.usd',
])
def test_deployment_torso_top_matches_visual_without_moving_other_faces(name):
    stage = Usd.Stage.Open(str(Path(ROBOT_USD).parent / name))
    base = stage.GetPrimAtPath('/b2_description/base_link')
    cube = stage.GetPrimAtPath('/b2_description/base_link/collisions/mesh_0/box')
    cache = UsdGeom.XformCache()
    inv = cache.GetLocalToWorldTransform(base).GetInverse()
    xf = np.asarray(cache.GetLocalToWorldTransform(cube) * inv)
    half = float(UsdGeom.Cube(cube).GetSizeAttr().Get()) / 2
    corners = np.array([[x, y, z] for x in (-half, half)
                        for y in (-half, half) for z in (-half, half)])
    corners = corners @ xf[:3, :3] + xf[3, :3]
    np.testing.assert_allclose(corners.min(0), [-.284, -.1475, -.1275], atol=2e-8)
    np.testing.assert_allclose(corners.max(0), [.284, .1475, .102], atol=2e-8)
    visual = stage.GetPrimAtPath('/b2_description/base_link/visuals/base_link_no_lidar/Scene/mesh')
    xf = np.asarray(cache.GetLocalToWorldTransform(visual) * inv)
    vertices = np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get())
    top = (vertices @ xf[:3, :3] + xf[3, :3])[:, 2].max()
    assert 0 <= top - corners[:, 2].max() < 1e-6
    # Geometry changes must not enable intra-articulation physical contact.
    assert base.GetAttribute('physxArticulation:enabledSelfCollisions').Get() is False
    assert cube.HasAPI(UsdPhysics.CollisionAPI)


@pytest.mark.parametrize('name', ['b2z1.urdf', 'b2z1_base.urdf'])
def test_urdf_torso_has_same_five_fixed_faces_and_lowered_top(name):
    root = ET.parse(Path(ROBOT_URDF).with_name(name)).getroot()
    body = root.find("link[@name='base_link']")
    collision = body.find('collision')
    size = np.fromstring(collision.find('geometry/box').get('size'), sep=' ')
    center = np.fromstring(collision.find('origin').get('xyz'), sep=' ')
    np.testing.assert_allclose(center - size/2, [-.284, -.1475, -.1275], atol=1e-12)
    np.testing.assert_allclose(center + size/2, [.284, .1475, .102], atol=1e-12)
    assert body.find('inertial/mass').get('value') == '35.86'
