"""Solid signs must follow convex volume, without filling concave CAD voids."""
import numpy as np
import pytest
import torch
from pathlib import Path


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_authored_open_convex_cad_outside_points_stay_outside(device):
    from gr00t.rl.auto_open.joint_grasp import MeshDistance

    # Actual fixed-hand component from the seed9/171 release counterexamples.
    # It has 12 boundary edges; both points are outside its convex halfspaces.
    path = Path(__file__).with_name("fixtures") / "grasp_convex_sign_regression.npz"
    with np.load(path, allow_pickle=False) as data:
        mesh = MeshDistance(data["triangles"], device)
        points = torch.as_tensor(data["outside_points"], device=device)
        expected = data["outside_distance_m"]
    distance, _ = mesh.query(points, maximum_distance=.02)
    np.testing.assert_allclose(distance.cpu().numpy(), expected, atol=1e-7, rtol=0)


def test_capsule_prefilter_uses_the_same_authored_solid_sign(device):
    from types import SimpleNamespace
    from gr00t.rl.auto_open.joint_grasp import MeshDistance, GripperContactModel

    path = Path(__file__).with_name("fixtures") / "grasp_convex_sign_regression.npz"
    with np.load(path, allow_pickle=False) as data:
        mesh = MeshDistance(data["triangles"], device)
        points = torch.as_tensor(data["outside_points"], device=device)
        expected = data["outside_distance_m"]
    model = SimpleNamespace(
        fixed=mesh, moving=mesh, pivot=points.new_zeros(3),
        moving_pose=lambda angles: angles.new_tensor([1., 0., 0., 0.]).expand(len(angles), 4),
    )
    axis = points.new_tensor([0., 1., 0.]).expand_as(points)
    zero = points.new_zeros(len(points))
    fixed, moving, _, _ = GripperContactModel.distances(model, points, axis, zero, zero, zero)
    for distance in (fixed, moving):
        np.testing.assert_allclose(distance.cpu().numpy(), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("open_base", [False, True])
def test_convex_mixed_winding_does_not_invent_outside_penetration(device, open_base):
    from gr00t.rl.auto_open.joint_grasp import MeshDistance

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * .01
    # The diagonal face is reversed. All authored faces still lie on the hull.
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 3, 2]])
    if open_base:
        faces = faces[1:]
    mesh = MeshDistance(vertices[faces], device)
    points = torch.tensor([[.004, .004, .004], [.001, .001, .001]], device=device)
    distance, _ = mesh.query(points, maximum_distance=.02)
    # The first point is inside the AABB but outside x+y+z <= .01.
    assert float(distance[0]) == pytest.approx(.002 / np.sqrt(3), abs=1e-7)
    assert float(distance[1]) == pytest.approx(-.001, abs=1e-7)


def test_concave_component_keeps_its_open_notch(device):
    from gr00t.rl.auto_open.joint_grasp import MeshDistance

    polygon = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]) * .01
    bottom = np.column_stack((polygon, np.zeros(6)))
    top = bottom + np.array([0, 0, .01])
    vertices = np.concatenate((bottom, top))
    cap = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    faces = [*cap[:, [0, 2, 1]], *(cap + 6)]
    for i in range(6):
        j = (i + 1) % 6
        faces.extend([[i, j, j + 6], [i, j + 6, i + 6]])
    mesh = MeshDistance(vertices[np.array(faces)], device)
    points = torch.tensor([[.0125, .0125, .005], [.005, .005, .005]], device=device)
    distance, _ = mesh.query(points, maximum_distance=.02)
    assert float(distance[0]) == pytest.approx(.0025, abs=1e-7)
    assert float(distance[1]) == pytest.approx(-.005, abs=1e-7)
