"""The subpixel fast path must preserve OpenCV's exact occupied cells."""
import numpy as np
import pytest
import itertools

from gr00t.rl.vlnverse_doors.catalog import CollisionGrid, clip_height


@pytest.mark.parametrize('separate_canvas', [False, True])
def test_bulk_subpixel_fill_matches_individual_opencv_polygons(separate_canvas):
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(717)
    centers = rng.uniform(-2.5, 2.5, (2000, 1, 3))
    sizes = rng.choice([1e-6, .001, .01, .08, 1.], (2000, 1, 1))
    triangles = centers + rng.uniform(-1., 1., (2000, 3, 3)) * sizes
    # Vertical faces exercise clipping to four/five vertices whose XY values
    # can still collapse to a single pixel, including beyond the finite map.
    triangles[:200, :, 2] = [-1., .5, 2.]
    grid = CollisionGrid([-2., -2.], [2., 2.], .02)
    expected = np.zeros_like(grid.occupied)
    selected = triangles[(triangles[:, :, 2].max(1) >= .015)
                         & (triangles[:, :, 2].min(1) <= 1.6)]
    polygons, counts = clip_height(selected, np.full(len(selected), 3), .015, True)
    polygons, counts = clip_height(polygons, counts, 1.6, False)
    for polygon, count in zip(grid.pixels(polygons[:, :, :2]), counts):
        if count >= 3:
            cv2.fillConvexPoly(expected, polygon[:count], 1)
    canvas = np.zeros_like(expected) if separate_canvas else grid.occupied
    grid.paint(triangles, lower_z=.015, upper_z=1.6, canvas=canvas)
    np.testing.assert_array_equal(canvas, expected)
    if separate_canvas:
        assert not grid.occupied.any()


def test_every_two_by_two_pixel_triangle_matches_opencv():
    cv2 = pytest.importorskip('cv2')
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for corners in itertools.product(cells, repeat=3):
        polygon = np.asarray(corners, dtype=np.int32)
        expected = np.zeros((2, 2), np.uint8)
        cv2.fillConvexPoly(expected, polygon, 1)
        actual = np.zeros_like(expected)
        actual[polygon[:, 1], polygon[:, 0]] = 1
        np.testing.assert_array_equal(actual, expected)
