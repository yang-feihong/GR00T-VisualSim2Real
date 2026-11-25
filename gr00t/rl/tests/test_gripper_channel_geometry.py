import numpy as np
from gr00t.rl.auto_open.gripper_channel_geometry import (
    jaw_channel_polygon, segment_in_channel, triangles_in_channel)


def swept_contour(points):
    triangles = []
    for a, b in zip(points[:-1], points[1:]):
        p = np.array([[a[0],-.04,a[1]], [b[0],-.04,b[1]],
                      [b[0],.04,b[1]], [a[0],.04,a[1]]])
        triangles.extend([p[[0,1,2]], p[[0,2,3]]])
    return np.asarray(triangles)


def test_spatial_handle_crosses_lateral_rim_but_not_floor_or_back():
    inner = swept_contour([[.04,.02],[.04,-.01],[.10,-.01]])
    polygon, contour = jaw_channel_polygon(inner, upper=False)
    assert np.allclose(contour[0], [.04,.02])
    # A real spatial triangle extends beyond both lateral edges of the jaw.
    handle = np.array([[[.06,-.06,0.],[.08,.06,0.],[.06,.06,.005]]])
    assert triangles_in_channel(handle, polygon).all()
    below = handle.copy(); below[...,2] -= .03
    assert not triangles_in_channel(below, polygon).any()
    behind = handle.copy(); behind[...,0] -= .05
    assert not triangles_in_channel(behind, polygon).any()


def test_upper_channel_rejects_back_and_above_but_allows_entry():
    polygon, _ = jaw_channel_polygon(swept_contour([[.04,.02],[.10,.02]]), upper=True)
    assert segment_in_channel([.05,0.], [.12,0.], polygon)
    assert not segment_in_channel([.05,.03], [.12,.03], polygon)
    assert not segment_in_channel([.03,0.], [.05,0.], polygon)


def test_nonconvex_channel_does_not_accept_only_the_endpoints():
    # This recess intersects the middle of a triangle edge, although the
    # endpoints individually lie in the channel.
    polygon = np.array([[0,0],[3,0],[3,3],[2,3],[2,1],[1,1],[1,3],[0,3]])
    assert not segment_in_channel([.5,2.], [2.5,2.], polygon)
    assert segment_in_channel([.5,.5], [2.5,.5], polygon)


def test_disconnected_hinge_patch_is_not_mistaken_for_the_functional_pad():
    main = swept_contour([[.04,.02],[.04,-.01],[.10,-.01]])
    hinge = swept_contour([[.02,.03],[.025,.04]])
    polygon, contour = jaw_channel_polygon(np.concatenate([main,hinge]), upper=False)
    assert contour[:,0].max() == .10
    assert segment_in_channel([.05,0], [.12,0], polygon)


def test_batched_spatial_triangle_audit_matches_interval_oracle_on_nonconvex_channel():
    polygon = np.array([[0,0],[3,0],[3,3],[2,3],[2,1],[1,1],[1,3],[0,3]])
    triangles = np.random.default_rng(51).uniform(-.2,3.2,(200,3,3))
    expected = [all(segment_in_channel(t[i,[0,2]], t[j,[0,2]], polygon)
                    for i,j in ((0,1),(1,2),(2,0))) for t in triangles]
    np.testing.assert_array_equal(triangles_in_channel(triangles, polygon), expected)
