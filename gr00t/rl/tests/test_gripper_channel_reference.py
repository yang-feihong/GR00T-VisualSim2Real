"""Behavioral examples for the proposed margin REGION, not production gates."""
import numpy as np
from gr00t.rl.auto_open.gripper_channel_reference import channel_margin, segment_margin


def rectangle(x0, y0, x1, y1):
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], dtype=float)


def test_crosswise_handle_can_enter_without_waiving_side_or_back_margin():
    # Width cross-section of a jaw. The contact channel extends laterally,
    # allowing a long handle across the rim, 1 mm above the inner floor.
    jaw = rectangle(-40, -20, 40, 0)
    channel = rectangle(-200, 0, 200, 40)
    handle = np.column_stack((np.linspace(-60, 60, 241), np.ones(241)))
    solid, margin, _ = channel_margin(handle, [jaw], channel, 10)
    assert not solid.any() and not margin.any()
    # Exterior side and back remain restricted, even with the channel present.
    points = np.array([[-49,-10], [0,-29], [-50,-10], [0,-30]])
    solid, margin, _ = channel_margin(points, [jaw], channel, 10)
    assert not solid.any()
    np.testing.assert_array_equal(margin, [True, True, False, False])


def test_rounded_exterior_corner_keeps_full_ten_mm_margin():
    jaw = rectangle(-40, -20, 40, 0)
    channel = rectangle(-200, 0, 200, 40)
    # Face-normal prisms alone would miss these diagonal corner approaches.
    points = np.array([[-46,-26], [-48,-28]])
    solid, margin, distance = channel_margin(points, [jaw], channel, 10)
    assert not solid.any()
    np.testing.assert_array_equal(margin, [True, False])
    np.testing.assert_allclose(distance, [np.sqrt(72), np.sqrt(128)])


def test_channel_cannot_remove_original_solid_even_if_authored_too_large():
    jaw = rectangle(-40, -20, 40, 0)
    oversized = rectangle(-200, -100, 200, 100)
    points = np.array([[0,-10], [40,-10], [0,0]])
    solid, margin, _ = channel_margin(points, [jaw], oversized, 10)
    assert solid.all() and not margin.any()


def test_side_view_entry_back_wall_and_contact_are_distinct():
    solids = [rectangle(20,-20,40,30), rectangle(40,-20,100,-10),
              rectangle(40,20,100,30)]
    channel = rectangle(40,-10,200,20)
    points = np.array([[110,5], [70,5], [11,5], [30,5], [70,21]])
    solid, margin, _ = channel_margin(points, solids, channel, 10)
    np.testing.assert_array_equal(solid, [False,False,False,True,True])
    np.testing.assert_array_equal(margin, [False,False,True,False,False])


def test_original_decomposition_overlap_does_not_create_an_external_margin():
    solids = [rectangle(-40,-20,5,0), rectangle(-5,-20,40,0)]
    channel = rectangle(-200,0,200,40)
    points = np.column_stack((np.linspace(-60,60,241), np.full(241,1.)))
    solid, margin, _ = channel_margin(points, solids, channel, 10)
    assert not solid.any() and not margin.any()


def test_whole_segment_audit_finds_an_obstacle_between_distant_endpoints():
    jaw = rectangle(-.005, -.005, .005, .005)
    far_channel = rectangle(2, 2, 3, 3)
    assert segment_margin([-1,0], [1,0], [jaw], far_channel, .01) == (True, True)
    assert segment_margin([-1,.014], [1,.014], [jaw], far_channel, .01) == (False, True)
    assert segment_margin([-1,.016], [1,.016], [jaw], far_channel, .01) == (False, False)


def test_entire_crosswise_handle_and_exterior_diagonal_segment():
    jaw = rectangle(-40, -20, 40, 0)
    channel = rectangle(-200, 0, 200, 40)
    assert segment_margin([-60,1], [60,1], [jaw], channel, 10) == (False, False)
    assert segment_margin([-60,-26], [-41,-26], [jaw], channel, 10) == (False, True)


def test_channel_boundary_roundoff_does_not_create_a_picometre_rejection():
    from gr00t.rl.auto_open.gripper_channel_reference import polygon_membership
    channel = rectangle(-200,-10,200,20)
    assert polygon_membership(np.array([[0,-10-2.6e-9]]), channel)[0]
    # A real one-micron discrepancy is far outside this numerical allowance.
    assert not polygon_membership(np.array([[0,-10-.001]]), channel)[0]
