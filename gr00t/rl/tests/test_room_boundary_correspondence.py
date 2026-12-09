import numpy as np
from shapely.geometry import Polygon, LineString, box
from gr00t.rl.scene.room_boundary_correspondence import native_room_boundary_path


def test_simplified_chord_outside_room_returns_actual_boundary_without_room_expansion():
    # The simplified top chord is outside the room except at its endpoints.
    room=Polygon([(0,0),(1,0),(1,1),(.98,.991),(.02,.991),(0,1)])
    chord=LineString([(1,1),(0,1)])
    assert not room.buffer(.001).covers(chord)
    path=native_room_boundary_path(room,chord,.02)
    assert path is not None and room.covers(path)
    assert len(path.coords)==4
    assert room.buffer(.001).covers(LineString([(.5,.7),(.5,.991)]))


def test_boundary_wrap_keeps_direction_and_does_not_take_long_way_around_room():
    room=box(0,0,1,1)
    segment=LineString([(.2,0),(.8,0)])
    path=native_room_boundary_path(room,segment,.02)
    np.testing.assert_allclose(path.coords,segment.coords)
    assert abs(path.length-.6)<1e-12


def test_unrelated_or_cross_room_chord_has_no_native_correspondence():
    room=box(0,0,1,1)
    assert native_room_boundary_path(room,LineString([(.1,.5),(.9,.5)]),.02) is None
    concave=Polygon([(0,0),(2,0),(2,2),(1.2,2),(1.2,.7),(.8,.7),(.8,2),(0,2)])
    assert native_room_boundary_path(concave,LineString([(0,2),(2,2)]),.02) is None


def test_multi_room_correspondence_does_not_join_different_room_boundaries():
    rooms=box(0,0,1,1).union(box(2,0,3,1))
    assert native_room_boundary_path(rooms,LineString([(1,.5),(2,.5)]),.02) is None
