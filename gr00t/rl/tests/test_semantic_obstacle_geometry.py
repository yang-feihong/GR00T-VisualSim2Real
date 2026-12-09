import numpy as np
import shapely
from shapely.geometry import box, Polygon, mapping, LineString

from gr00t.rl.scene.semantic_obstacle_geometry import project_height_band, door_assembly
from gr00t.rl.scene.window_sill_geometry import interior_sill_points


def test_header_above_door_does_not_close_the_low_opening():
    # One asset: two upright posts and a lintel above the obstacle height band.
    triangles = np.array([
        [[0,0,0],[0,.1,0],[0,.1,2.1]],
        [[0,0,0],[0,.1,2.1],[0,0,2.1]],
        [[1,0,0],[1,.1,0],[1,.1,2.1]],
        [[1,0,0],[1,.1,2.1],[1,0,2.1]],
        [[0,0,2.1],[1,0,2.1],[1,.1,2.1]],
        [[0,0,2.1],[1,.1,2.1],[0,.1,2.1]],
    ], dtype=float)
    projection = project_height_band(triangles)
    assert not projection.intersects(LineString([(.5,-.1),(.5,.2)]))
    assert projection.intersects(LineString([(0,-.1),(0,.2)]))


def test_sloping_triangle_is_clipped_before_projection():
    triangle = np.array([[[0,0,0],[2,0,2],[0,2,2]]], dtype=float)
    projection = project_height_band(triangle, .5, 1.)
    assert not projection.covers(shapely.Point(.1,.1))
    assert projection.covers(shapely.Point(.3,.3))
    assert not projection.covers(shapely.Point(.9,.9))


def test_own_door_panel_is_part_of_target_but_other_door_is_not():
    root = '/Root/InteractiveDoors/Door_one'
    door = dict(source_asset='old_door', runtime_frame_root=root+'/source_frame',
                footprint=mapping(box(0,-.1,1,0)))
    entities = [dict(id=root+'/door_panel/mesh'), dict(id=root+'/handle'),
                dict(id='/Root/InteractiveDoors/Door_two/door_panel/mesh')]
    footprints = {entities[0]['id']:box(0,0,1,.05),
                  entities[1]['id']:box(.4,.05,.6,.1),
                  entities[2]['id']:box(2,0,3,.1)}
    target,members = door_assembly(door, entities, footprints)
    assert target.covers(shapely.Point(.5,.08))
    assert not target.covers(shapely.Point(2.5,.05))
    assert entities[0]['id'] in members and entities[2]['id'] not in members


def test_rotated_square_probe_uses_its_projection_not_inscribed_circle():
    c = 2**-.5
    axis,normal = np.array([-c,c]),np.array([c,c])
    body = dict(axis=axis.tolist(),normal=normal.tolist(),along_min_m=0.,along_max_m=4.,
                depth_min_m=4.,depth_max_m=4.05,body_bottom_m=.9)
    room = Polygon([axis*a+normal*b for a,b in [(0,0),(4,0),(4,4),(0,4)]])
    xy = np.array([axis*2+normal*3.97,axis*2+normal*3.96])
    keep,_ = interior_sill_points(body,room,xy[:,0],xy[:,1],np.array([.9,.9]),
        support_width=.05,room_reach=.35,height_tolerance=.15)
    assert keep.tolist()==[False,True]
