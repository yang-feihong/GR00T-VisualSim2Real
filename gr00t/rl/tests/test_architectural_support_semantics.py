"""Geometric contract checks for the offline architectural semantic extension."""
import numpy as np
import shapely
from shapely.geometry import box, mapping, shape
from gr00t.rl.scene.architectural_support_semantics import architectural_regions


def fixture_scene():
    room = dict(id='room', label='客厅1', type_confirmed=True, geometry=mapping(box(0,0,4,4)))
    wall = dict(id='wall', raw_class='wall', footprint=mapping(box(-.1,-.1,4.1,4.1).difference(box(0,0,4,4))),
                min_xyz=[-.1,-.1,0], max_xyz=[4.1,4.1,3], source_primitives=['wall_mesh'])
    owner = np.zeros((45,45), np.int32);height=np.zeros_like(owner,dtype=float)
    # A real window ledge lies beyond the floor room polygon.
    window = dict(id='window', raw_class='window', footprint=mapping(box(4,1,4.3,3)),
                  min_xyz=[4,1,.9], max_xyz=[4.3,3,2], source_primitives=['window_mesh'])
    owner[12:29,41:44]=1;height[12:29,41:44]=.9
    support=dict(objects=[dict(asset='floor',owner_id=0,raw_class='floor'),dict(asset='window',owner_id=1,raw_class='window')])
    return [wall,window],[room],support,owner,height


def window_evidence():
    return dict(window=dict(axis=[0,1],normal=[1,0],along_min_m=1.,along_max_m=3.,
        depth_min_m=4.,depth_max_m=4.05,body_bottom_m=.9,body_top_m=2.))


def test_outside_window_support_is_not_the_rooms_windowsill():
    entities,rooms,support,owner,height=fixture_scene()
    candidates,issues=architectural_regions(entities,rooms,support,owner,height,0,0,.1,
        window_bodies=window_evidence())
    assert not any(c['relation']=='windowsill_on' for c in candidates)
    assert any(i['kind']=='window_has_no_interior_sill' for i in issues)


def test_wall_owned_inner_sill_is_found_and_frame_is_excluded():
    entities,rooms,support,owner,height=fixture_scene()
    # The wall footprint may extend beyond the room-floor boundary.
    support['objects'].append(dict(asset='wall',owner_id=2,raw_class='wall'))
    owner[12:29,38:40]=2;height[12:29,38:40]=.9
    owner[12:29,40]=1;height[12:29,40]=.922
    candidates,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1,
        window_bodies=window_evidence())
    windows=[c for c in candidates if c['relation']=='windowsill_on']
    assert len(windows)==1 and windows[0]['mask'].sum()==34
    assert (owner[windows[0]['mask']]==2).all()
    assert not windows[0]['mask'][:,40:].any()


def test_opposite_rooms_receive_only_their_own_side():
    entities,rooms,support,owner,height=fixture_scene()
    rooms.append(dict(id='other',label='另一个房间',type_confirmed=True,
        geometry=mapping(box(4.05,0,8,4))))
    owner[12:29,38:40]=1;height[12:29,38:40]=.9
    candidates,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1,
        window_bodies=window_evidence())
    windows={c['room_id']:c for c in candidates if c['relation']=='windowsill_on'}
    assert set(windows)=={'room','other'}
    assert not windows['room']['mask'][:,40:].any()
    assert not windows['other']['mask'][:,:41].any()
    assert not (windows['room']['mask'] & windows['other']['mask']).any()


def test_nearby_furniture_is_not_relabelled_as_a_sill():
    entities,rooms,support,owner,height=fixture_scene()
    support['objects'].append(dict(asset='cabinet',owner_id=2,raw_class='cabinet'))
    owner[12:29,38:40]=2;height[12:29,38:40]=.9
    candidates,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1,
        window_bodies=window_evidence())
    assert not any(c['relation']=='windowsill_on' for c in candidates)


def test_missing_vertical_body_evidence_does_not_invent_a_sill():
    entities,rooms,support,owner,height=fixture_scene()
    candidates,issues=architectural_regions(entities,rooms,support,owner,height,0,0,.1)
    assert not any(c['relation']=='windowsill_on' for c in candidates)
    assert any(i['kind']=='window_body_unresolved' for i in issues)


def test_no_wall_evidence_does_not_turn_floor_edges_into_wall_semantics():
    entities,rooms,support,owner,height=fixture_scene()
    candidates,_=architectural_regions(entities[1:],rooms,support,owner,height,0,0,.1)
    assert not any(c['relation'] in ('corner_floor','beside_wall_floor') for c in candidates)


def test_door_opening_splits_walls_and_corner_cap_is_radial():
    entities,rooms,support,owner,height=fixture_scene()
    doors=[dict(footprint=mapping(box(1,-.2,2,.1)))]
    candidates,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1,doors)
    for c in candidates:
        if c['relation']=='beside_wall_floor':
            assert shape(c['anchor']['geometry']).intersection(box(1.01,-.01,1.99,.01)).length==0
        if c['relation']=='corner_floor':
            y,x=np.nonzero(c['mask']);p=shape(c['anchor']['geometry'])
            assert (shapely.distance(shapely.points(x*.1,y*.1),p)<=.5+1e-9).all()
    assert len([c for c in candidates if c['relation']=='corner_floor'])==4


def test_wall_side_keeps_free_floor_in_front_of_furniture():
    entities,rooms,support,owner,height=fixture_scene()
    def left_side(items):
        return next(c for c in items if c['relation']=='beside_wall_floor'
                    and shape(c['anchor']['geometry']).bounds[0]==0
                    and shape(c['anchor']['geometry']).bounds[2]==0)
    before,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1)
    assert left_side(before)['mask'][20,1]
    entities.append(dict(id='cabinet',raw_class='cabinet',footprint=mapping(box(.15,1.8,.25,2.2)),
                         min_xyz=[.15,1.8,0],max_xyz=[.25,2.2,1],source_primitives=['cabinet_mesh']))
    after,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1)
    assert left_side(after)['mask'][20,3]
    assert not left_side(after)['mask'][20,2]
    assert left_side(after)['mask'][20,1]


def test_corner_keeps_room_floor_in_front_of_a_curtain_but_not_footprints_in_it():
    entities, rooms, support, _, _ = fixture_scene()
    owner = np.zeros((401, 401), dtype=np.int32)
    heights = np.zeros_like(owner, dtype=float)
    entities.append(dict(id='curtain', raw_class='curtain',
        footprint=mapping(box(.08, 0, .12, .5)), min_xyz=[.08, 0, 0],
        max_xyz=[.12, .5, 2.5], source_primitives=['curtain_mesh']))
    candidates, _ = architectural_regions(entities, rooms, support, owner,
        heights, 0, 0, .01)
    corner = next(c for c in candidates if c['relation']=='corner_floor'
                  and shape(c['anchor']['geometry']).equals(shapely.Point(0, 0)))
    # The line to the structural vertex crosses fabric, but this supported
    # position is outside it and is still in the same room's corner.
    assert corner['mask'][20, 30]
    # The center at x=.13 misses the curtain; its 5cm reference overlaps it.
    assert not corner['mask'][20, 13]


def test_bay_window_sill_is_between_glazing_and_inner_trim():
    from gr00t.rl.scene.window_sill_geometry import window_body, interior_sill_points
    # Large glazing at X=4.8, small tall inner trim at X=4.0, horizontal sill.
    triangles=np.array([
        [[4.8,1,.9],[4.8,3,.9],[4.8,3,2.1]],
        [[4.8,1,.9],[4.8,3,2.1],[4.8,1,2.1]],
        [[4.,1,.9],[4.,1.02,.9],[4.,1.02,2.1]],
        [[4.,1,.9],[4.,1.02,2.1],[4.,1,2.1]],
        [[4.,1,.9],[4.8,1,.9],[4.8,3,.9]],
        [[4.,1,.9],[4.8,3,.9],[4.,3,.9]],
    ])
    entity=dict(footprint=mapping(box(4,1,4.8,3)))
    body=window_body(entity,triangles)
    assert body['depth_min_m']>4.7
    accepted,sign=interior_sill_points(body,box(0,0,4,4),
        np.array([4.1,4.5,4.79,4.9]),np.array([2.]*4),np.array([.9]*4),
        support_width=.05,room_reach=.35,height_tolerance=.15)
    assert sign==-1 and accepted.tolist()==[True,True,False,False]


def test_rotated_window_and_room_keep_the_same_interior_side():
    from gr00t.rl.scene.window_sill_geometry import interior_sill_points
    from shapely.affinity import rotate
    angle=np.deg2rad(37);r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    body=window_evidence()['window'].copy()
    body['axis']=(r@np.array(body['axis'])).tolist();body['normal']=(r@np.array(body['normal'])).tolist()
    xy=np.array([[3.9,2],[4.0,2],[4.2,2]])@r.T
    keep,_=interior_sill_points(body,rotate(box(0,0,4,4),37,origin=(0,0)),xy[:,0],xy[:,1],np.array([.9]*3),support_width=.05,room_reach=.35,height_tolerance=.15)
    assert keep.tolist()==[True,False,False]


def test_bay_window_side_pane_rails_are_excluded():
    from gr00t.rl.scene.window_sill_geometry import window_body, interior_sill_points
    triangles=np.array([
        [[4.8,1,.9],[4.8,3,.9],[4.8,3,2.1]],
        [[4.8,1,.9],[4.8,3,2.1],[4.8,1,2.1]],
        [[4.,1.2,.9],[4.8,1.2,.9],[4.8,1.2,2.1]],
        [[4.,1.2,.9],[4.8,1.2,2.1],[4.,1.2,2.1]],
        [[4.,1,.9],[4.8,1,.9],[4.8,3,.9]],
    ])
    body=window_body(dict(footprint=mapping(box(4,1,4.8,3))),triangles)
    keep,_=interior_sill_points(body,box(0,0,4,4),np.array([4.3,4.3,4.3]),
        np.array([1.1,1.21,2.]),np.array([.9,.9,.9]),support_width=.05,room_reach=.35,height_tolerance=.15)
    assert keep.tolist()==[False,False,True]


def test_wall_segment_does_not_label_floor_beyond_door_cut_end():
    from gr00t.rl.scene.architectural_support_semantics import alongside_segment
    from shapely.geometry import LineString
    line = LineString([(0., 0.), (0., 1.)])
    xy = np.array([[.2, .5], [.2, 1.2], [.2, -.2]])
    assert alongside_segment(xy, line).tolist() == [True, False, False]
    entities, rooms, support, owner, height = fixture_scene()
    doors = [dict(footprint=mapping(box(1., -.2, 2., .1)))]
    candidates, _ = architectural_regions(entities, rooms, support, owner,
        height, 0., 0., .1, doors)
    for c in candidates:
        if c['relation'] != 'beside_wall_floor':
            continue
        y, x = np.nonzero(c['mask'])
        assert alongside_segment(np.column_stack((x, y))*.1, shape(c['anchor']['geometry'])).all()
