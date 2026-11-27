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


def test_window_support_outside_floor_domain_is_preserved_without_fabricating_floor():
    entities,rooms,support,owner,height=fixture_scene()
    candidates,_=architectural_regions(entities,rooms,support,owner,height,0,0,.1)
    windows=[c for c in candidates if c['relation']=='windowsill_on']
    assert windows and sum(c['mask'].sum() for c in windows)==51
    assert all((owner[c['mask']]==1).all() for c in windows)
    for c in candidates:
        if c['relation']!='windowsill_on':assert (owner[c['mask']]==0).all()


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


def test_wall_side_has_no_added_gap_but_cannot_reach_through_furniture():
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
    assert not left_side(after)['mask'][20,3]
    assert left_side(after)['mask'][20,1]
