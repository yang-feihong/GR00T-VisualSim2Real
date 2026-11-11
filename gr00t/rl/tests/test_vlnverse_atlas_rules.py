"""Regression checks for structural and architectural atlas evidence."""
from copy import deepcopy
from gr00t.rl.vlnverse_doors.atlas_rules import passage_structure,opening_evidence,resolve_exterior,reconcile_boundary_evidence


def asset(groups):
    return dict(groups=[dict(path=f'/door/group_{i+1:04}',world_bounds_m=b) for i,b in enumerate(groups)],
                hinge_markers=[dict(path=f'/door/hinge{i}',world_position_m=[b[0][0],b[0][1],(b[0][2]+b[1][2])/2]) for i,b in enumerate(groups)])


def test_stacked_upper_panel_is_not_a_second_passage_leaf():
    a=asset([[[0,0,.009],[.8,.05,1.655]],[[0,0,1.658],[.8,.05,2.058]]])
    before=deepcopy(a)
    r=passage_structure(a,dict(scope_status='multi_leaf_out_of_scope',leaf_count=2))
    assert r['scope_status']=='single_leaf' and r['leaf_count']==1
    assert r['upper_panel_groups']==['/door/group_0002']
    assert r['upper_panel_motion']=='unverified' and a==before


def test_two_side_by_side_leaves_remain_multiple():
    a=asset([[[0,0,0],[.8,.05,2]],[[.81,0,0],[1.6,.05,2]]])
    assert passage_structure(a,dict(scope_status='multi_leaf_out_of_scope'))['scope_status']=='multi_leaf_out_of_scope'


def test_separate_upper_object_is_not_assumed_to_belong_to_door():
    a=asset([[[0,0,0],[.8,.05,2]],[[1,0,2.01],[1.8,.05,2.4]]])
    assert passage_structure(a,dict(scope_status='leaf_structure_needs_review'))['scope_status']=='leaf_structure_needs_review'


def probe(negative,positive):
    samples=[dict(angle_world_z_deg=0,sections=[dict(overlap_area_m2=0)])]
    for sign,values in [(-1,negative),(1,positive)]:
        for angle,area in zip([.5,1,2,5,10],values):
            samples.append(dict(angle_world_z_deg=sign*angle,sections=[dict(overlap_area_m2=area)]))
    return dict(samples=samples)


def test_isolated_small_overlap_retained_without_erasing_direction():
    sign,evidence=opening_evidence(probe([4.58e-5,9.31e-5,1.62e-4,2.31e-4,2.07e-4],[0,0,0,1.09e-6,0]))
    assert sign==1 and evidence['residual_overlap_angles_deg']==[5]


def test_real_two_way_initial_interference_and_no_stop_stay_uncertain():
    assert opening_evidence(probe([1e-4]*5,[1e-4]*5))[0] is None
    assert opening_evidence(probe([0]*5,[0]*5))[0] is None


def test_line_leaf_entering_solid_frame_is_not_discarded_as_zero_area():
    p=probe([0]*5,[0]*5)
    p['sections']=[dict(leaf={'type':'LineString','coordinates':[[0,0],[1,0]]},frame={'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1],[0,1],[0,0]]]})]
    for sample in p['samples']:
        sample['sections'][0]['intersection_length_m']=.02 if sample['angle_world_z_deg']>0 else 0
    sign,evidence=opening_evidence(p)
    assert sign==-1 and evidence['metric']=='combined_area_and_line'
    p['sections'][0]['frame']=p['sections'][0]['leaf']
    # Merely crossing two zero-thickness surfaces does not prove a solid stop.
    assert opening_evidence(p)[0] is None


def test_decorative_solid_does_not_hide_main_open_surface():
    p=probe([0]*5,[0]*5)
    p['sections']=[dict(leaf={'type':'GeometryCollection','geometries':[
        {'type':'LineString','coordinates':[[0,0],[1,0]]},
        {'type':'Polygon','coordinates':[[[2,2],[2.01,2],[2.01,2.01],[2,2.01],[2,2]]]}]},
        frame={'type':'Polygon','coordinates':[[[.1,0],[.9,0],[.9,1],[.1,1],[.1,0]]]})]
    sign,evidence=opening_evidence(p,hinge_xy=(0,0))
    assert sign==-1 and evidence['open_surface_section_count']==1
    assert evidence['raw_measurements']['1'][0]['open_surface_length_increase_m']>0


def test_small_closed_gap_may_delay_stop_to_later_consecutive_angles():
    assert opening_evidence(probe([0]*5,[0,0,0,2e-5,4e-5]))[0]==-1


def exterior_row():
    def sample(x,inside):
        return dict(center_xy_m=[x,.5],distance_m=abs(x),tangent_shift_m=0,
                    no_intervening_native_wall=True,rooms=[dict(id='R1',type='living room')] if inside else [],
                    all_samples_have_native_physics=inside,all_samples_have_native_render_geometry=inside,
                    outside_building_enclosure=True,has_native_ceiling=inside)
    return dict(classification='uncertain',measurement=dict(center=[0,.5,1]),
                sides={'1':[sample(d,True) for d in [.25,.4,.6]],'-1':[sample(-d,False) for d in [.25,.4,.6,.85,1.1]]})


def test_named_room_boundary_resolves_wall_enclosure_leak():
    row=exterior_row();rooms=[dict(id='R1',polygon=[[0,0],[2,0],[2,1],[0,1]])]
    assert resolve_exterior(row,rooms)['classification']=='exterior'


def test_missing_floor_without_building_boundary_or_with_wall_is_not_exterior():
    assert resolve_exterior(exterior_row(),[])['classification']=='uncertain'
    row=exterior_row();row['sides']['-1'][0]['no_intervening_native_wall']=False
    rooms=[dict(id='R1',polygon=[[0,0],[2,0],[2,1],[0,1]])]
    assert resolve_exterior(row,rooms)['classification']=='uncertain'


def covered_regions():
    row=exterior_row()
    row.update(classification='exterior',classification_basis='door_crosses_closed_building_exterior_boundary')
    for side,samples in row['sides'].items():
        for p in samples:
            p.update(all_samples_have_native_physics=True,all_samples_have_native_render_geometry=True,
                     has_native_ceiling=True,building_region=None,geometry_region='G1' if side=='-1' else 'G2')
    return row


def test_near_door_uncovered_sample_cannot_override_farther_room():
    row=covered_regions();p=row['sides']['1'][0]
    p.update(has_native_ceiling=False,geometry_region=None)
    row['selected_sides']={'1':p,'-1':row['sides']['-1'][0]}
    assert reconcile_boundary_evidence(row)['classification']=='interior_geometry_inferred'
    assert row['selected_sides']['1']['distance_m']==.4


def test_balcony_name_does_not_override_actual_covered_room_geometry():
    row=covered_regions();row['classification_basis']='outdoor_room_metadata'
    for p in row['sides']['1']:p['rooms']=[dict(id='R9',type='balcony')]
    assert reconcile_boundary_evidence(row)['classification']=='interior_geometry_inferred'
    assert row['selected_sides']['1']['rooms'][0]['type']=='balcony'


def test_missing_floor_collision_does_not_turn_two_named_rooms_into_outdoors():
    row=covered_regions()
    for side,samples in row['sides'].items():
        for p in samples:
            p.update(all_samples_have_native_physics=False,has_native_ceiling=False,geometry_region=None,
                     rooms=[dict(id='R1' if side=='-1' else 'R2',type='living room' if side=='-1' else 'bedroom')])
    assert reconcile_boundary_evidence(row)['classification']=='interior_metadata'
    assert not row['selected_sides']['-1']['all_samples_have_native_physics']


def test_exterior_uses_native_region_boundary_without_room_metadata():
    row=exterior_row()
    for samples in row['sides'].values():
        for p in samples:p['rooms']=[]
    for p in row['sides']['1']:p['geometry_region']='G1'
    region=dict(id='G1',outline_xy=[[0,0],[2,0],[2,1],[0,1]])
    assert resolve_exterior(deepcopy(row),[],[region])['classification']=='exterior'
    # Missing floor outside, without any known interior boundary, is not proof.
    assert resolve_exterior(row,[])['classification']=='uncertain'


def test_wrong_floor_height_does_not_erase_named_architectural_rooms():
    row=covered_regions();row['classification']='uncertain'
    for side,samples in row['sides'].items():
        for p in samples:
            p.update(all_samples_have_native_physics=False,all_samples_have_native_render_geometry=False,
                     rooms=[dict(id='R1' if side=='-1' else 'R2',type='living room' if side=='-1' else 'bedroom')])
    assert reconcile_boundary_evidence(row)['classification']=='interior_metadata'


def test_static_route_is_separate_from_two_enclosed_indoor_regions():
    row=covered_regions();row.update(classification='uncertain',scope='single_leaf')
    for side,samples in row['sides'].items():
        for p in samples:p.update(building_region='B1' if side=='-1' else 'B2',no_intervening_native_wall=False)
    r=reconcile_boundary_evidence(row)
    assert r['classification']=='interior_enclosure' and r['static_doorway_route_unverified']


def test_same_enclosure_does_not_prove_two_rooms_with_blocked_route():
    row=covered_regions();row.update(classification='uncertain',scope='single_leaf')
    for samples in row['sides'].values():
        for p in samples:p.update(building_region='B1',no_intervening_native_wall=False)
    assert reconcile_boundary_evidence(row)['classification']=='uncertain'
