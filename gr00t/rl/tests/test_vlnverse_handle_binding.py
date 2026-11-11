"""Handle proposals use the source axis and elevation without changing CAD."""
import numpy as np
import pytest
from gr00t.rl.vlnverse_doors.handle_binding import infer_handle_binding


def box(low,high):
    return np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])


def fixture():
    clouds=[box([-.025,0,0],[.025,1,2])]
    for sign in (-1,1):
        clouds.append(box([sign*.085-.005,.65,.99],[sign*.085+.005,.95,1.01]))
        angle=np.arange(24)*2*np.pi/24
        clouds.append(np.array([[sign*n,.9+.01*np.cos(a),1+.01*np.sin(a)] for n in (.035,.085) for a in angle]))
    return clouds


@pytest.mark.parametrize('yaw',[0.,.7,2.4])
def test_source_handle_axis_tracks_yaw_and_nonzero_world_floor(yaw):
    normal=np.array([np.cos(yaw),np.sin(yaw)])
    basis=np.array([[*normal,0],[-normal[1],normal[0],0],[0,0,1]])
    translation=np.array([2.,-3.,4.5])
    clouds=[p@basis+translation for p in fixture()]
    result=infer_handle_binding(clouds,normal,translation)
    assert result['status']=='geometry_binding_proposal'
    np.testing.assert_allclose(result['handle_pivot_world_m'],np.array([0,.9,1])@basis+translation,atol=1e-8)
    assert set(result['handle_mesh_indices'])=={1,2,3,4}
    assert not result['physical_validation_complete']


def test_missing_opposed_shaft_is_pending_not_an_asset_rejection():
    result=infer_handle_binding(fixture()[:3],[1,0],[0,0,0])
    assert result['status']=='pending_handle_geometry_review'
    assert result['reason']=='opposed_coaxial_shafts_not_resolved'


def test_dense_group_normal_bias_does_not_shift_the_original_axis():
    result=infer_handle_binding(fixture(),[np.cos(.08),np.sin(.08)],[0,0,0])
    assert result['status']=='geometry_binding_proposal'
    np.testing.assert_allclose(result['handle_pivot_world_m'],[0,.9,1],atol=1e-8)


def test_integrated_lever_uses_coaxial_endcaps_without_a_separate_shaft_mesh():
    clouds=[fixture()[0]]
    angle=np.arange(24)*2*np.pi/24
    for sign in (-1,1):
        bounds=sorted([sign*.03,sign*.08])
        clouds.append(box([bounds[0],.65,.99],[bounds[1],.95,1.01]))
        clouds.append(np.array([[sign*.03+n,.9+.01*np.cos(a),1+.01*np.sin(a)] for n in (-.0002,.0002) for a in angle]))
    result=infer_handle_binding(clouds,[1,0],[0,0,0])
    assert result['status']=='geometry_binding_proposal'
    assert result['axis_evidence']=='opposed_circular_endcaps'
    np.testing.assert_allclose(result['handle_pivot_world_m'],[0,.9,1],atol=1e-8)


def test_split_leaf_panels_do_not_shrink_the_free_edge_search():
    clouds=[box([-.025,0,0],[.025,.5,2]),box([-.025,.5,0],[.025,1,2])]+fixture()[1:]
    result=infer_handle_binding(clouds,[1,0],[0,0,0])
    assert result['status']=='geometry_binding_proposal'
    np.testing.assert_allclose(result['handle_pivot_world_m'],[0,.9,1],atol=1e-8)


def test_small_source_shaft_offset_is_reported_without_rejecting_handle():
    clouds=fixture();clouds[4]=clouds[4]+[0,.0015,0]
    result=infer_handle_binding(clouds,[1,0],[0,0,0])
    assert result['status']=='geometry_binding_proposal'
    assert result['shaft_coaxial_error_m']==pytest.approx(.0015)


def test_tall_fixed_backplate_is_not_part_of_rotating_handle():
    clouds=fixture()+[box([.03,.87,.85],[.04,.93,1.15])]
    result=infer_handle_binding(clouds,[1,0],[0,0,0])
    assert result['status']=='geometry_binding_proposal'
    assert 5 not in result['handle_mesh_indices']


def merged_backplate_fixture():
    parts=fixture()
    clouds=[parts[0]]
    for side,lever,shaft in ((-1,parts[1],parts[2]),(1,parts[3],parts[4])):
        ends=sorted([side*.03,side*.04])
        plate=box([ends[0],.87,.85],[ends[1],.93,1.15])
        clouds.append(np.concatenate([plate,lever,shaft]))
    return clouds


@pytest.mark.parametrize('yaw',[0.,.7,2.4])
def test_merged_backplate_is_not_bound_as_rotating_handle(yaw):
    normal=np.array([np.cos(yaw),np.sin(yaw)])
    basis=np.array([[*normal,0],[-normal[1],normal[0],0],[0,0,1]])
    offset=np.array([2.,-3.,4.5])
    clouds=[p@basis+offset for p in merged_backplate_fixture()]
    result=infer_handle_binding(clouds,normal,offset)
    assert result['status']=='pending_handle_geometry_review'
    assert 'handle_mesh_indices' not in result


def test_merged_backplate_requires_both_faces_to_support_same_axis():
    clouds=merged_backplate_fixture();clouds[2]=clouds[2]+[0,0,.025]
    assert infer_handle_binding(clouds,[1,0],[0,0,0])['status']=='pending_handle_geometry_review'
    assert infer_handle_binding(clouds[:2],[1,0],[0,0,0])['status']=='pending_handle_geometry_review'


def test_vertical_pull_bar_does_not_gain_a_guessed_press_axis():
    clouds=[fixture()[0]]
    for side in (-1,1):
        ends=sorted([side*.03,side*.08])
        clouds.append(box([ends[0],.87,.85],[ends[1],.93,1.15]))
    assert infer_handle_binding(clouds,[1,0],[0,0,0])['status']=='pending_handle_geometry_review'


def test_raised_plate_ornament_does_not_shift_merged_lever_root_height():
    clouds=merged_backplate_fixture()
    for index,side in ((1,-1),(2,1)):
        ends=sorted([side*.065,side*.08])
        ornament=box([ends[0],.895,.88],[ends[1],.905,.92])
        clouds[index]=np.concatenate([clouds[index],ornament])
    result=infer_handle_binding(clouds,[1,0],[0,0,0])
    assert result['status']=='pending_handle_geometry_review'
    assert 'handle_mesh_indices' not in result


def test_remote_horizontal_ornaments_do_not_supply_a_handle_for_an_axis_pair():
    clouds=fixture();clouds[1]=clouds[1]+[0,-.35,0];clouds[3]=clouds[3]+[0,-.35,0]
    assert infer_handle_binding(clouds,[1,0],[0,0,0])['status']=='pending_handle_geometry_review'


def test_a_lever_on_only_one_side_is_not_a_valid_bilateral_handle():
    clouds=fixture();clouds[3]=clouds[3]+[0,-.35,0]
    assert infer_handle_binding(clouds,[1,0],[0,0,0])['status']=='pending_handle_geometry_review'
