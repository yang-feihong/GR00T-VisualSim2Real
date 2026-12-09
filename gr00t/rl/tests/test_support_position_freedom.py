import numpy as np
from shapely.geometry import box
from gr00t.rl.scene.support_position_freedom import assess_position_freedom,configuration_freedom,minimum_directional_width


def test_many_points_on_a_narrow_remnant_of_a_wide_table_do_not_make_it_normal():
    mask=np.ones((2,80),bool);fixed=np.zeros_like(mask)
    result=assess_position_freedom(mask,fixed,.00625,.05,box(-.2,-.2,.2,.2))
    assert result['disposition']=='hold_pending_normal_sampling'
    assert result['native']['kind']=='two_directional'


def test_real_long_narrow_sill_is_preserved_instead_of_deleted_for_row_count():
    mask=np.ones((1,160),bool);fixed=np.ones_like(mask)
    result=assess_position_freedom(mask,fixed,.00625,.05,box(0,0,1.2,.065))
    assert result['disposition']=='continue_existing_length_and_source_checks'
    assert result['native']['kind']=='naturally_narrow'


def test_nine_floor_centers_in_a_row_do_not_prove_two_directional_sampling():
    mask=np.ones((1,9),bool)
    result=assess_position_freedom(mask,mask,.00625,.05,box(-1,-1,1,1))
    assert result['disposition']=='hold_pending_normal_sampling'


def test_two_directional_position_domain_remains_separate_from_semantic_acceptance():
    mask=np.ones((20,20),bool)
    result=assess_position_freedom(mask,np.zeros_like(mask),.00625,.05,box(-1,-1,1,1))
    assert result['disposition']=='continue_existing_checks'


def test_diagonal_line_is_still_one_directional_and_grid_translation_is_invariant():
    points=np.column_stack((np.arange(12),np.arange(12)))
    assert minimum_directional_width(points)==0.
    a=np.eye(12,dtype=bool);b=np.zeros((220,230),bool);b[194:206,204:216]=a
    assert configuration_freedom(a,a,.00625,.05)['minimum_directional_width_m']==configuration_freedom(b,b,.00625,.05)['minimum_directional_width_m']


def test_mixed_height_band_fragments_cannot_break_native_surface_diagnosis():
    from shapely.geometry import GeometryCollection,LineString
    from gr00t.rl.scene.support_position_freedom import native_support_freedom
    backing=GeometryCollection([box(0,0,1.2,.065),LineString([(2,0),(3,0)])])
    assert native_support_freedom(backing,.05)['kind']=='naturally_narrow'
    assert native_support_freedom(LineString([(0,0),(2,0)]),.05)['kind']=='unconfirmed'


def test_bounding_diagonal_is_not_a_witness_of_native_length():
    from shapely.geometry import Polygon
    from gr00t.rl.scene.support_position_freedom import native_support_freedom
    diamond=Polygon([(0,.04),(.04,0),(0,-.04),(-.04,0)])
    assert native_support_freedom(diamond,.05)['kind']=='unconfirmed'


def test_native_sill_context_keeps_only_the_bound_room_side_and_opening_span():
    from gr00t.rl.scene.support_position_freedom import native_window_sill_domain
    body=dict(axis=[1,0],normal=[0,1],along_min_m=0,along_max_m=2,
        depth_min_m=-.05,depth_max_m=.05)
    source=box(-1,-.15,3,.15)
    positive=native_window_sill_domain(source,body,1,.5)
    negative=native_window_sill_domain(source,body,-1,.5)
    assert positive.equals(box(0,.05,2,.15))
    assert negative.equals(box(0,-.15,2,-.05))
    assert positive.intersection(negative).is_empty
