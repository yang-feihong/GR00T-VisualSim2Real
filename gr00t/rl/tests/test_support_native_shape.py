import numpy as np
from shapely.geometry import box
from shapely.affinity import rotate
from gr00t.rl.scene.support_native_shape import source_strip_certificate


def certificate(backing,points):
    return source_strip_certificate(backing,np.asarray(points,float),np.ones(len(points),bool),.00625,.05)


def test_exposed_rim_of_wide_table_is_not_a_naturally_narrow_source():
    result = certificate(box(0,0,.5,.5),[[.025,.025],[.225,.025]])
    assert not result['intrinsically_narrow']
    assert result['reason'] == 'source_itself_is_broad'


def test_genuine_long_sill_and_borderline_raster_width_are_preserved():
    assert certificate(box(0,0,2,.0875),[[.1,.04],[1.8,.04]])['intrinsically_narrow']
    assert certificate(box(0,0,2,.1),[[.1,.05],[1.8,.05]])['intrinsically_narrow']


def test_rotated_board_uses_projection_of_the_actual_world_square():
    backing = rotate(box(-.5,-.055,.5,.055),45,origin=(0,0))
    points = [[-.2,-.2],[.2,.2]]
    assert certificate(backing,points)['intrinsically_narrow']


def test_tiny_end_remnant_does_not_inherit_the_whole_sills_length():
    result = certificate(box(0,0,2,.0875),[[.1,.04],[.15,.04]])
    assert not result['intrinsically_narrow']
    assert not result['has_longitudinal_freedom']


def test_inconsistent_source_backing_cannot_get_a_narrow_exception():
    result = certificate(box(0,0,2,.02),[[.1,.01],[1.8,.01]])
    assert not result['confirmed'] and result['investigation']
