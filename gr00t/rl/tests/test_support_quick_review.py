import numpy as np
from gr00t.rl.scene.support_quick_review import select_components


def group(ids, native=None):
    return dict(keep=True,original_grid_components=ids,native_geometry=native)


def test_tiny_speck_does_not_delete_a_confirmed_large_patch():
    mask=np.zeros((30,30),bool);mask[2:16,2:16]=True;mask[25,25:27]=True
    result,rows=select_components(mask,[group([1]),group([2])],'beside_wall_floor',.00625,.05)
    assert result[2:16,2:16].all() and result.sum()==196
    assert not rows[1]['keep'] and rows[0]['keep']


def test_only_sparse_positions_leave_no_usable_region():
    mask=np.zeros((30,30),bool);mask[2,2]=True;mask[25,25]=True
    result,_=select_components(mask,[group([1]),group([2])],'corner_floor',.00625,.05)
    assert not result.any()


def test_connected_evidenced_narrow_surface_survives():
    mask=np.zeros((30,30),bool);mask[2,2:26]=True
    native=dict(confirmed=True,native_narrow=True,has_longitudinal_freedom=True)
    result,_=select_components(mask,[group([1],native)],'windowsill_on',.00625,.05)
    assert np.array_equal(result,mask)


def test_interleaved_merged_components_do_not_erase_separate_good_patch():
    mask=np.zeros((50,50),bool)
    mask[1,1:10]=True;mask[1,30:40]=True;mask[20:34,2:16]=True;mask[40,2:12]=True
    native=dict(confirmed=True,native_narrow=True,has_longitudinal_freedom=True)
    result,rows=select_components(mask,[group([1,2,4],native),group([3])],'windowsill_on',.00625,.05)
    assert result.sum()==196 and rows[2]['keep']


def test_repeated_parallel_residual_strips_exclude_whole_entry():
    mask=np.zeros((70,90),bool)
    for row in (2,25,48):mask[row:row+10,2:82]=True
    result,rows=select_components(mask,[group([1]),group([2]),group([3])],
                                  'beside_wall_floor',.00625,.05)
    assert not result.any()
    assert {r['reason'] for r in rows} == {'repeated_parallel_residual_strips'}


def test_three_ordinary_blocks_are_not_a_strip_pattern():
    mask=np.zeros((90,90),bool)
    for row in (2,30,58):mask[row:row+20,2:22]=True
    result,_=select_components(mask,[group([1]),group([2]),group([3])],
                              'beside_wall_floor',.00625,.05)
    assert np.array_equal(result,mask)
