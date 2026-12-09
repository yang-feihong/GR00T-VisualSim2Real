import numpy as np
from gr00t.rl.scene.support_reference_clearance import reference_base_free


def test_continuous_reference_catches_an_obstacle_between_probe_rays():
    # This 2mm sliver is between 6.25mm-spaced support probes. Backing on the
    # table and a free center cannot prove that the footprint misses it.
    obstacle=np.array([[[.022,.021,0.],[.022,.023,0.],[.022,.022,.03]]],dtype=np.float32)
    center=np.array([[0.,0.,0.]])
    assert reference_base_free(obstacle,center,[.002],.006)[0]
    assert not reference_base_free(obstacle,center,[.025],.006)[0]


def test_lower_support_and_high_overhang_are_not_two_dimensional_blockers():
    below=np.array([[[-1.,-1.,-.01],[1.,-1.,-.01],[0.,1.,-.01]]],dtype=np.float32)
    above=below.copy();above[:,:,2]=.1
    assert reference_base_free(below,[[0.,0.,0.]],[.025],.006)[0]
    # The reference check does not invent a minimum object height; actual
    # object-height clearance remains part of task admission.
    assert reference_base_free(above,[[0.,0.,0.]],[.025],.006)[0]


def test_a_valid_fixed_center_is_not_lost_to_invalid_cell_jitter():
    side=np.array([[[.027,-.03,0.],[.027,.03,0.],[.027,0.,.03]]],dtype=np.float32)
    assert reference_base_free(side,[[0.,0.,0.]],[.025],.006)[0]
    assert not reference_base_free(side,[[0.,0.,0.]],[.028125],.006)[0]


def _box(bounds):
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    vertices = np.array([[x,y,z] for x in [lo[0],hi[0]]
                         for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]])
    faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],
                      [0,4,5],[0,5,1],[2,3,7],[2,7,6],
                      [0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    return vertices[faces].astype(np.float32)


def test_full_closed_collider_detects_enclosed_reference_without_nearby_faces():
    # All boundary faces are outside the query prism. Removing them as a
    # broad phase would erase the only evidence of solid containment.
    collider = _box([[-.1,-.1,-.1],[.1,.1,.1]])
    assert not reference_base_free(collider,[[0.,0.,0.]],[.025],.006)[0]
    assert reference_base_free(collider,[[.2,0.,0.]],[.025],.006)[0]


def test_per_collider_union_matches_independent_complete_solid_queries():
    from gr00t.rl.scene.support_reference_clearance import reference_geometry, reference_colliders_free
    left = _box([[-.12,-.1,-.1],[-.04,.1,.1]])
    right = _box([[.04,-.1,-.1],[.12,.1,.1]])
    xyz = np.array([[-.08,0.,0.],[0.,0.,0.],[.08,0.,0.],[.2,0.,0.]])
    geometries = [reference_geometry(t) for t in (left,right)]
    assert reference_colliders_free(geometries,xyz,.025,.006).tolist() == [False,True,False,True]
