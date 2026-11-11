"""A binding label transfer requires all source vertices and a proper rigid copy."""
import numpy as np
from gr00t.rl.vlnverse_doors.rigid_binding_transfer import rigid_match


def points():return np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3],[1,2,3]],dtype=float)


def test_yaw_and_translation_transfer_without_changing_geometry():
    source=points();rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    result=rigid_match(source,source@rotation.T+[10,-2,.3])
    assert result['status']=='verified_rigid_copy'
    np.testing.assert_allclose(result['rotation'],rotation,atol=1e-12)
    assert result['max_vertex_error_m']<1e-12


def test_one_deformed_vertex_prevents_transfer():
    target=points();target[-1,0]+=.001
    assert rigid_match(points(),target)['status']=='not_a_verified_rigid_copy'


def test_mirrored_or_resized_source_is_not_silently_replaced_by_template():
    for scale in ([-1,1,1],[1.01,1,1]):
        assert rigid_match(points(),points()*scale)['status']=='not_a_verified_rigid_copy'
