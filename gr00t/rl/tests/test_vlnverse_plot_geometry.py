"""Drawing axes and horizontal cuts use source faces, not enclosing boxes."""
import numpy as np
import pytest
from gr00t.rl.vlnverse_doors.plot_geometry import measure_plot_frame,horizontal_sections


def slab():
    p=np.array([[x,y,z] for x in (-.02,.02) for y in (0.,1.) for z in (0.,2.)])
    f=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    return p,f


@pytest.mark.parametrize('yaw',[0.,.8,2.1])
def test_broad_source_faces_correct_a_biased_group_frame(yaw):
    points,faces=slab();rotation=np.array([[np.cos(yaw),np.sin(yaw),0],[-np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    source=points@rotation+[2.,-3.,4.5];copy=source.copy();guess=[np.cos(yaw+.06),np.sin(yaw+.06)]
    r=measure_plot_frame([source],[faces],guess)
    assert r['status']=='measured'
    np.testing.assert_allclose(r['basis_world'][0],[np.cos(yaw),np.sin(yaw),0],atol=1e-12)
    assert r['direction_difference_deg']==pytest.approx(np.degrees(.06))
    np.testing.assert_array_equal(copy,source)


def test_horizontal_cut_returns_actual_edges_and_does_not_fill_empty_extent():
    p,f=slab();segments=horizontal_sections(p,f,1.)
    assert sum(np.linalg.norm(s[1]-s[0]) for s in segments)==pytest.approx(2.08)
    assert all(np.allclose(s[:,2],1.) for s in segments)
    assert not horizontal_sections(p,f,3.)
    other=p+[.20,0,0];both=segments+horizontal_sections(other,f,1.)
    # The empty gap between two slabs must not become material in the figure.
    assert all(not (.02+1e-9<s[:,0].mean()<.18-1e-9) for s in both)


def test_insufficient_face_evidence_stays_explicitly_uncertain():
    p,f=slab();r=measure_plot_frame([p],[[]],[1.,0.])
    assert r['status']=='unresolved'
    assert 'basis_world' not in r


def test_incorrect_group_axis_cannot_select_the_thin_leaf_end_face():
    p,f=slab();r=measure_plot_frame([p],[f],[0.,1.])
    assert r['status']=='measured'
    np.testing.assert_allclose(np.abs(r['basis_world'][0]),[1.,0.,0.],atol=1e-12)
    assert r['direction_difference_deg']==pytest.approx(90.)


def test_ornament_side_face_count_does_not_outvote_the_broad_leaf_plane():
    p,f=slab();many_side_faces=f+f[2:4]*40
    r=measure_plot_frame([p],[many_side_faces],[0.,1.])
    assert r['status']=='measured'
    np.testing.assert_allclose(np.abs(r['basis_world'][0]),[1.,0.,0.],atol=1e-12)


def test_dense_central_vertices_do_not_erase_the_thin_source_outline():
    p,f=slab()
    dense=np.array([[x,.5,1.] for _ in range(1000) for x in (-.02,.02)])
    r=measure_plot_frame([np.concatenate([p,dense])],[f],[0.,1.])
    assert r['status']=='measured'
    np.testing.assert_allclose(np.abs(r['basis_world'][0]),[1.,0.,0.],atol=1e-12)
