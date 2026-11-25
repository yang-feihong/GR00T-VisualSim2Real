import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_channel_voronoi import classify_contact_channel


def quad(a,b,c,d):
    return np.array([[a,b,c],[a,c,d]], dtype=float)


def jaw():
    # A finite jaw: inner floor z=0 faces upward, external side x=0
    # faces left, while the underside retains its exterior margin.
    inner = quad([0,-.04,0],[.08,-.04,0],[.08,.04,0],[0,.04,0])
    side = quad([0,-.04,0],[0,-.04,-.02],[0,.04,-.02],[0,.04,0])
    back = quad([0,-.04,-.02],[.08,-.04,-.02],[.08,.04,-.02],[0,.04,-.02])
    return inner, np.concatenate([side,back])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_shared_rim_has_an_open_contact_side_and_a_protected_external_side(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    inner, outer = jaw()
    points = np.array([[-.009,0,.001], [-.009,0,-.001], [.04,0,.001],
                       [.04,0,-.021], [-.009,0,.01]])
    allowed, _ = classify_contact_channel(inner,outer,points,device=device,seam=1.e-7)
    np.testing.assert_array_equal(allowed,[True,False,True,False,True])


def test_geometry_changes_across_width_are_preserved_instead_of_centre_extrusion():
    # A rising inner wall z=y/4. The same x,z can be above or below the
    # actual wall at different y; their ownership must be different.
    inner=quad([0,-.04,-.01],[.08,-.04,-.01],[.08,.04,.01],[0,.04,.01])
    outer=quad([0,-.04,-.03],[.08,-.04,-.03],[.08,.04,-.01],[0,.04,-.01])
    points=np.array([[.04,-.03,-.011],[.04,.03,-.011]])
    allowed,_=classify_contact_channel(inner,outer,points,seam=1.e-7)
    np.testing.assert_array_equal(allowed,[True,False])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_clipped_slender_face_cannot_claim_a_distant_plane_projection(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    inner=np.array([[[0,0,0],[.06,.03,0],[.060001,.030002,0]]])
    outer=np.array([[[0,0,.01],[.2,0,.01],[.1,.2,.01]]])
    allowed,distance=classify_contact_channel(inner,outer,[[.1,.05,0]],device=device)
    assert not allowed[0]
    assert distance[0,0]>.04
    np.testing.assert_allclose(distance[0,1],.01,atol=1.e-7)
