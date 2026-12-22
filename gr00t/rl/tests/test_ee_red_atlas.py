from types import SimpleNamespace as NS
import hashlib
import json
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from gr00t.rl.auto_open.ee_red_box_cover import ASSETS, build_box_cover


def model_in_frame(rotation=np.eye(3), translation=np.zeros(3)):
    with np.load(ASSETS/'ee_red_reference.npz') as z:
        moving=z['moving'].copy()
        fixed=z['fixed']@rotation.T+translation
        pivot=z['pivot']@rotation.T+translation
        q=Rotation.from_matrix(rotation@z['closed']).as_quat()[[3,0,1,2]]
    return NS(fixed_parts=[torch.tensor(fixed)],moving_parts=[torch.tensor(moving)],
              pivot=torch.tensor(pivot),moving_q=torch.tensor(q),reference_angle=0.)


def test_packaged_atlas_checksums_and_rigid_registration():
    manifest=json.loads((ASSETS/'ee_red_manifest.json').read_text())
    assert manifest['thickness_m']==.02 and manifest['tip_inset_degrees']==90
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((ASSETS/name).read_bytes()).hexdigest()==digest
    rotation=Rotation.from_rotvec([.2,-.3,.5]).as_matrix()
    shift=np.array([.3,-.1,.2])
    original=build_box_cover(model_in_frame())
    registered=build_box_cover(model_in_frame(rotation,shift))
    assert torch.equal(original.weights,registered.weights)
    assert torch.allclose(registered.points,original.points@torch.tensor(rotation.T,dtype=torch.float32)+torch.tensor(shift,dtype=torch.float32),atol=1e-6)
    assert torch.allclose(original.halves,registered.halves,atol=1e-6)


def test_confirmed_channel_opens_across_width_without_erasing_upper_jaw_red():
    with np.load(ASSETS/'ee_red_cuboids.npz') as atlas:
        meta=json.loads(str(atlas['meta']))
        index=round((np.deg2rad(-60)-meta['angle_low'])/meta['angle_step'])
        active=atlas['weights'][index]>0
        centers=atlas['points'][index,active]
        halves=atlas['halves'][index,active]
    def occupied(point):
        return np.any(np.all(np.abs(centers-point)<=halves+1e-8,axis=-1))
    # The central cavity continues through both sides, including layers with no solid.
    for y in [-.051,-.041,-.033,0.,.033,.041,.051]:
        assert not occupied([.05,y,0.])
    # Remove the inner red strip between the narrower side sections and the cavity.
    for y in [-.041,-.033,.033,.041]:
        assert not occupied([.03,y,.01])
    # The upper jaw's side buffer must survive the rootward channel extension.
    for y in [-.041,.041]:
        assert occupied([.035,y,.065])


def test_loading_does_not_recrop_the_confirmed_volume_to_reference_parts():
    with np.load(ASSETS/'ee_red_cuboids.npz') as atlas:
        active=atlas['weights']>0
        points=atlas['points'].copy()
        halves=atlas['halves'].copy()
    cover=build_box_cover(model_in_frame())
    assert np.array_equal(cover.weights.numpy()>0,active)
    assert np.allclose(cover.points.numpy()[active],points[active],atol=1e-7,rtol=0)
    padding=cover.stats['alignment_error_m']+2e-6
    assert np.allclose(cover.halves.numpy()[active],halves[active]+padding,atol=1e-7,rtol=0)


def test_wrong_cad_is_rejected_instead_of_using_an_incorrect_soft_region():
    model=model_in_frame();model.moving_parts[0][0,0]+=.001
    with pytest.raises(ValueError,match='collision CAD'):
        build_box_cover(model)


def split_tcp_model():
    model=model_in_frame()
    fixed=model.fixed_parts[0]
    # The deployed atlas ends with the eight vertices of the TCP collider.
    model.fixed_parts=[fixed[:-8].clone(),fixed[-8:].clone()]
    return model


def test_independently_quantized_tcp_and_pivot_are_conservatively_covered():
    reference=build_box_cover(split_tcp_model())
    model=split_tcp_model()
    model.fixed_parts[-1][:,2]+=.00008
    model.pivot[2]+=.00008
    result=build_box_cover(model)
    assert result.stats['cad_shape_error_m']<2e-5
    assert .00007<result.stats['alignment_error_m']<.0001
    # Registration uncertainty expands every active cuboid rather than merely
    # relaxing the match guard and reusing an insufficient cover.
    live=result.weights>0
    assert (result.halves[live]>reference.halves[live]).all()


@pytest.mark.parametrize('deformation', [True,False])
def test_frame_allowance_does_not_admit_changed_shape_or_large_displacement(deformation):
    model=split_tcp_model()
    if deformation:
        model.fixed_parts[-1][0,0]+=.0001
    else:
        model.fixed_parts[-1][:,0]+=.00015
    with pytest.raises(ValueError,match='collision CAD'):
        build_box_cover(model)


def test_large_world_pose_roundoff_is_bounded_and_conservatively_covered():
    from gr00t.rl.robot_control.precision import position_quantization_radius
    source = torch.tensor([[-1000., 1000., .8]], dtype=torch.float32)
    bound = float(4 * position_quantization_radius(source).amax())
    assert .00015 < bound < .0002
    model = split_tcp_model()
    model.fixed_parts[-1][:, 2] += .000111043764
    model.pivot[2] += .000111043764
    with pytest.raises(ValueError, match='registration error'):
        build_box_cover(model)
    model.frame_registration_uncertainty_m = bound
    result = build_box_cover(model)
    reference = build_box_cover(split_tcp_model())
    live = result.weights > 0
    assert result.stats['alignment_error_m'] > .0001
    assert result.stats['registration_tolerance_m'] == bound
    assert (result.halves[live] > reference.halves[live]).all()
    # A larger representational budget never admits deformed immutable CAD.
    changed = split_tcp_model()
    changed.frame_registration_uncertainty_m = bound
    changed.moving_parts[0][0, 0] += .0001
    with pytest.raises(ValueError, match='shape error'):
        build_box_cover(changed)


def test_registration_bound_retains_source_precision():
    from gr00t.rl.robot_control.precision import position_quantization_radius
    world = torch.tensor([[1000., -1000., .8]], dtype=torch.float32)
    original = world.clone()
    radius = position_quantization_radius(world)
    assert radius.dtype == torch.float64
    assert radius.item() > .00004
    assert position_quantization_radius(world.double()).item() < 1e-12
    assert torch.equal(world, original)
