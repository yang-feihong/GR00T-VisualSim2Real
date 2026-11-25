import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_paired_field_codec import (
    PAIR_QUANTUM, pack_pair, unpack_pair, decode_pair,
    combine_paired_bound, decode_branch, PairedField, PackedGradient, paired_node_bound,
    encode_scratch_pair, decode_scratch_pair,combine_guard_local_channels)


@wp.kernel
def _roundtrip(packed: wp.array(dtype=wp.uint32), result: wp.array(dtype=wp.vec2)):
    i = wp.tid(); result[i] = decode_pair(packed[i])


@wp.kernel
def _lookup(field:PairedField,points:wp.array(dtype=wp.vec3),result:wp.array(dtype=wp.vec2)):
    i=wp.tid();v=paired_node_bound(field,points[i]);result[i]=wp.vec2(v[0],v[1])


@wp.kernel
def _lookup_flags(field:PairedField,points:wp.array(dtype=wp.vec3),result:wp.array(dtype=wp.vec3)):
    i=wp.tid();result[i]=decode_scratch_pair(encode_scratch_pair(paired_node_bound(field,points[i])))


@wp.kernel
def _combine(first: wp.array(dtype=wp.vec2), second: wp.array(dtype=wp.vec2),
             mouth: wp.array(dtype=float), result: wp.array(dtype=float), branches: wp.array(dtype=int)):
    i = wp.tid(); value = combine_paired_bound(first[i], second[i], mouth[i])
    result[i] = value; branches[i] = decode_branch(value)


@wp.kernel
def _combine_local(first:wp.array(dtype=wp.vec3),second:wp.array(dtype=wp.vec3),
                   result:wp.array(dtype=float)):
    i=wp.tid();result[i]=combine_guard_local_channels(first[i],second[i])


def test_each_exemption_can_only_remove_its_own_guard_and_cannot_seal_a_far_jaw_portal():
    first=np.array([[-.003,.008,0.],[-.003,-.004,0.],[.02,-.01,0.],[-.003,.008,0.]],np.float32)
    second=np.array([[.02,-.01,0.],[-.003,.008,0.],[-.003,-.004,0.],[-.003,.008,0.]],np.float32)
    result=wp.empty(4,dtype=float,device='cpu')
    wp.launch(_combine_local,dim=4,inputs=[wp.array(first,dtype=wp.vec3,device='cpu'),
        wp.array(second,dtype=wp.vec3,device='cpu'),result],device='cpu')
    # A far jaw contributes no obstacle. An opposite jaw's inner-air label
    # never waives the near jaw's exterior. Both nearby guards must pass.
    assert (result.numpy()>.01).tolist()==[True,False,False,True]


def test_distance_channels_fit_existing_four_byte_lookup_without_upward_quantization():
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-.039, .039, (2, 10000))
    packed = pack_pair(a, b); x, y = unpack_pair(packed)
    assert packed.dtype == np.uint32 and packed.nbytes == a.size*4
    assert (x <= a+1.e-15).all() and (y <= b+1.e-15).all()
    assert (a-x < PAIR_QUANTUM+1.e-15).all() and (b-y < PAIR_QUANTUM+1.e-15).all()


def test_packer_refuses_unbounded_or_nonfinite_data():
    for value in [.041, -.041, np.nan, np.inf]:
        with pytest.raises(ValueError):
            pack_pair(np.array([value]), np.array([0.]))


def test_out_of_grid_guard_fallback_subtracts_existing_ten_mm_value_offset():
    field=PairedField();field.values=wp.array(pack_pair(np.zeros((1,1,1)),np.zeros((1,1,1))),dtype=wp.uint32,device='cpu')
    field.gradients=wp.zeros((1,1,1),dtype=PackedGradient,device='cpu');field.lower=wp.vec3(0.);field.step=.001;field.cap=.03
    points=wp.array([[1.,1.,1.]],dtype=wp.vec3,device='cpu');result=wp.empty(1,dtype=wp.vec2,device='cpu')
    wp.launch(_lookup,dim=1,inputs=[field,points,result],device='cpu')
    np.testing.assert_allclose(result.numpy(),[[.02,-.03]],atol=2.e-9,rtol=0)


def test_rotated_upper_inward_air_does_not_end_at_a_cache_boundary():
    first=np.full((11,5,3),-.003);second=np.full_like(first,-.01)
    second[2:7,1:4,:]=.012
    field=PairedField();field.values=wp.array(pack_pair(first,second),dtype=wp.uint32,device='cpu')
    field.gradients=wp.zeros(first.shape,dtype=PackedGradient,device='cpu');field.lower=wp.vec3(0.);field.step=.01;field.cap=.03
    field.inward_sign=-1.;field.inward_limit=-.03;field.forward_high=.1
    points=wp.array([[.05,.02,-.1],[.08,.02,-.1],[.05,.05,-.1],[.05,.02,.1],[-.05,.02,-.1]],dtype=wp.vec3,device='cpu');result=wp.empty(5,dtype=wp.vec3,device='cpu')
    wp.launch(_lookup_flags,dim=5,inputs=[field,points,result],device='cpu')
    actual=result.numpy()
    assert .01199<actual[0,1]<.012 and actual[0,2]==0
    # A valid central tip must NEVER extend past a shorter side tip or width.
    assert (actual[1:,1]<0).all()
    np.testing.assert_allclose(actual[:,0],.02,atol=2.e-6)


def test_warp_decoder_matches_offline_distance_channels():
    a = np.array([-.039, -.001, 0., .001, .039])
    b = a[::-1].copy(); packed = pack_pair(a, b)
    actual = wp.empty(len(a), dtype=wp.vec2, device='cpu')
    wp.launch(_roundtrip, dim=len(a), inputs=[wp.array(packed, dtype=wp.uint32, device='cpu'), actual], device='cpu')
    expected = np.column_stack(unpack_pair(packed))
    np.testing.assert_allclose(actual.numpy(), expected, atol=5.e-9, rtol=0)


def test_pairing_happens_for_same_handle_point_and_preserves_exterior_guard():
    # One jaw's cavity alone cannot erase a guard at the opposing exterior.
    first = np.array([[-.002, .01], [-.002, .01], [.005, -.01]], np.float32)
    second = np.array([[.005, -.01], [.005, .01], [.006, -.02]], np.float32)
    mouth = np.array([.02, .02, .02], np.float32)
    values = wp.empty(3, dtype=float, device='cpu'); branches = wp.empty(3, dtype=int, device='cpu')
    wp.launch(_combine, dim=3, inputs=[wp.array(first,dtype=wp.vec2,device='cpu'),
        wp.array(second,dtype=wp.vec2,device='cpu'),wp.array(mouth,device='cpu'),values,branches],device='cpu')
    assert values.numpy()[0] < .01
    assert values.numpy()[1] > .01
    assert values.numpy()[2] > .01
    assert branches.numpy().tolist() == [0, 2, 0]


def test_branch_encoding_remains_conservative_across_negative_and_positive_distances():
    rng = np.random.default_rng(5); a = rng.uniform(-.03,.03,(2000,2)).astype(np.float32)
    b = rng.uniform(-.03,.03,(2000,2)).astype(np.float32); m = rng.uniform(-.03,.03,2000).astype(np.float32)
    expected = .01+np.maximum(np.minimum(a[:,0],b[:,0]),np.minimum(np.minimum(a[:,1],b[:,1]),m))
    values=wp.empty(len(a),dtype=float,device='cpu');branches=wp.empty(len(a),dtype=int,device='cpu')
    wp.launch(_combine,dim=len(a),inputs=[wp.array(a,dtype=wp.vec2,device='cpu'),wp.array(b,dtype=wp.vec2,device='cpu'),wp.array(m,device='cpu'),values,branches],device='cpu')
    actual=values.numpy()
    assert np.all(actual <= expected+1.e-9)
    assert np.all(expected-actual < 16.1e-6)
    assert np.all((branches.numpy() >= 0)&(branches.numpy() <= 4))
