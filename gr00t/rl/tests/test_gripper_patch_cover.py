import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import (
    encode_normal,decode_normal,normal_from_code,slab_support,surface_patch_cover)


@wp.kernel
def _decode(codes:wp.array(dtype=wp.uint32),out:wp.array(dtype=wp.vec3)):
    i=wp.tid();out[i]=normal_from_code(codes[i])


@wp.kernel
def _support(normals:wp.array(dtype=wp.vec3),r:wp.array(dtype=float),hi:wp.array(dtype=float),lo:wp.array(dtype=float),
             direction:wp.array(dtype=wp.vec3),out:wp.array(dtype=float)):
    i=wp.tid();out[i]=slab_support(normals[i],r[i],hi[i],lo[i],direction[i])


def test_odd_octahedral_codec_preserves_axes_and_matches_cpu_decoder():
    axes=np.concatenate((np.eye(3),-np.eye(3)))
    np.testing.assert_allclose(decode_normal(encode_normal(axes)),axes,atol=1.e-15)
    codes=np.arange(225,dtype=np.uint32);out=wp.empty(225,dtype=wp.vec3,device='cpu')
    wp.launch(_decode,dim=225,inputs=[wp.array(codes,dtype=wp.uint32,device='cpu'),out],device='cpu')
    np.testing.assert_allclose(out.numpy(),decode_normal(codes),atol=2.e-7)


@pytest.mark.parametrize('voronoi_tolerance_m',[None,.0001])
def test_patch_partition_keeps_original_points_and_covers_complete_unsampled_faces(voronoi_tolerance_m):
    points=np.array([[x,y,0.]for x in np.linspace(0,.008,5)for y in np.linspace(0,.006,4)])
    tri=np.array([[[0.,0.,0.],[.008,0.,0.],[.008,.006,0.]],[[0.,0.,0.],[.008,.006,0.],[0.,.006,0.]]])
    result=surface_patch_cover(tri,points,.0016,voronoi_tolerance_m=voronoi_tolerance_m)
    assert len(result['metadata'])==len(points)
    assert result['maximum_parent_area_error']<1.e-18
    patch=result['patches'];owner=result['owners'];delta=patch-points[owner,None]
    assert (np.linalg.norm(delta,axis=-1)<=result['radii'][owner,None]+1.e-12).all()
    d=(delta*result['normals'][owner,None]).sum(-1)
    assert (d<=result['positive'][owner,None]+1.e-12).all()
    assert (-d<=result['negative'][owner,None]+1.e-12).all()
    assert result['positive'].max()<.00002 and result['negative'].max()<.00002


@pytest.mark.parametrize('voronoi_tolerance_m',[None,.0001])
def test_slab_support_bounds_every_assigned_patch_vertex_for_random_directions(voronoi_tolerance_m):
    points=np.array([[x,y,0.]for x in np.linspace(0,.008,5)for y in np.linspace(0,.006,4)])
    tri=np.array([[[0.,0.,0.],[.008,0.,0.],[.008,.006,0.]],[[0.,0.,0.],[.008,.006,0.],[0.,.006,0.]]])
    a=surface_patch_cover(tri,points,.0016,voronoi_tolerance_m=voronoi_tolerance_m);ids=a['owners'];rng=np.random.default_rng(6)
    g=rng.normal(size=(len(ids),3));g/=np.linalg.norm(g,axis=1,keepdims=True)
    output=wp.empty(len(g),dtype=float,device='cpu')
    wp.launch(_support,dim=len(g),inputs=[wp.array(a['normals'][ids],dtype=wp.vec3,device='cpu'),
        wp.array(a['radii'][ids].astype(np.float32),device='cpu'),wp.array(a['positive'][ids].astype(np.float32),device='cpu'),
        wp.array(a['negative'][ids].astype(np.float32),device='cpu'),wp.array(g,dtype=wp.vec3,device='cpu'),output],device='cpu')
    exact=((a['patches']-points[ids,None])*g[:,None]).sum(-1).max(1)
    assert (output.numpy()>=exact-1.e-9).all()
