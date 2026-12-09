from types import SimpleNamespace
import numpy as np
import scipy.ndimage as ndi
import warp as wp
from gr00t.rl.scene.collision_semantics_refresh import _support_heights
from gr00t.rl.scene.support_component_audit import ComponentAudit


def make_audit():
    grid = dict(x0=-7.80625, y0=126.39375, step_m=.00625, shape=[100, 120])
    def plane(x1, y1, x2, y2, z):
        points = np.array([[x1,y1,z],[x2,y1,z],[x2,y2,z],[x1,y2,z]],np.float32)
        return points[[[0,1,2],[0,2,3]]]
    tri = np.concatenate([plane(-8.,126.,-6.,128.,0.),
                          plane(-7.55,126.65,-7.35,126.85,.12)])
    mesh = wp.Mesh(points=wp.array(tri.reshape(-1,3), dtype=wp.vec3, device='cpu'),
                   indices=wp.array(np.arange(12,dtype=np.int32), dtype=wp.int32, device='cpu'))
    h,w = grid['shape']
    z_out,hit_out = wp.empty(h*w,dtype=float,device='cpu'),wp.empty(h*w,dtype=int,device='cpu')
    wp.launch(_support_heights, dim=h*w, inputs=[mesh.id,w,grid['x0'],grid['y0'],
              grid['step_m'],z_out,hit_out], device='cpu')
    z,hit = z_out.numpy().reshape(h,w),hit_out.numpy().reshape(h,w)
    good = hit>=0
    minimum = ndi.minimum_filter(np.where(good,z,-np.inf),size=9,mode='constant',cval=-np.inf)
    maximum = ndi.maximum_filter(np.where(good,z,np.inf),size=9,mode='constant',cval=np.inf)
    good &= (maximum-z<.006)&(z-minimum<.006)
    owners = np.where(good,np.maximum(hit,0)//2,-1).astype(np.int32)
    audit = ComponentAudit.__new__(ComponentAudit)
    audit.mesh,audit.face_owners,audit.owners = mesh,np.array([0,0,1,1]),owners
    audit.check = SimpleNamespace(grid=grid,step=grid['step_m'],flatness=.006,
                                 heights=np.where(good,z,np.nan))
    return audit


def test_local_patch_preserves_global_float_origin_and_explains_book_boundary():
    audit = make_audit()
    patch = audit.raw_patch([25,20],[85,95])
    assert patch['ray_hit'].all()
    assert (patch['ray_hit']&~patch['valid']).any()
    assert set(np.unique(patch['owner'])) == {0,1}


def test_patch_at_global_edge_keeps_missing_probe_halo_rejection():
    audit = make_audit()
    patch = audit.raw_patch([0,0],[20,20])
    assert not patch['valid'][:4].any()
    assert not patch['valid'][:,:4].any()
    assert patch['valid'][4:,4:].all()
