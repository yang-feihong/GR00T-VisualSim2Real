"""BVH selection remains complete under tiny workspace and owner splitting."""
import pytest
import torch
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.robot_control import triangle_candidates as module


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_candidate_budget_preserves_all_original_faces(device,monkeypatch):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    generator=torch.Generator().manual_seed(119)
    triangles=(torch.rand(37,3,3,generator=generator)-.5).to(device)
    mesh=TriangleCollision(triangles,device)
    lower=(torch.rand(11,3,generator=generator)-.8).double().to(device)
    upper=lower+.7
    lower[0]=-.6;upper[0]=.6
    exact=((upper[:,None]>=triangles.double().amin(1)[None]) &
           (lower[:,None]<=triangles.double().amax(1)[None])).all(-1)
    expected=set(zip(*[x.cpu().tolist() for x in torch.where(exact)]))
    monkeypatch.setattr(module,'_CANDIDATE_LIMIT',3)
    observed=[]
    for owner,face in module.triangle_candidates(mesh.mesh,lower,upper):
        assert len(owner)<=3
        points=triangles[face].double()
        keep=((upper[owner]>=points.amin(1))&(lower[owner]<=points.amax(1))).all(-1)
        observed.extend(zip(owner[keep].cpu().tolist(),face[keep].cpu().tolist()))
    assert len(observed)==len(set(observed))
    assert set(observed)==expected
    assert list(module.triangle_candidates(mesh.mesh,lower[:0],upper[:0]))==[]


def test_indexed_storage_preserves_faces_labels_and_collision_results():
    import numpy as np
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    # Repeated vertices, opposite faces and per-face labels must all survive.
    triangles = np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],
                          [[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]]], dtype=np.float32)
    labels = np.array([0,1], dtype=np.int32)
    indexed = TriangleCollision(triangles, 'cpu', face_groups=labels)
    expanded = TriangleCollision(triangles.reshape(-1,3), 'cpu',
                                 indices=np.arange(6,dtype=np.int32), face_groups=labels)
    assert len(indexed.points) == 3
    assert torch.equal(indexed.points[indexed.indices.long()].reshape(-1,3,3), torch.from_numpy(triangles))
    assert torch.equal(indexed.face_groups, expanded.face_groups)
    signs = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    corners = signs[None].float()*.1 + torch.tensor([[.2,.2,0.],[2.,2.,2.]])[:,None]
    assert torch.equal(indexed.clear(corners,0.),expanded.clear(corners,0.))
