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
