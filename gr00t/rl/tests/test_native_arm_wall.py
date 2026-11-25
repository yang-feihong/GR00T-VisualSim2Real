"""Regression poses audited against the USD convex parts by independent GJK."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gr00t.rl.auto_open.first_pull_wall import FirstPullArmWallGPU


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('adapter',['none','original_hand','route_original_hand'])
def test_finite_native_frame_corrects_false_rejection_and_retains_10mm_margin(device,adapter):
    if device == 'cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    path = Path(__file__).parents[1]/'data/robots/b2z1_lab30/b2z1.usd'
    checker = FirstPullArmWallGPU(device=device,asset_path=path)
    fixtures = json.loads((Path(__file__).parent/'fixtures/native_wall_cases.json').read_text())
    def ten(values):return torch.tensor(np.array(values),device=device,dtype=torch.float64)
    # Distinct frames and queries in a single batch exercise owner indexing.
    keys = fixtures[0]['inputs']
    values = {k:ten([x['inputs'][k] for x in fixtures]) for k in keys}
    frames = [x['obstacles'] for x in fixtures]
    assert len(frames[0]) == len(frames[1])
    scene = SimpleNamespace(body=ten([[[0,0,0,1,0,0,0]]]*2),
        moving_with_panel=torch.zeros(2,1,device=device,dtype=torch.bool),mesh_groups=[],
        box_groups=[(0,ten([[o['center'] for o in f] for f in frames]),
                       ten([[o['axes'] for o in f] for f in frames]),
                       ten([[o['half'] for o in f] for f in frames]))])
    old = checker.clearance(*(values[k] for k in keys))
    assert (old < .01).all()
    rows = torch.tensor([0,1],device=device)
    query=scene
    if adapter!='none':
        from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
        query=OriginalMeshScene(scene,object())
        if adapter=='route_original_hand':query=SimpleNamespace(source=query)
    gap = checker.finite_clearance(values['roots'],values['arms'],values['gripper'],query,rows)
    assert (gap >= .01).tolist() == [True,False]
    assert torch.isfinite(gap).all()
    one = checker.finite_clearance(values['roots'][1:],values['arms'][1:],values['gripper'][1:],query,rows[1:])
    torch.testing.assert_close(one,gap[1:])
    # Unsupported static mesh geometry fails closed rather than disappearing.
    scene.mesh_groups=[(0,SimpleNamespace(geometries=[object()],scene_indices=rows*0))]
    assert not torch.isfinite(checker.finite_clearance(values['roots'],values['arms'],values['gripper'],query,rows)).any()
