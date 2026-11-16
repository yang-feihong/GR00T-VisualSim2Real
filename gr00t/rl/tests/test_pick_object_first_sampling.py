"""Object placement precedes robot approaches and cannot use fictitious ground."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from gr00t.rl.pick import randomization
from gr00t.rl.scene.scene_geometry import static_scene_geometry
from gr00t.rl.scene.support_surfaces import native_support_rays, support_rays
from gr00t.rl.tests.test_pick_gpu_preparation import proposal_fixture


def test_independent_objects_do_not_depend_on_arrival_station_pool(monkeypatch):
    record, geometry = proposal_fixture(monkeypatch, torch.device('cpu'))
    asset = {'size_m': [.04]*3}
    config = randomization.PickRandomizationConfig(candidates=32)
    result = randomization.sample_candidates_batch(record, [asset], geometry, [420601], config)[0]
    assert len(result['object_position']) == 32
    assert len(torch.unique(result['object_position'][:, :2], dim=0)) == 32
    occupancy_type = randomization.Occupancy
    class ShiftedArrivalPool(occupancy_type):
        def __init__(self, *args):
            super().__init__(*args)
            self.station_positions = torch.tensor([[900., 900.]])
    monkeypatch.setattr(randomization, 'Occupancy', ShiftedArrivalPool)
    geometry.pick_proposal_inputs = {}
    shifted = randomization.sample_candidates_batch(record, [asset], geometry, [420601], config)[0]
    for key in ['object_position', 'station_xy']:
        torch.testing.assert_close(result[key], shifted[key], rtol=0, atol=0)


def test_any_support_selects_available_candidates_instead_of_binding_seed(monkeypatch):
    record, geometry = proposal_fixture(monkeypatch, torch.device('cpu'))
    asset = {'size_m': [.04]*3}
    config = randomization.PickRandomizationConfig(candidates=16)
    row = randomization.sample_candidates_batch(record, [asset], geometry, [1], config)[0]
    row['checks']['valid'][:] = True
    row['support_type'][:8] = 1
    row['support_z'][:8] = .6
    seeds = list(range(100))
    for valid_furniture in [True, False]:
        row['checks']['valid'][:8] = valid_furniture
        selected, _ = randomization.select_and_serialize_batch(
            [row]*len(seeds), record, [asset]*len(seeds), seeds, ['any']*len(seeds), config)
        assert all(e is not None for e in selected)
        if not valid_furniture:
            assert all(e['support_kind'] == 'floor' for e in selected)
    # Explicit furniture requests retain their existing restriction.
    selected, _ = randomization.select_and_serialize_batch(
        [row], record, [asset], [1], ['furniture'], config)
    assert selected == [None]


def test_real_occupancy_bounds_are_distinct_from_robot_clearance(tmp_path):
    Image.fromarray(np.full((80,80),255,np.uint8)).save(tmp_path/'occupancy.png')
    (tmp_path/'occupancy.json').write_text(json.dumps({'scale':.05,'upper':[2,2,1],'lower':[-2,-2,.1]}))
    record=SimpleNamespace(scene_id='room',occupancy_path=tmp_path/'occupancy.png',
        occupancy_metadata_path=tmp_path/'occupancy.json')
    occ=randomization.Occupancy(record,'cpu',randomization.PickRandomizationConfig())
    points=torch.tensor([[1.9,0.],[2.01,0.],[0.,2.01],[float('nan'),0.]])
    assert occ.contains(points).tolist()==[True,False,False,False]
    assert not occ.free(points).any()
    assert len(occ.floor_positions)>len(occ.positions)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Native BVH queries use CUDA')
@pytest.mark.parametrize('backend',['native','packet'])
def test_auxiliary_ground_remains_for_collision_but_never_for_initial_placement(backend):
    device='cuda:0'
    points=torch.tensor([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],device=device,dtype=torch.float32)
    faces=torch.tensor([[0,1,2],[0,2,3]],device=device,dtype=torch.int32)
    g=static_scene_geometry(points,faces,device,labels=torch.zeros(2,device=device,dtype=torch.long),
        ground_plane_z_m=0,backend=backend)
    origins=points.new_tensor([[.25,.25,.2],[1.5,.5,.2]])
    ends=origins.clone();ends[:,2]=-.2
    _,normal,_=support_rays(g,origins,ends)
    assert (normal[:,2]>.97).all()
    hits,normal,_=native_support_rays(g,origins,ends)
    assert normal[0,2]>.97
    assert not normal[1].any()
    torch.testing.assert_close(hits[1],ends[1])
    # The existing collision queries retain their actual simulation ground.
    assert (g.rays(origins,ends)[1][:,2]>.97).all()


def test_half_budget_uses_independent_furniture_objects_and_half_floor(monkeypatch):
    record, geometry = proposal_fixture(monkeypatch, torch.device('cpu'))
    monkeypatch.setattr(randomization, '_furniture_edges', lambda geometry, config: (
        torch.tensor([[[-1., -1., .6], [1., -1., .6]]]),
        torch.tensor([[0., 1.]]), torch.tensor([2.])))
    def capture(geometry, occupancy, proposals, config, **kwargs):
        return {'proposal': proposals[4], 'heading': proposals[2]}
    monkeypatch.setattr(randomization, '_evaluate_candidates', capture)
    config = randomization.PickRandomizationConfig(candidates=1000)
    row = randomization.sample_candidates_batch(record, [{'size_m': [.04]*3}], geometry, [420601], config)[0]
    xy = row['proposal']
    assert xy.shape == (1000, 2)
    assert (xy[:500, 1] < -.9).all()
    assert (xy[500:].abs() <= .025).all()
    assert len(torch.unique(xy[:500], dim=0)) == 500
    assert len(torch.unique(xy[500:], dim=0)) == 500
    assert ((row['heading'][:500] - np.pi/2).abs() <= np.pi/3).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Native BVH queries use CUDA')
def test_boundary_preserves_usable_ends_when_midpoint_is_obstructed(tmp_path):
    device = 'cuda:0'
    points = torch.tensor([[-3,-3,0],[3,-3,0],[3,3,0],[-3,3,0],
                           [-1,-1,.6],[1,-1,.6],[1,1,.6],[-1,1,.6],
                           [-.3,-1.1,1.2],[.3,-1.1,1.2],[.3,-.8,1.2],[-.3,-.8,1.2]], device=device)
    faces = torch.tensor([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[8,9,10],[8,10,11]], device=device)
    geometry = static_scene_geometry(points, faces, device,
        labels=torch.tensor([0,0,1,1,1,1], device=device), ground_plane_z_m=0)
    edges, inward, cumulative = randomization._furniture_edges(geometry, randomization.PickRandomizationConfig())
    centers = edges.mean(1)
    front = centers[centers[:,1] < -.99]
    assert (front[:,0] < -.4).any()
    assert (front[:,0] > .4).any()
    assert not (front[:,0].abs() < .25).any()
    assert ((edges[:,1,:2]-edges[:,0,:2]).norm(dim=-1) <= .05001).all()
    cached = randomization._furniture_edges(geometry, randomization.PickRandomizationConfig())
    assert cached[0] is edges


def test_coarse_approach_preference_never_removes_other_edges():
    class Occupancy:
        def free(self, xy, **kwargs):
            return xy[..., 0] < 0
    geometry = SimpleNamespace(device='cpu', visible=lambda a,b: torch.ones(a.shape[:-1], dtype=torch.bool))
    edges = torch.tensor([[[-2.1,0,.6],[-1.9,0,.6]], [[1.9,0,.6],[2.1,0,.6]]])
    inward = torch.tensor([[0.,1.], [0.,1.]])
    boundary = edges, inward, torch.tensor([.2,.4])
    selected = randomization._prefer_approachable_edges(Occupancy(), geometry, boundary, randomization.PickRandomizationConfig())
    assert selected[0] is edges
    mass = torch.diff(selected[2], prepend=torch.zeros(1))
    assert (mass > 0).all()
    assert mass[0] > mass[1]
    torch.testing.assert_close(mass, torch.tensor([.75,.25]))
    geometry.visible = lambda a,b: torch.zeros(a.shape[:-1], dtype=torch.bool)
    assert randomization._prefer_approachable_edges(Occupancy(), geometry, boundary, randomization.PickRandomizationConfig()) is boundary
