from types import SimpleNamespace
import numpy as np
import torch
from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
from gr00t.rl.pick.semantic_sampling_provenance import sampling_input_signature


def inputs():
    cat = SemanticRegionCatalog(dict(shape=[3,3],x0=0.,y0=0.,step_m=.00625),
        [dict(id='sill',relation='windowsill_on',room_id='r',anchor_id='w',
              _fixed_center_cells=np.array([4]))], [np.array([4,5])],
        np.full((3,3),.9),'cpu','source')
    boundary = (torch.empty((0,2,3)),torch.empty((0,2)),torch.empty(0))
    config = SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1.,)*6,assets_root='/stage'),
                             support_request='any',support_min_width_m=.05,edge_setback_max_m=.16)
    return cat,boundary,config,torch.zeros((1,8,12)),torch.zeros((1,4,3))


def test_storage_move_does_not_change_effective_sampler_inputs():
    args = inputs()
    first = sampling_input_signature(*args)['sha256']
    args[2].semantic_sampling = SemanticSamplingConfig((1.,)*6,assets_root='/published')
    assert sampling_input_signature(*args)['sha256'] == first


def test_fixed_center_and_category_weights_are_not_metadata_only_changes():
    args = inputs()
    first = sampling_input_signature(*args)['sha256']
    args[0].fixed_centers[0] = False
    assert sampling_input_signature(*args)['sha256'] != first
    args = inputs()
    args[2].semantic_sampling = SemanticSamplingConfig((2.,1.,1.,1.,1.,1.))
    assert sampling_input_signature(*args)['sha256'] != first
