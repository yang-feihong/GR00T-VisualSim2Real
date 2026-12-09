from types import SimpleNamespace
import numpy as np
import torch
from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
from gr00t.rl.robot_control.tensor_random import episode_uniform


def test_short_side_edge_pool_does_not_collapse_valid_long_sill_draws():
    grid=dict(x0=0.,y0=0.,step_m=.01,shape=[14,114],support_width_m=.05)
    yy,xx=np.mgrid[4:10,5:105]
    cells=(yy*114+xx).ravel()
    entries=[dict(id='sill',relation='windowsill_on')]
    cat=SemanticRegionCatalog(grid,entries,[cells],np.full((14,114),.9),'cpu','source')
    edges=torch.tensor([[[0.,0.,.9],[1.1,0.,.9]],[[.02,.04,.9],[.02,.12,.9]]])
    boundary=(edges,torch.tensor([[0.,1.],[1.,0.]]),torch.tensor([1.1,1.18]))
    config=SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1.,)*6),support_request='any',
                           support_min_width_m=.05,edge_setback_max_m=.16)
    random=episode_uniform(torch.tensor([7]),0x504C4143,1024,12)
    contacts=torch.tensor([[[-.025,-.025,0],[.025,-.025,0],[.025,.025,0],[-.025,.025,0]]])
    xy,region,_,_=cat.sample_targets(torch.tensor([7]),random,boundary,contacts,config,
        fixed=[dict(region_id='sill',category='windowsill',source_sha256='source')])
    assert cat.edge_pools[0].tolist()==[1]  # Only the short side has an admitted midpoint.
    assert cat.contains(region,xy).all()
    assert float(torch.max(xy[...,0])-torch.min(xy[...,0]))>.9
