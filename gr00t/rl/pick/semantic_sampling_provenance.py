"""Bind empirical sampling evidence to effective inputs, not storage paths."""

import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
import torch


def sampling_input_signature(catalog, boundary, config, random, contacts):
    """Digest every effective input of the reference sample_targets exercise.

    A release marker or a directory move does not change these inputs. Masks,
    fixed-center flags, region identity, heights, boundary tensors, algorithms,
    category weights and the actual random/contact tensors do change them.
    This permits an explicit equality check after metadata-only publication;
    it never treats a different sampling domain as equivalent.
    """
    modules = [importlib.import_module('gr00t.rl.pick.'+name) for name in
               ('semantic_sampling', 'semantic_sampling_config')]
    modules.append(importlib.import_module('gr00t.rl.robot_control.tensor_random'))
    code = {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in modules}
    metadata = dict(source_sha256=catalog.source_sha, grid=catalog.grid,
                    entries=[{k:v for k,v in entry.items() if not k.startswith('_')}
                             for entry in catalog.entries],
                    category_weights=list(config.semantic_sampling.weights),
                    support_request=config.support_request,
                    support_min_width_m=config.support_min_width_m,
                    edge_setback_max_m=getattr(config, 'edge_setback_max_m', .16),
                    numerical_tolerance_m=modules[0].NUMERICAL_TOLERANCE_M,
                    device=str(catalog.device), torch_version=torch.__version__,
                    numpy_version=np.__version__, algorithms=code)
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',',':'),
                                      ensure_ascii=False, allow_nan=False).encode())
    def array(name, value):
        value = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([name,value.dtype.str,list(value.shape)]).encode())
        digest.update(value.tobytes())
    for name in ('keys','counts','offsets','fixed_centers','categories','region_weights',
                 'reference_site_counts','heights','origin'):
        array(name,getattr(catalog,name))
    for name,value in zip(('boundary_edges','boundary_inward','boundary_cdf'),boundary):
        array(name,value)
    array('random',random)
    array('contacts',contacts)
    return dict(version='effective_semantic_sampling_inputs_v1', sha256=digest.hexdigest(),
                algorithms=code, regions=len(catalog.entries),
                scope='exact reference sampler input equality; not independent semantic approval')
