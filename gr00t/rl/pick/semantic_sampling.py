"""GPU category -> discrete region -> supported position proposals, shared by tasks."""
import math
import numpy as np
import torch

from gr00t.rl.pick.semantic_sampling_config import CATEGORIES, RELATIONS, NON_FLOOR
from gr00t.rl.robot_control.tensor_random import episode_uniform
from gr00t.rl.scene.occupancy import NoSafeRobotSpawn


class SemanticRegionCatalog:
    def __init__(self, grid, entries, cells, heights, device, source_sha=''):
        keep = [i for i,e in enumerate(entries) if e['relation'] in RELATIONS and len(cells[i])]
        self.entries = [entries[i] for i in keep]
        self.source_sha = source_sha
        self.grid = grid
        self.device = device
        self.shape = tuple(grid['shape'])
        self.size = int(np.prod(self.shape))
        self.step = grid['step_m']
        self.origin = torch.tensor([grid['x0'],grid['y0']],device=device,dtype=torch.float32)
        self.heights = torch.as_tensor(np.asarray(heights).reshape(-1).copy(),device=device,dtype=torch.float32)
        arrays = [np.unique(cells[i]) for i in keep]
        if not arrays:
            raise NoSafeRobotSpawn('Scene has no nonempty support semantic regions')
        counts = np.array([len(a) for a in arrays],np.int64)
        self.counts = torch.as_tensor(counts,device=device)
        self.offsets = torch.as_tensor(np.r_[0,counts.cumsum()[:-1]],device=device)
        keys = np.concatenate([a+r*self.size for r,a in enumerate(arrays)])
        self.keys = torch.as_tensor(keys,device=device)
        self.categories = torch.tensor([RELATIONS.index(e['relation']) for e in self.entries],device=device)
        self.id_to_index = {e['id']:i for i,e in enumerate(self.entries)}
        self.edge_pools = None

    def contains(self, region, xy, z=None):
        pixels = torch.floor((xy-self.origin)/self.step+.5).long()
        x,y = pixels.unbind(-1)
        bounds = torch.isfinite(xy).all(-1) & (x>=0) & (x<self.shape[1]) & (y>=0) & (y<self.shape[0])
        flat = y.clamp(0,self.shape[0]-1)*self.shape[1]+x.clamp(0,self.shape[1]-1)
        key = region*self.size+flat
        loc = torch.searchsorted(self.keys,key.contiguous()).clamp_max(len(self.keys)-1)
        result = bounds & (self.keys[loc]==key)
        if z is not None:
            result &= torch.isfinite(z) & ((z-self.heights[flat]).abs()<.006)
        return result

    def choose_regions(self, seeds, sampling, request='any', fixed=None, *, candidates=None):
        allowed = []
        for e in self.entries:
            category = CATEGORIES[RELATIONS.index(e['relation'])]
            allowed.append(request=='any' or request==category
                or request=='floor' and category not in ('furniture_on','windowsill')
                or request=='furniture' and category in ('furniture_on','windowsill')
                or request=='table' and category in ('furniture_on','windowsill') and e.get('anchor_class') in ('table','desk','dining_table')
                or request in ('chair','sofa','bed','other_furniture') and category in ('furniture_on','windowsill') and e.get('anchor_class')==request)
        members = [[i for i,e in enumerate(self.entries) if allowed[i] and e['relation']==relation] for relation in RELATIONS]
        active = [w if members[i] else 0 for i,w in enumerate(sampling.weights)]
        scale = max(active)
        if scale <= 0:
            raise NoSafeRobotSpawn(f'No configured nonempty support semantic class for request={request}')
        mass = torch.tensor([w / scale for w in active],device=self.device,dtype=torch.float32)
        mass = mass/mass.sum()
        cumulative = mass.cumsum(0)
        cumulative = cumulative / cumulative[-1]
        random = episode_uniform(seeds,0x53454D43,1,2)[:,0]
        category = torch.searchsorted(cumulative,random[:,0].contiguous(),right=True).clamp_max(len(CATEGORIES)-1)
        width = max(map(len,members))
        table = torch.tensor([row+[0]*(width-len(row)) for row in members],device=self.device,dtype=torch.long)
        counts = torch.tensor(list(map(len,members)),device=self.device)
        region = table[category,(random[:,1]*counts[category]).long()]
        if fixed is not None:
            ids=[]
            for item in fixed:
                ident=item['region_id']
                if ident not in self.id_to_index:
                    raise NoSafeRobotSpawn(f'Requested semantic region is no longer present: {ident}')
                i=self.id_to_index[ident]
                cat = RELATIONS.index(self.entries[i]['relation'])
                if item.get('source_sha256', self.source_sha) != self.source_sha:
                    raise NoSafeRobotSpawn('Semantic retry source version mismatch')
                if CATEGORIES[cat]!=item['category'] or not allowed[i] or sampling.weights[cat] <= 0:
                    raise NoSafeRobotSpawn('Semantic retry category/region mismatch')
                ids.append(i)
            region=torch.tensor(ids,device=self.device);category=self.categories[region]
        if candidates is not None:
            if fixed is None:
                draws=episode_uniform(seeds,0x5245474E,candidates,1)[...,0]
                region=table[category[:,None],(draws*counts[category,None]).long()]
            else:
                # Physical admission retries retain the selected concrete region.
                region=region[:,None].expand(-1,candidates)
        return region,category,mass

    def prepare_edge_pools(self, boundary, minimum_width):
        if self.edge_pools is not None:
            return
        edges,inward,cdf=boundary
        region_count=len(self.entries)
        empty=torch.empty(0,device=self.device,dtype=torch.long)
        if not len(edges):
            self.edge_pools=(empty,cdf,torch.zeros(region_count,device=self.device),torch.zeros(region_count,device=self.device))
            return
        center=edges.mean(1)
        center[:,:2]+=inward*(minimum_width/2*inward.abs().sum(-1)+.003)[:,None]
        regions=torch.where((self.categories==NON_FLOOR[0]) | (self.categories==NON_FLOOR[1]))[0]
        pairs=[]
        # Static scene setup is bounded by region x edge pairs, never by environments.
        chunk=max(1,262144//len(edges))
        for start in range(0,len(regions),chunk):
            rr=regions[start:start+chunk]
            valid=self.contains(rr[:,None],center[None,:,:2].expand(len(rr),-1,-1),center[None,:,2].expand(len(rr),-1))
            r,e=torch.where(valid);pairs.append(rr[r]*len(edges)+e)
        keys=torch.cat(pairs).sort().values if pairs else empty
        rid=keys//len(edges);eid=keys%len(edges)
        weights=torch.diff(cdf,prepend=cdf.new_zeros(1))[eid]
        totals=torch.zeros(region_count,device=self.device,dtype=cdf.dtype).scatter_add_(0,rid,weights)
        self.edge_pools=(eid,weights.cumsum(0),totals.cumsum(0)-totals,totals)

    def sample_targets(self, seeds, random, boundary, contacts, config, fixed=None):
        region,category,mass=self.choose_regions(seeds,config.semantic_sampling,config.support_request,fixed,
            candidates=random.shape[1])
        self.prepare_edge_pools(boundary,config.support_min_width_m)
        offsets=self.offsets[region]
        cells=self.keys[offsets+(random[...,10]*self.counts[region]).long()]%self.size
        xy=torch.stack((cells%self.shape[1],cells//self.shape[1]),-1).to(random)*self.step+self.origin
        xy+=(random[...,5:7]-.5)*self.step
        edge_ids,cdf,prefix,total=self.edge_pools
        if len(edge_ids):
            choice=torch.searchsorted(cdf,(prefix[region]+random[...,9]*total[region]).contiguous(),right=True).clamp_max(len(edge_ids)-1)
            edges,inward,_=boundary;edge=edges[edge_ids[choice]];direction=inward[edge_ids[choice]]
            yaw=random[...,4]*(2*math.pi)
            local=torch.stack((yaw.cos()*direction[...,0]+yaw.sin()*direction[...,1],-yaw.sin()*direction[...,0]+yaw.cos()*direction[...,1]),-1)
            closest=(contacts[:,None,:,:2]*local[:,:,None]).sum(-1).amin(-1)
            probe=config.support_min_width_m/2*direction.abs().sum(-1)+.003
            margin=torch.maximum(-closest+.003+.02*random[...,6],probe)
            fraction=random[...,5:6]
            edge_xy=edge[...,0,:2]*(1-fraction)+edge[...,1,:2]*fraction+margin[...,None]*direction
            use=total[region]>0
            xy=torch.where(use[...,None],edge_xy,xy)
        return xy,region,category,mass

    def descriptor(self, region, mass):
        entry=self.entries[region]
        return dict(category=CATEGORIES[RELATIONS.index(entry['relation'])],region_id=entry['id'],
            label=entry.get('label',entry['id']),scene_id=entry.get('scene'),room_id=entry['room_id'],
            anchor_id=entry['anchor_id'],relation=entry['relation'],source_sha256=self.source_sha,
            available_category_probabilities=dict(zip(CATEGORIES,mass,strict=True)))


def scene_semantic_catalog(record, geometry, config):
    from gr00t.rl.pick.semantic_assets import load_scene_semantics
    if not hasattr(geometry,'pick_semantic_catalogs'):
        geometry.pick_semantic_catalogs={}
    key=(str(record.usd_path),config.semantic_sampling.assets_root,config.support_min_width_m,
         config.edge_setback_max_m,config.support_height_max_m)
    if key not in geometry.pick_semantic_catalogs:
        grid,entries,cells,heights,sha=load_scene_semantics(record,config.semantic_sampling)
        geometry.pick_semantic_catalogs[key]=SemanticRegionCatalog(grid,entries,cells,heights,geometry.device,sha)
    return geometry.pick_semantic_catalogs[key]
