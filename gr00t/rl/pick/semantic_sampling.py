"""GPU category -> discrete region -> supported position proposals, shared by tasks."""
import math
import numpy as np
import torch

from gr00t.rl.pick.semantic_sampling_config import CATEGORIES, RELATIONS, NON_FLOOR
from gr00t.rl.robot_control.tensor_random import episode_uniform
from gr00t.rl.scene.occupancy import NoSafeRobotSpawn
from gr00t.rl.scene.support_sampling_geometry import NUMERICAL_TOLERANCE_M


def reference_region_weights(grid, entries, arrays, heights):
    """Share physical reference-scale sites, rather than count region labels.

    This is a proposal weight, not a geometric admission rule. A long narrow
    sill retains its length-based capacity; refining a lattice or duplicating
    the same semantic domain must not give it additional sampling mass.
    """
    reference = float(grid.get('support_width_m', .05))
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError('A positive physical support reference width is required')
    step = grid['step_m']
    height, width = grid['shape']
    nx = math.ceil((width-1)*step/reference)+1
    ny = math.ceil((height-1)*step/reference)+1
    z = np.asarray(heights).reshape(-1)
    bins = []
    for entry, cells in zip(entries, arrays):
        x = np.floor((cells % width)*step/reference+1e-8).astype(np.int64)
        y = np.floor((cells // width)*step/reference+1e-8).astype(np.int64)
        level = np.rint(z[cells]/reference).astype(np.int64)
        key = ((level*ny+y)*nx+x)*len(RELATIONS)+RELATIONS.index(entry['relation'])
        bins.append(np.unique(key))
    counts = np.asarray([len(b) for b in bins])
    _, inverse, memberships = np.unique(np.concatenate(bins), return_inverse=True,
                                        return_counts=True)
    credits = 1./memberships[inverse]
    offsets = np.r_[0, counts.cumsum()[:-1]]
    return np.add.reduceat(credits, offsets), counts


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
        self.fixed_centers = torch.as_tensor(np.concatenate([
            np.isin(a, self.entries[r].get('_fixed_center_cells', []))
            for r, a in enumerate(arrays)]), device=device)
        self.categories = torch.tensor([RELATIONS.index(e['relation']) for e in self.entries],device=device)
        weights, capacity = reference_region_weights(grid, self.entries, arrays, heights)
        self.region_weights = torch.as_tensor(weights, device=device, dtype=torch.float64)
        self.reference_site_counts = capacity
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
        center = self.origin+torch.stack((x,y),-1).to(xy)*self.step
        result &= ~self.fixed_centers[loc] | ((xy-center).abs().amax(-1)<=NUMERICAL_TOLERANCE_M)
        if z is not None:
            result &= torch.isfinite(z) & ((z-self.heights[flat]).abs()<.006)
        return result

    def choose_regions(self, seeds, sampling, request='any', fixed=None, *, candidates=None, assets=None, allowed_regions=None):
        if assets is not None:
            from gr00t.rl.pick.object_position_semantics import compatible_regions
            if len(assets) != len(seeds):
                raise ValueError("One object is required per semantic sampling row")
            shape = (len(seeds),) if candidates is None else (len(seeds), candidates)
            region = torch.zeros(shape, device=self.device, dtype=torch.long)
            category = torch.zeros(len(seeds), device=self.device, dtype=torch.long)
            mass = torch.zeros(len(seeds), len(CATEGORIES), device=self.device)
            groups = {}
            for row, asset in enumerate(assets):
                groups.setdefault(tuple(compatible_regions(asset, self.entries)), []).append(row)
            for allowed, owners in groups.items():
                ids = torch.tensor(owners, device=self.device)
                try:
                    r, c, m = self.choose_regions(seeds[ids], sampling, request,
                        None if fixed is None else [fixed[i] for i in owners],
                        candidates=candidates, allowed_regions=allowed)
                except NoSafeRobotSpawn:
                    if fixed is not None:
                        raise
                    continue  # Zero mass rejects only these rows, not their batch partners.
                region[ids], category[ids], mass[ids] = r, c, m
            return region, category, mass
        allowed = []
        for e in self.entries:
            category = CATEGORIES[RELATIONS.index(e['relation'])]
            allowed.append(request=='any' or request==category
                or request=='floor' and category not in ('furniture_on','windowsill')
                or request=='furniture' and category in ('furniture_on','windowsill')
                or request=='table' and category in ('furniture_on','windowsill') and e.get('anchor_class') in ('table','desk','dining_table')
                or request in ('chair','sofa','bed','other_furniture') and category in ('furniture_on','windowsill') and e.get('anchor_class')==request)
        if allowed_regions is not None:
            allowed = [a and b for a, b in zip(allowed, allowed_regions, strict=True)]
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
        weights = self.region_weights[table] * (torch.arange(width, device=self.device)[None] < counts[:, None])
        cumulative_region = weights.cumsum(-1)
        cumulative_region /= cumulative_region[:, -1:].clamp_min(torch.finfo(weights.dtype).tiny)
        # Empty category rows cannot be drawn; their CDF is only padding.
        selection = torch.searchsorted(cumulative_region[category].contiguous(),
            random[:, 1:2].to(weights.dtype).contiguous(), right=True).squeeze(-1).clamp_max(width-1)
        region = table[category, selection]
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
                selection = torch.searchsorted(cumulative_region[category].contiguous(),
                    draws.to(weights.dtype).contiguous(), right=True).clamp_max(width-1)
                region=table[category[:,None],selection]
            else:
                # Physical admission retries retain the selected concrete region.
                region=region[:,None].expand(-1,candidates)
        return region,category,mass

    def prepare_edge_pools(self, boundary, minimum_width, maximum_setback=.16):
        if self.edge_pools is not None:
            return
        edges,inward,cdf=boundary
        region_count=len(self.entries)
        empty=torch.empty(0,device=self.device,dtype=torch.long)
        self.near_edge_cells=empty
        if not len(edges):
            self.edge_pools=(empty,cdf,torch.zeros(region_count,device=self.device),torch.zeros(region_count,device=self.device))
            return
        # Classify existing supported cells near actual boundary segments
        # once during scene setup. This provides a valid near-edge domain draw
        # when one interpolated edge/depth crosses a semantic hole or boundary.
        import shapely
        candidates=torch.unique(self.keys[torch.repeat_interleave(
            (self.categories==NON_FLOOR[0]) | (self.categories==NON_FLOOR[1]), self.counts)]%self.size)
        flat=candidates.cpu().numpy()
        if len(flat):
            points=np.column_stack((self.grid['x0']+(flat%self.shape[1])*self.step,
                self.grid['y0']+(flat//self.shape[1])*self.step))
            e=edges.detach().cpu().numpy();normals=inward.detach().cpu().numpy()
            tree=shapely.STRtree(shapely.linestrings(e[:,:,:2]))
            near=np.zeros(len(flat),bool);z=self.heights[candidates].cpu().numpy()
            for start in range(0,len(flat),16384):
                point_ids,edge_ids=tree.query(shapely.points(points[start:start+16384]),
                    predicate='dwithin',distance=maximum_setback)
                point_ids+=start
                delta=e[edge_ids,1,:2]-e[edge_ids,0,:2]
                relative=points[point_ids]-e[edge_ids,0,:2]
                along=(relative*delta).sum(-1)/(delta*delta).sum(-1)
                depth=(relative*normals[edge_ids]).sum(-1)
                minimum=minimum_width/2*np.abs(normals[edge_ids]).sum(-1)+.003
                valid=(along>=0)&(along<=1)&(depth>=minimum)&(depth<=maximum_setback)
                valid &= np.abs(z[point_ids]-e[edge_ids,:,2].mean(-1))<.006
                near[point_ids[valid]]=True
            self.near_edge_cells=candidates[torch.as_tensor(near,device=self.device)]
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

    def sample_targets(self, seeds, random, boundary, contacts, config, fixed=None, *, assets=None):
        region,category,mass=self.choose_regions(seeds,config.semantic_sampling,config.support_request,fixed,
            candidates=random.shape[1], assets=assets)
        self.prepare_edge_pools(boundary,config.support_min_width_m,getattr(config,'edge_setback_max_m',.16))
        offsets=self.offsets[region]
        selected=offsets+(random[...,10]*self.counts[region]).long()
        cells=self.keys[selected]%self.size
        xy=torch.stack((cells%self.shape[1],cells//self.shape[1]),-1).to(random)*self.step+self.origin
        xy+=(random[...,5:7]-.5)*self.step*(~self.fixed_centers[selected])[...,None]
        # Float32 addition at a world-space cell boundary can round a draw
        # into its neighbouring (possibly absent) cell. Retain the already
        # selected valid center instead of wasting that proposal.
        pixels=torch.floor((xy-self.origin)/self.step+.5).long()
        same=(pixels[...,0]==cells%self.shape[1])&(pixels[...,1]==cells//self.shape[1])
        center=torch.stack((cells%self.shape[1],cells//self.shape[1]),-1).to(random)*self.step+self.origin
        xy=torch.where(same[...,None],xy,center)
        edge_ids,cdf,prefix,total=self.edge_pools
        if len(edge_ids):
            choice=torch.searchsorted(cdf,(prefix[region]+random[...,9]*total[region]).contiguous(),right=True).clamp_max(len(edge_ids)-1)
            edges,inward,_=boundary;edge=edges[edge_ids[choice]];direction=inward[edge_ids[choice]]
            yaw=random[...,4]*(2*math.pi)
            local=torch.stack((yaw.cos()*direction[...,0]+yaw.sin()*direction[...,1],-yaw.sin()*direction[...,0]+yaw.cos()*direction[...,1]),-1)
            closest=(contacts[:,None,:,:2]*local[:,:,None]).sum(-1).amin(-1)
            probe=config.support_min_width_m/2*direction.abs().sum(-1)+.003
            minimum=torch.maximum(-closest+.003,probe)
            # Use the existing allowed edge setback, rather than confining
            # every position to a two-centimetre strip behind one edge.
            maximum=minimum.clamp_min(getattr(config,'edge_setback_max_m',.16))
            margin=minimum+(maximum-minimum)*random[...,6]
            fraction=random[...,5:6]
            edge_origin=edge[...,0,:2]*(1-fraction)+edge[...,1,:2]*fraction
            edge_xy=edge_origin+margin[...,None]*direction
            minimum_xy=edge_origin+minimum[...,None]*direction
            use=total[region]>0
            # Edge proposals in a center-only cell must use the same verified
            # coordinate as ordinary proposals in that cell.
            pixels=torch.floor((edge_xy-self.origin)/self.step+.5).long()
            flat=pixels[...,1]*self.shape[1]+pixels[...,0]
            key=region*self.size+flat
            loc=torch.searchsorted(self.keys,key.contiguous()).clamp_max(len(self.keys)-1)
            snap=(self.keys[loc]==key)&self.fixed_centers[loc]
            edge_xy=torch.where(snap[...,None],self.origin+pixels.to(edge_xy)*self.step,edge_xy)
            minimum_pixels=torch.floor((minimum_xy-self.origin)/self.step+.5).long()
            minimum_flat=minimum_pixels[...,1]*self.shape[1]+minimum_pixels[...,0]
            minimum_key=region*self.size+minimum_flat
            minimum_loc=torch.searchsorted(self.keys,minimum_key.contiguous()).clamp_max(len(self.keys)-1)
            minimum_snap=(self.keys[minimum_loc]==minimum_key)&self.fixed_centers[minimum_loc]
            minimum_xy=torch.where(minimum_snap[...,None],self.origin+minimum_pixels.to(minimum_xy)*self.step,minimum_xy)
            edge_valid=self.contains(region,edge_xy)
            if len(self.near_edge_cells):
                near_loc=torch.searchsorted(self.near_edge_cells,cells.contiguous()).clamp_max(len(self.near_edge_cells)-1)
                near_draw=self.near_edge_cells[near_loc]==cells
                edge_xy=torch.where((~edge_valid & near_draw)[...,None],xy,edge_xy)
                edge_valid |= near_draw
                # Keep an already supported near-edge draw. Replacing it with
                # a sampled edge can collapse a long sill onto one short side
                # when only that side's midpoint enters the edge pool.
                use &= ~near_draw
            edge_xy=torch.where((~edge_valid & self.contains(region,minimum_xy))[...,None],minimum_xy,edge_xy)
            # A boundary segment's midpoint may belong to a region while a
            # sampled endpoint/depth does not. Retain the already verified
            # domain draw when the edge proposal leaves that region.
            use &= self.contains(region,edge_xy)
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
