"""Resolve native handle parts inside source meshes using shared geometry rules."""
import numpy as np
from .mesh_partition import face_components


def plane_section(points,faces,n):
    if isinstance(faces,tuple):p,q=faces
    else:
        p=np.concatenate([points[f] for f in faces]);q=np.concatenate([np.roll(points[f],-1,axis=0) for f in faces])
    d=q[:,0]-p[:,0];mask=(abs(d)>1e-12)&((p[:,0]-n)*(q[:,0]-n)<=0)
    return (p[mask]+((n-p[mask,0])/d[mask])[:,None]*(q[mask]-p[mask]))[:,1:]


def infer_internal_handle_binding(clouds,faces,basis,hinge_world,evidence_indices):
    basis=np.asarray(basis);projected=[np.asarray(p,dtype=float)@basis.T for p in clouds]
    hinge=np.asarray(hinge_world)@basis.T;allp=np.concatenate(projected);height=np.ptp(allp[:,2]);width=np.ptp(allp[:,1]);sizes=np.array([np.ptp(p,axis=0) for p in projected])
    broad=(sizes[:,2]>.45*height)|(sizes[:,1]>.55*width)
    if not broad.any():broad[int(np.argmax(sizes[:,1]*sizes[:,2]))]=True
    body=np.concatenate([p for p,b in zip(projected,broad) if b]);mid=float((body[:,0].min()+body[:,0].max())/2)
    selected=np.concatenate([projected[i] for i in evidence_indices]);hardware_mid=float((selected[:,0].min()+selected[:,0].max())/2)
    # Expand a single reported hardware mesh to its geometric mirror partner;
    # a legacy group frame can have hidden the opposite source mesh.
    initial=list(evidence_indices);expanded=set(initial)
    centers=np.array([(p.min(0)+p.max(0))/2 for p in projected])
    for i in initial:
        for j in range(len(projected)):
            if j in expanded or broad[j]:continue
            if (centers[i,0]-mid)*(centers[j,0]-mid)>=0:continue
            if np.linalg.norm(centers[i,1:]-centers[j,1:])>.012:continue
            if np.all(abs(sizes[i]-sizes[j])<=np.maximum(.002,.12*sizes[i])):expanded.add(j)
    evidence_indices=sorted(expanded);selected=np.concatenate([projected[i] for i in evidence_indices])
    crosses_panel=selected[:,0].min()<mid-.005 and selected[:,0].max()>mid+.005
    hardware_mid=float((selected[:,0].min()+selected[:,0].max())/2) if crosses_panel else mid
    free=max((allp[:,1].min(),allp[:,1].max()),key=lambda t:abs(t-hinge[1]));parts=[]
    hardware_z=(selected[:,2].min()+selected[:,2].max())/2
    indices=set(evidence_indices)
    for i,p in enumerate(projected):
        size=sizes[i];center=(p.min(0)+p.max(0))/2
        if min(size[1:])>.005 and max(size[1:])<.085 and .6<size[1]/size[2]<1.6 and size[0]<.10 and abs(center[2]-hardware_z)<.035 and abs(center[1]-free)<.55*width:
            indices.add(i)
    def pending(reason,**extra):return dict(status='pending_handle_geometry_review',reason=reason,internal_partition_analysis=extra)
    for i in sorted(indices):
        p=projected[i];fs=faces[i]
        for connected in face_components(p,fs):
            centroid=np.array([p[fs[j]].mean(0) for j in connected]);indices=np.unique(np.concatenate([fs[j] for j in connected]));cp=p[indices]
            groups=[connected]
            if cp[:,0].min()<hardware_mid-.01 and cp[:,0].max()>hardware_mid+.01:
                groups=[[j for j,c in zip(connected,centroid) if (c[0]>=hardware_mid)==side] for side in (False,True)]
            for g in groups:
                if not g:continue
                cp=p[np.unique(np.concatenate([fs[j] for j in g]))];lo=cp.min(0);hi=cp.max(0);size=hi-lo;center=(lo+hi)/2
                side=1 if center[0]>=hardware_mid else -1
                split_groups=[(g,None)]
                # A continuous lever/backplate mesh can still be separated at
                # its measured backing envelope, keeping every original face.
                if .12<size[2]<.40 and size[1]>.075 and size[0]>.025:
                    ends=cp[(cp[:,2]<lo[2]+.2*size[2])|(cp[:,2]>hi[2]-.2*size[2])]
                    outer=float(np.max(side*ends[:,0]));extension=float(np.max(side*cp[:,0])-outer)
                    if np.ptp(ends[:,0])<.6*size[0] and extension>.012:
                        moving=[j for j in g if side*projected[i][faces[i][j],0].mean()>outer+.0002]
                        moving_set=set(moving);fixed=[j for j in g if j not in moving_set]
                        if moving and fixed:split_groups=[(moving,None),(fixed,'door_panel')]
                for sub,forced in split_groups:
                    pc=p[np.unique(np.concatenate([fs[j] for j in sub]))];l=pc.min(0);h=pc.max(0)
                    parts.append(dict(mesh=i,face_ids=sub,points=pc,low=l,high=h,size=h-l,center=(l+h)/2,side=side,forced_body=forced))
    roots={};levers={};root_evidence={}
    for side in (-1,1):
        ps=[p for p in parts if p['side']==side];ls=[p for p in ps if p.get('forced_body')!='door_panel' and p['size'][1]>.06 and p['size'][1]>1.4*p['size'][2] and p['size'][2]<.12]
        if not ls:
            if not ps:continue
            return pending('internal_no_horizontal_lever_on_available_side',side=side)
        levers[side]=ls;candidates=[]
        # Measure root cross-sections directly; an axis need not be a separate Mesh.
        for part in ps:
            p=projected[part['mesh']];rawfs=[faces[part['mesh']][j] for j in part['face_ids']];fs=(np.concatenate([p[f] for f in rawfs]),np.concatenate([np.roll(p[f],-1,axis=0) for f in rawfs]));part['section_edges']=fs;lo,hi=part['low'],part['high'];size=part['size']
            if min(size[1:])>.008 and max(size[1:])<.085 and .65<size[1]/size[2]<1.5:
                candidates.append((part['center'][1:],2.,'compact_root_part'))
            if not any(part is l for l in ls):continue
            for n in np.linspace(lo[0]+.03*size[0],hi[0]-.03*size[0],19):
                sec=plane_section(p,fs,n)
                if len(sec)<4:continue
                span=np.ptp(sec,axis=0);center=(sec.min(0)+sec.max(0))/2
                if min(span)<.003 or max(span)>.085 or span[0]>.55*size[1] or not .45<span[0]/span[1]<2.2:continue
                root_end=lo[1] if abs(lo[1]-free)<abs(hi[1]-free) else hi[1]
                if abs(center[0]-root_end)>.38*size[1]:continue
                candidates.append((center,1.,'lever_root_section'))
        if not candidates:return pending('internal_root_sections_missing',side=side)
        # Select the cluster supported by the most independent cross-sections.
        best=max(candidates,key=lambda c:sum(w for q,w,_ in candidates if np.linalg.norm(q-c[0])<.006))
        cluster=[c for c in candidates if np.linalg.norm(c[0]-best[0])<.006];root=np.average([c[0] for c in cluster],axis=0,weights=[c[1] for c in cluster]);roots[side]=root
        root_evidence[str(side)]=dict(radial_center_m=root.tolist(),support=len(cluster),max_cluster_error_m=float(max(np.linalg.norm(c[0]-root) for c in cluster)),methods=sorted(set(c[2] for c in cluster)))
    if not roots:return pending('internal_no_horizontal_lever')
    active_sides=sorted(roots)
    error=float(np.linalg.norm(roots[1]-roots[-1])) if len(roots)==2 else 0.
    if error>.008:return pending('internal_opposed_roots_disagree',root_evidence=root_evidence,error_m=error)
    radial=np.mean(list(roots.values()),axis=0);directions=[float(np.mean([p['center'][1]-radial[0] for p in levers[s]])) for s in active_sides]
    if min(abs(d) for d in directions)<.012 or (len(directions)==2 and directions[0]*directions[1]<=0):return pending('internal_lever_downward_motion_ambiguous',lever_directions_m=directions)
    partitions={};fixed_count=0;moving_count=0;ownership=[]
    for part in parts:
        i=part['mesh'];side=part['side'];cp=part['points'];size=part['size'];center=part['center'];r=roots[side]
        long_lever=any(part is p for p in levers[side]);assignment=[];cut=None
        if long_lever:
            # A connected round escutcheon flares near the panel, then narrows
            # to the rotating neck. Measure that neck instead of rotating the base.
            if size[2]>.045:
                fs=part['section_edges'];n0,n1=sorted((side*(part['low'][0]-hardware_mid),side*(part['high'][0]-hardware_mid)))
                stations=[]
                for depth in np.linspace(max(.001,n0),n1,35)[1:-1]:
                    sec=plane_section(projected[i],fs,hardware_mid+side*depth)
                    if len(sec)<4:continue
                    near=sec[np.linalg.norm(sec-r,axis=1)<.055]
                    if len(near)<4:continue
                    radius=float(np.quantile(np.linalg.norm(near-r,axis=1),.9));stations.append((depth,radius))
                if stations:
                    peak=max(range(len(stations)),key=lambda k:stations[k][1]);maxrad=stations[peak][1]
                    for depth,radius in stations[peak+1:]:
                        if radius<.5*maxrad:cut=depth;break
                    if cut is None:
                        round_base=False
                        for depth,_ in stations:
                            sec=plane_section(projected[i],fs,hardware_mid+side*depth)
                            if len(sec)<4:continue
                            span=np.ptp(sec,axis=0);c=(sec.min(0)+sec.max(0))/2
                            if min(span)>.035 and .75<span[0]/span[1]<1.33 and np.linalg.norm(c-r)<.012:round_base=True
                        separate_backing=any(p is not part and p['side']==side and p['size'][2]>.09 and p['size'][1]<.13 and p['size'][0]<.04 and abs(p['center'][1]-r[0])<.04 for p in parts)
                        if round_base or not separate_backing:return pending('internal_connected_base_neck_not_resolved',side=side,stations=stations)
                        # Curved lever silhouette alone is not a mounting cap;
                        # its independent, measured backplate stays stationary.

            for j in part['face_ids']:
                points=projected[i][faces[i][j]];centerface=points.mean(0);fixed=cut is not None and side*(centerface[0]-hardware_mid)<cut
                assignment.append((j,'door_panel' if fixed else 'door_handle'))
        else:
            radial_size=max(size[1:]);shaft=(size[0]>.5*radial_size and .6<size[1]/max(size[2],1e-9)<1.6 and np.linalg.norm(center[1:]-r)<.008)
            tiny=max(size[1:])<.01
            # Tiny embossed pieces belong to the nearest measured large part.
            nearlever=min((np.linalg.norm(center-p['center']) for p in levers[side]),default=1.)
            fixedparts=[p for p in parts if p['side']==side and p['size'][0]<.5*max(p['size'][1:]) and p['size'][1]<.13 and p['size'][2]<.40 and p is not part]
            nearfixed=min((np.linalg.norm(center-p['center']) for p in fixedparts),default=1.)
            active=part.get('forced_body')!='door_panel' and (shaft or (tiny and nearlever<nearfixed))
            assignment=[(j,'door_handle' if active else 'door_panel') for j in part['face_ids']]
        for name in ('door_handle','door_panel'):
            ids=[j for j,b in assignment if b==name]
            if ids:partitions.setdefault(i,[]).append(dict(face_indices=ids,body=name,side=side))
        fixed_count+=sum(b=='door_panel' for _,b in assignment);moving_count+=sum(b=='door_handle' for _,b in assignment)
        ownership.append(dict(mesh_index=i,side=side,component_size_m=size.tolist(),connected_base_cut_depth_m=cut))
    axis=basis[0]*(-1 if sum(directions)>0 else 1);pivot=np.r_[mid,radial]@basis
    return dict(status='geometry_binding_proposal',handle_mesh_indices=sorted(i for i,ps in partitions.items() if any(p['body']=='door_handle' for p in ps)),handle_face_partitions={str(i):ps for i,ps in partitions.items()},handle_pivot_world_m=pivot.tolist(),handle_axis_world=axis.tolist(),normal_xy=basis[0,:2].tolist(),shaft_coaxial_error_m=error,axis_evidence='native_component_and_lever_root_sections',internal_root_evidence=root_evidence,internal_ownership=ownership,fixed_faces=fixed_count,rotating_faces=moving_count,downward_lever_offsets_m=directions,geometry_surface_unchanged=True,mesh_face_ownership_partitioned=True,available_handle_sides=active_sides,has_bilateral_handles=len(active_sides)==2,physical_validation_complete=False)
