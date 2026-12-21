"""Bounded SE(2) body-route proposals on the existing passive map.

This map only initializes one seed in the single joint solve. Original full
geometry, inherited-contact history and arm/EE certification remain authoritative.
"""
import heapq
import math
import time
import cv2
import numpy as np
import torch

HEADINGS = 24
MAX_EXPANSIONS = 12000


def _configuration_map(request,row,proxy):
    fields=proxy.fields[:,0].detach().cpu().numpy()
    corners=request.checker.corners[row].detach().cpu().numpy().copy()
    corners[...,2]+=float(request.state['root_states'][row,2])
    low=proxy.low.detach().cpu().numpy();cell=proxy.cell
    yaw0=float(request.start[row,2]);angles=yaw0+np.arange(HEADINGS)*2*math.pi/HEADINGS
    free=np.ones((HEADINGS,*fields.shape[1:]),dtype=bool)
    for k,angle in enumerate(angles):
        c,s=math.cos(angle),math.sin(angle)
        xy=corners[...,:2]@np.array([[c,s],[-s,c]])
        for band,(z0,z1) in enumerate(proxy.bands):
            # Ground support is not a horizontal navigation obstacle. Full
            # certification still clips/checks the original floor and feet.
            if band==0:continue
            active=(corners[...,2].max(1)>=z0)&(corners[...,2].min(1)<=z1)
            if not active.any():continue
            points=xy[active];radius=np.ceil(np.abs(points).max((0,1))/cell).astype(int)+1
            kernel=np.zeros((2*radius[1]+1,2*radius[0]+1),dtype=np.uint8)
            for box in points:
                poly=np.rint(box/cell+radius).astype(np.int32)
                cv2.fillConvexPoly(kernel,cv2.convexHull(poly).reshape(-1,2),1)
            # 5cm body margin plus half a map-cell diagonal for rasterization.
            occupied=(fields[band]<.05+cell/math.sqrt(2)).astype(np.uint8)
            blocked=cv2.dilate(occupied,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=1)
            free[k]&=~blocked.astype(bool)
    return free,low,cell,yaw0


def _route(free,low,cell,yaw0,start,goal,count,*,initial_contact=False):
    h,w=free.shape[1:];step=2*math.pi/HEADINGS
    def index(p):return (int(round((p[2]-yaw0)/step))%HEADINGS,
                         int(round((p[1]-low[1])/cell)),int(round((p[0]-low[0])/cell)))
    first,last=index(start),index(goal)
    def valid(v):
        inside=0<=v[1]<h and 0<=v[2]<w
        # A contacting start may propose a short translation without yaw.
        # This is not a contact exemption: the unchanged timed, pair-specific
        # full-geometry departure certificate must still approve that prefix.
        inherited=(initial_contact and v[0]==first[0]
                   and math.hypot(v[1]-first[1],v[2]-first[2])*cell<=.25)
        return inside and (free[v] or inherited)
    # A blocked proxy endpoint cannot prove infeasibility; preserve old seeds.
    if not valid(first) or not (0<=last[1]<h and 0<=last[2]<w and free[last]):return None,0
    if first==last:
        end=goal.copy()
        end[2]=start[2]+math.atan2(math.sin(goal[2]-start[2]),math.cos(goal[2]-start[2]))
        return np.linspace(start,end,count),1
    def heuristic(v):
        angle=min((v[0]-last[0])%HEADINGS,(last[0]-v[0])%HEADINGS)*step
        return max(math.hypot(v[1]-last[1],v[2]-last[2])*cell/.25,angle/.4)
    neighbors=[(0,dy,dx,math.hypot(dx,dy)*cell/.25)for dy in(-1,0,1)for dx in(-1,0,1)if dx or dy]
    neighbors += [(1,0,0,step/.4),(-1,0,0,step/.4)]
    queue=[(heuristic(first),0.,first)];dist={first:0.};parent={};expanded=0
    while queue and expanded<MAX_EXPANSIONS:
        _,cost,v=heapq.heappop(queue)
        if cost>dist[v]+1e-9:continue
        expanded+=1
        if v==last:break
        for da,dy,dx,weight in neighbors:
            n=((v[0]+da)%HEADINGS,v[1]+dy,v[2]+dx)
            if not valid(n):continue
            if dx and dy and (not valid((v[0],v[1]+dy,v[2])) or not valid((v[0],v[1],v[2]+dx))):continue
            new=cost+weight
            if new+1e-9<dist.get(n,float('inf')):
                dist[n]=new;parent[n]=v;heapq.heappush(queue,(new+heuristic(n),new,n))
    else:return None,expanded
    nodes=[last]
    while nodes[-1]!=first:nodes.append(parent[nodes[-1]])
    nodes.reverse()
    points=np.array([[low[0]+x*cell,low[1]+y*cell,yaw0+a*step]for a,y,x in nodes])
    points[:,2]=start[2]+np.unwrap(points[:,2]-start[2]);points[0]=start
    end=goal.copy();end[2]=points[-1,2]+math.atan2(math.sin(goal[2]-points[-1,2]),math.cos(goal[2]-points[-1,2]));points[-1]=end
    # Keep changes of translation/rotation direction before retiming to the
    # optimizer's fixed control-point count.
    d=np.diff(points,axis=0)
    direction=d/np.linalg.norm(d,axis=1,keepdims=True).clip(1e-12)
    keep=np.r_[True,np.linalg.norm(np.diff(direction,axis=0),axis=1)>1e-5,True]
    vertices=points[keep]
    if len(vertices)<=count:
        d=np.diff(vertices,axis=0);duration=np.maximum(np.linalg.norm(d[:,:2],axis=1)/.25,abs(d[:,2])/.4)
        allocation=np.ones(len(d),dtype=int)
        for _ in range(count-1-len(d)):allocation[np.argmax(duration/allocation)]+=1
        route=np.concatenate([np.linspace(a,b,int(n)+1)[:-1]for a,b,n in zip(vertices[:-1],vertices[1:],allocation)]+[vertices[-1:]])
    else:
        duration=np.maximum(np.linalg.norm(d[:,:2],axis=1)/.25,abs(d[:,2])/.4)
        clock=np.r_[0,np.cumsum(duration)];ticks=np.linspace(0,clock[-1],count)
        route=np.stack([np.interp(ticks,clock,points[:,axis])for axis in range(3)],axis=1)
    return route,expanded


def route_seeds(request,active,shaped,start,goals,*,available=None):
    """Replace one existing slot; never add hypotheses or a second optimizer."""
    begin=time.perf_counter();found=[];work=[]
    for local,row in enumerate(active.detach().cpu().tolist()):
        proxy=request.planning_maps[row];free,low,cell,yaw0=_configuration_map(request,row,proxy)
        origin=start[local].detach().cpu().numpy().astype(float)
        # Proxy coordinates and the optimizer share the same start XY anchor.
        for goal_index,goal in enumerate(goals[local].detach().cpu().numpy().astype(float)):
            if available is not None and not bool(available[local,goal_index]):
                found.append(False);work.append(0);continue
            route,expanded=_route(free,low,cell,yaw0,origin,goal,shaped.shape[-2],initial_contact=bool(request.initial_body_contact[row]));work.append(expanded)
            ok=route is not None;found.append(ok)
            if ok:
                slot=4 if bool(request.initial_body_contact[row]) else 2
                shaped[local,goal_index,slot]=torch.as_tensor(route,device=shaped.device,dtype=shaped.dtype)
    request.route_seed_report=dict(found=found,expanded=work,seconds=time.perf_counter()-begin,
                                   headings=HEADINGS,expansion_limit=MAX_EXPANSIONS)
    return shaped
