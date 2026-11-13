"""Batched zero-width segment queries against an immutable occupancy grid."""
import torch
import warp as wp


@wp.func
def _hits_cell(a: wp.vec2d, b: wp.vec2d, x: int, y: int):
    enter = wp.float64(0.0)
    leave = wp.float64(1.0)
    for axis in range(2):
        lo = wp.float64(x)-wp.float64(0.5)
        if axis == 1:
            lo = wp.float64(y)-wp.float64(0.5)
        hi = lo+wp.float64(1.0)
        delta = b[axis]-a[axis]
        if wp.abs(delta) < wp.float64(1.0e-12):
            if a[axis] < lo or a[axis] > hi:
                leave = -wp.float64(1.0)
        else:
            first = (lo-a[axis])/delta
            last = (hi-a[axis])/delta
            enter = wp.max(enter, wp.min(first,last))
            leave = wp.min(leave, wp.max(first,last))
    return enter <= leave+wp.float64(1.0e-12)


@wp.kernel
def _segments_clear(image: wp.array2d(dtype=wp.uint8),
                    starts: wp.array(dtype=wp.vec2d), ends: wp.array(dtype=wp.vec2d),
                    low_x: wp.float64, low_y: wp.float64, resolution: wp.float64,
                    result: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a = wp.vec2d((starts[i][0]-low_x)/resolution,(starts[i][1]-low_y)/resolution)
    b = wp.vec2d((ends[i][0]-low_x)/resolution,(ends[i][1]-low_y)/resolution)
    x = int(wp.floor(a[0]+wp.float64(0.5))); y = int(wp.floor(a[1]+wp.float64(0.5)))
    ex = int(wp.floor(b[0]+wp.float64(0.5))); ey = int(wp.floor(b[1]+wp.float64(0.5)))
    lx = wp.min(x,ex); hx = wp.max(x,ex)
    ly = wp.min(y,ey); hy = wp.max(y,ey)
    if lx < 0 or ly < 0 or hx >= image.shape[1] or hy >= image.shape[0]:
        return
    delta = b-a
    # Exactly parallel and nearly zero axes retain the reference slab rule.
    if wp.abs(delta[0]) < wp.float64(1.0e-12) or wp.abs(delta[1]) < wp.float64(1.0e-12):
        for cy in range(ly,hy+1):
            for cx in range(lx,hx+1):
                if image[cy,cx] != wp.uint8(0) and _hits_cell(a,b,cx,cy):
                    return
        result[i] = 1
        return
    sx = int(1); sy = int(1)
    if delta[0] < wp.float64(0.0): sx = -1
    if delta[1] < wp.float64(0.0): sy = -1
    tx = (wp.float64(x)+wp.float64(sx)*wp.float64(0.5)-a[0])/delta[0]
    ty = (wp.float64(y)+wp.float64(sy)*wp.float64(0.5)-a[1])/delta[1]
    dx = wp.float64(1.0)/wp.abs(delta[0]); dy = wp.float64(1.0)/wp.abs(delta[1])
    for step in range(image.shape[0]+image.shape[1]+2):
        if image[y,x] != wp.uint8(0):
            return
        if x == ex and y == ey:
            result[i] = 1
            return
        next_x = tx
        next_y = ty
        if x == ex: next_x = wp.float64(1.0e30)
        if y == ey: next_y = wp.float64(1.0e30)
        if wp.abs(next_x-next_y) <= wp.float64(1.0e-12):
            # Corner contact includes both adjacent cells, without a radius.
            if image[y,x+sx] != wp.uint8(0) or image[y+sy,x] != wp.uint8(0):
                return
            x += sx; y += sy; tx += dx; ty += dy
        elif next_x < next_y:
            x += sx; tx += dx
        else:
            y += sy; ty += dy


class GridSegmentQuery:
    def __init__(self, occupied, lower, resolution, device):
        wp.init()
        self.device = torch.device(device)
        self.image = torch.as_tensor(occupied,device=self.device,dtype=torch.uint8).contiguous()
        self.lower = tuple(float(v) for v in lower)
        self.resolution = float(resolution)
        if self.resolution <= 0 or self.image.ndim != 2:
            raise ValueError('Expected a 2D occupancy grid with positive resolution')

    def clear(self, starts, ends):
        starts = torch.as_tensor(starts,device=self.device,dtype=torch.float64).reshape(-1,2).contiguous()
        ends = torch.as_tensor(ends,device=self.device,dtype=torch.float64).expand_as(starts).contiguous()
        result = torch.zeros(len(starts),device=self.device,dtype=torch.int32)
        kwargs = {}
        if self.device.type == 'cuda':
            kwargs['stream'] = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        if len(starts):
            wp.launch(_segments_clear,dim=len(starts),inputs=[wp.from_torch(self.image),
                wp.from_torch(starts,dtype=wp.vec2d),wp.from_torch(ends,dtype=wp.vec2d),
                *self.lower,self.resolution,wp.from_torch(result)],device=str(self.device),**kwargs)
        return result.bool()
