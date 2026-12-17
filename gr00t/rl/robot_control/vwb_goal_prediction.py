"""Private, fixed-shape position transform; never touches the lower's JIT cache.

The model uses the SDK helper only for its position output. Sphere/RPY/pitch
affect an unused quaternion output, so private workspaces set them to zero.
The complete original helper body is copied, warmed and captured to preserve
the SDK's optimized position arithmetic without active-phase JIT compilation.
"""
from typing import Tuple
import time
import torch

MAX_CAPACITY=8192

def _private_goal_pose_impl(
    goal_ref_quat: torch.Tensor,
    goal_ref_origin: torch.Tensor,
    goal_center_offset: torch.Tensor,
    curr_ee_goal_cart: torch.Tensor,
    curr_ee_goal_sphere: torch.Tensor,
    ee_goal_orn_delta_rpy: torch.Tensor,
    arm_induced_pitch: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    goal_local = goal_center_offset + curr_ee_goal_cart

    qw = goal_ref_quat[:, 0]
    qx = goal_ref_quat[:, 1]
    qy = goal_ref_quat[:, 2]
    qz = goal_ref_quat[:, 3]
    vx = goal_local[:, 0]
    vy = goal_local[:, 1]
    vz = goal_local[:, 2]

    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    goal_world_x = goal_ref_origin[:, 0] + vx + qw * tx + qy * tz - qz * ty
    goal_world_y = goal_ref_origin[:, 1] + vy + qw * ty + qz * tx - qx * tz
    goal_world_z = goal_ref_origin[:, 2] + vz + qw * tz + qx * ty - qy * tx
    goal_world = torch.stack((goal_world_x, goal_world_y, goal_world_z), dim=-1)

    roll = ee_goal_orn_delta_rpy[:, 0] - 1.5707963267948966
    pitch = -curr_ee_goal_sphere[:, 1] + arm_induced_pitch + ee_goal_orn_delta_rpy[:, 1]
    yaw = ee_goal_orn_delta_rpy[:, 2] + curr_ee_goal_sphere[:, 2]
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    lw = cr * cp * cy + sr * sp * sy
    lx = sr * cp * cy - cr * sp * sy
    ly = cr * sp * cy + sr * cp * sy
    lz = cr * cp * sy - sr * sp * cy

    goal_quat = torch.stack(
        (
            qw * lw - qx * lx - qy * ly - qz * lz,
            qw * lx + qx * lw + qy * lz - qz * ly,
            qw * ly - qx * lz + qy * lw + qz * lx,
            qw * lz + qx * ly - qy * lx + qz * lw,
        ),
        dim=-1,
    )
    return goal_world, goal_quat

def make_goal_backend():
    scripted=torch.jit.script(_private_goal_pose_impl)
    class Workspace:
        def __init__(self,capacity,device):
            self.q=torch.zeros(capacity,4,device=device);self.q[:,0]=1
            self.o=torch.zeros(capacity,3,device=device);self.center=torch.zeros_like(self.o)
            self.local=torch.zeros_like(self.o);self.zero=torch.zeros_like(self.o)
            stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(6):scripted(self.q,self.o,self.center,self.local,self.zero,self.zero,0.)
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.position,_=scripted(self.q,self.o,self.center,self.local,self.zero,self.zero,0.)
        def evaluate(self,q,o,center,local):
            n=len(local)
            self.q[:n].copy_(q);self.o[:n].copy_(o);self.center[:n].copy_(center);self.local[:n].copy_(local)
            self.graph.replay();return self.position[:n].clone()
    class Backend:
        def __init__(self):self.cache={};self.cold_captures=[]
        def workspace(self,n,device):
            capacity=1<<(n-1).bit_length();key=(capacity,str(device))
            if key not in self.cache:
                start=time.perf_counter();self.cache[key]=Workspace(capacity,device);torch.cuda.synchronize(device)
                self.cold_captures.append(dict(capacity=capacity,elapsed_ms=(time.perf_counter()-start)*1000))
            return self.cache[key]
        def __call__(self,q,o,center,local,*unused):
            if q.dtype!=torch.float32 or local.dtype!=torch.float32 or local.device.type!='cuda':
                raise ValueError('Position predictor requires the original float32 CUDA boundary')
            parts=[]
            for begin in range(0,len(local),MAX_CAPACITY):
                end=min(begin+MAX_CAPACITY,len(local));w=self.workspace(end-begin,local.device)
                parts.append(w.evaluate(q[begin:end],o[begin:end],center[begin:end],local[begin:end]))
            return torch.cat(parts),None
    return Backend()
