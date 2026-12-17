"""Private VWB prediction backend: capture original eager iteration without arithmetic fusion.

The actual lower is never patched. Host active-set termination is unchanged;
only each pure tensor iteration is replayed as a CUDA Graph. Padded rows start
solved and cannot add active iterations. Large requests use the original eager
function. Cache construction is initialization cost, not real-time execution.
"""
import ast,copy,inspect,textwrap,time
from collections import OrderedDict
import torch
from legged_gym.utils.constrained_ik import batched_constrained_dls_delta as original_delta

MAX_CAPACITY=8192
MAX_CACHED=8

class Workspace:
    def __init__(self,capacity,device,dtype,damping):
        self.capacity=capacity;self.damping=float(damping)
        self.J=torch.eye(6,device=device,dtype=dtype).expand(capacity,-1,-1).clone()
        self.e=torch.zeros(capacity,6,device=device,dtype=dtype);self.q=torch.zeros_like(self.e)
        self.lo=torch.full_like(self.e,-1);self.hi=torch.ones_like(self.e)
        self.delta=torch.zeros_like(self.e);self.free=torch.ones_like(self.e,dtype=torch.bool)
        self.solved=torch.zeros(capacity,device=device,dtype=torch.bool);self.eye=torch.eye(6,device=device,dtype=dtype)
        stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):self._iteration()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):self._iteration()
    def evaluate(self,J,e,q,limits,margin):
        n=len(q)
        self.J[:n].copy_(J);self.e[:n].copy_(e);self.q[:n].copy_(q)
        self.lo[:n].copy_(limits[...,0]+margin-q)
        self.hi[:n].copy_(limits[...,1]-margin-q)
        self.delta.zero_();self.free.zero_();self.solved.fill_(True)
        self.free[:n].fill_(True);self.solved[:n].fill_(False)
        for _ in range(7):
            if not bool((~self.solved).any()):break
            self.graph.replay()
        return self.delta[:n].clone()

# Reuse the original loop AST unchanged, except for its host early-exit test
# (performed above before every graph replay). The original SPD helper remains
# eager, so each multiply/add retains the original separate kernel arithmetic.
tree=ast.parse(textwrap.dedent(inspect.getsource(original_delta)))
loop=next(n for n in tree.body[0].body if isinstance(n,ast.For))
assert isinstance(loop.body[1],ast.If)
header=ast.parse('''def _iteration(self):
    jacobian=self.J
    pose_error=self.e
    joint_position=self.q
    lower_delta=self.lo
    upper_delta=self.hi
    delta=self.delta
    free=self.free
    solved=self.solved
    eye=self.eye
    damping=self.damping
    joint_count=6
    batch_size=self.capacity
''').body[0]
header.body += copy.deepcopy([loop.body[0],*loop.body[2:]])
header.body += ast.parse('self.delta.copy_(delta)\nself.free.copy_(free)\nself.solved.copy_(solved)').body
module=ast.fix_missing_locations(ast.Module(body=[header],type_ignores=[]))
namespace=dict(original_delta.__globals__)
exec(compile(module,'<original_eager_iteration_cuda_graph>','exec'),namespace)
Workspace._iteration=namespace['_iteration']

class GraphBackend:
    def __init__(self):self.cache=OrderedDict();self.cold_captures=[]
    def workspace(self,n,device,dtype,damping):
        capacity=1<<(n-1).bit_length();key=(capacity,str(device),dtype,float(damping))
        if key not in self.cache:
            started=time.perf_counter();self.cache[key]=Workspace(capacity,device,dtype,damping)
            torch.cuda.synchronize(device)
            self.cold_captures.append(dict(capacity=capacity,elapsed_ms=(time.perf_counter()-started)*1000))
            while len(self.cache)>MAX_CACHED:self.cache.popitem(last=False)
        self.cache.move_to_end(key);return self.cache[key]
    def __call__(self,jacobian,pose_error,joint_position,joint_limits,damping,joint_limit_margin=1e-3):
        n=len(joint_position)
        if not n or n>MAX_CAPACITY or jacobian.device.type!='cuda' or jacobian.shape[1:]!=(6,6):
            return original_delta(jacobian,pose_error,joint_position,joint_limits,damping,joint_limit_margin)
        if pose_error.shape!=(n,6) or joint_position.shape!=(n,6) or joint_limits.shape not in ((6,2),(n,6,2)):
            raise ValueError('Original DLS shape contract violated')
        work=self.workspace(n,jacobian.device,jacobian.dtype,damping)
        return work.evaluate(jacobian,pose_error,joint_position,joint_limits,joint_limit_margin)

backend=GraphBackend()
batched_constrained_dls_delta=backend
