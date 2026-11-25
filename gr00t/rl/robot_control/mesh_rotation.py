"""Fused original FP64 quaternion arithmetic for large collision vertex arrays.

Keep torch.cross's CUDA fused products, but retain the separate roundings of
its surrounding tensor operations. Small, CPU, autograd and other shapes keep
the shared Torch implementation. Collision predicates and geometry are callers.
"""
import torch
import warp as wp
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate as _torch_rotate
_initialized = False
@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __dmul_rn(a,b);
#else
return a*b;
#endif
""")
def mul_rn(a:wp.float64,b:wp.float64)->wp.float64:
 return a*b
@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __dadd_rn(a,b);
#else
return a+b;
#endif
""")
def add_rn(a:wp.float64,b:wp.float64)->wp.float64:
 return a+b
@wp.kernel
def rotate64(q:wp.array3d(dtype=wp.vec4d),v:wp.array3d(dtype=wp.vec3d),out:wp.array3d(dtype=wp.vec3d)):
 i,j,k=wp.tid();a=q[wp.min(i,q.shape[0]-1),wp.min(j,q.shape[1]-1),wp.min(k,q.shape[2]-1)];p=v[i,j,k]
 xyz=wp.vec3d(a[1],a[2],a[3]);uv=wp.cross(xyz,p)
 cross=wp.cross(xyz,uv)
 out[i,j,k]=wp.vec3d(add_rn(p[0],mul_rn(wp.float64(2.0),add_rn(mul_rn(a[0],uv[0]),cross[0]))),add_rn(p[1],mul_rn(wp.float64(2.0),add_rn(mul_rn(a[0],uv[1]),cross[1]))),add_rn(p[2],mul_rn(wp.float64(2.0),add_rn(mul_rn(a[0],uv[2]),cross[2]))))
wp.set_module_options(dict(fuse_fp=True,fast_math=False,enable_backward=False))
def _fused(q,v):
 global _initialized
 if not _initialized:
  wp.init()
  _initialized = True
 out=torch.empty(v.shape,device=v.device,dtype=v.dtype);stream=wp.stream_from_torch(torch.cuda.current_stream(v.device))
 wp.launch(rotate64,dim=tuple(v.shape[:-1]),inputs=[wp.from_torch(q.contiguous(),dtype=wp.vec4d),wp.from_torch(v.contiguous(),dtype=wp.vec3d),wp.from_torch(out,dtype=wp.vec3d)],device=str(v.device),stream=stream)
 return out


def quat_rotate(q, v):
    """Preserve the original tensor API and arithmetic in collision queries."""
    if (v.is_cuda and q.device == v.device
            and v.dtype == torch.float64 and q.dtype == torch.float64
            and not v.requires_grad and not q.requires_grad
            and v.ndim == 4 and q.ndim == 4
            and v.numel() >= 3 * (1 << 18)
            and all(a in (1, b) for a, b in zip(q.shape[:-1], v.shape[:-1]))):
        return _fused(q, v)
    return _torch_rotate(q, v)
