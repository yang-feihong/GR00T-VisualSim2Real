"""NVRTC-built CUDA kernels, launched on PyTorch's current stream.

Only immutable robot/configuration data is read on the host at initialization.
No runtime state, solver result, status or trajectory is copied to the CPU.
"""

import ctypes
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import torch


class PresetCUDA:
    def __init__(self, device):
        import warp as wp
        try:
            from warp._src.build import build_cuda
        except ModuleNotFoundError as error:
            if error.name not in ('warp._src', 'warp._src.build'):
                raise
            # Isaac Sim bundles Warp 1.8, before build moved under _src.
            from warp.build import build_cuda

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('Collection preset planning requires CUDA')
        # Materialize PyTorch's primary context before Warp's NVRTC setup.
        torch.empty(0, device=self.device)
        wp.init()
        folder = Path(__file__).resolve().parent
        data = json.loads((folder / 'geometry.json').read_text())
        spheres, boxes, grid = (len(data[k]) for k in ('radii', 'body', 'grid'))
        if not (spheres > 0 and boxes > 0 and 0 < grid <= 182):
            raise ValueError('Invalid exported preset geometry dimensions')
        if any(len(data[k]) != spheres for k in ('local_const', 'local_cos', 'local_sin', 'depths')):
            raise ValueError('Inconsistent exported preset sphere geometry')
        # Specialize immutable geometry dimensions alongside the kernel source;
        # changing the authored robot asset also changes the compilation cache key.
        source = (f'#define GEOMETRY_SPHERES {spheres}\n'
                  f'#define GEOMETRY_BOXES {boxes}\n'
                  f'#define GEOMETRY_GRID {grid}\n'
                  + (folder / 'planner.cu').read_text())
        for name in ('blas.cuh', 'lbfgsb.cuh'):
            source = source.replace('#include "'+name+'"', (folder / name).read_text())
        major, minor = torch.cuda.get_device_capability(self.device)
        arch = major * 10 + minor
        identity = hashlib.sha256((source+str(arch)+wp.__version__).encode()).hexdigest()[:24]
        cache = Path(tempfile.gettempdir()) / 'gr00t_preset_cuda' / identity
        cache.mkdir(parents=True, exist_ok=True)
        binary = cache / 'planner.cubin'
        if not binary.exists():
            # Compile once, outside planning. Staging prevents partially written
            # binaries if two collection ranks initialize concurrently.
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                cu = Path(staging) / 'planner.cu'
                cu.write_text(source)
                output = Path(staging) / 'planner.cubin'
                build_cuda(str(cu), arch, str(output), fast_math=False, fuse_fp=False)
                output.replace(binary)
        self.driver = ctypes.CDLL('libcuda.so.1')
        self.driver.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.driver.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.driver.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint]*7 + [ctypes.c_void_p]*3
        self.driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.module = ctypes.c_void_p()
        self._check(self.driver.cuModuleLoad(ctypes.byref(self.module), str(binary).encode()))
        self.kernels = {}
        for name in ('preset_plan', 'preset_sample'):
            function = ctypes.c_void_p()
            self._check(self.driver.cuModuleGetFunction(ctypes.byref(function), self.module, name.encode()))
            self.kernels[name] = function
        clock = ctypes.c_int()
        self._check(self.driver.cuDeviceGetAttribute(ctypes.byref(clock), 13, self.device.index))
        self.clock_khz = float(clock.value)
        names = ('origins','axes','local_const','local_cos','local_sin','depths','radii',
                 'body','lower','upper','random_seeds')
        self.geometry = [torch.tensor(data[name], device=self.device,
                                     dtype=torch.int32 if name=='depths' else torch.float64).contiguous()
                         for name in names]
        self.geometry += [torch.tensor(b, device=self.device, dtype=torch.float64).contiguous()
                          for b in data['rate_basis']]
        self.geometry += [torch.tensor(data['grid'], device=self.device, dtype=torch.float64)]
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(self.device))

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError(f'Preset CUDA driver error {status}')

    def launch(self, name, blocks, threads, args):
        if not blocks:
            return
        packed = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args]
        pointers = (ctypes.c_void_p * len(packed))(*[ctypes.addressof(a) for a in packed])
        stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            self._check(self.driver.cuLaunchKernel(self.kernels[name], blocks, 1, 1, threads, 1, 1, 0,
                                                  ctypes.c_void_p(stream.cuda_stream), pointers, None))

    def plan(self, start, goal, gripper, dt, capacity):
        torch.cuda.current_stream(self.device).wait_event(self.ready)
        count = len(start)
        controls = start.new_empty(count,11,6)
        reports = start.new_zeros(count,12)
        status = torch.empty(count, device=self.device, dtype=torch.int32)
        workspace = start.new_empty(count,8192)
        self.launch('preset_plan', count, 128,
                    [start,goal,gripper,*self.geometry,workspace,controls,reports,status,
                     ctypes.c_double(self.clock_khz)])
        commands = start.new_empty(count,capacity,6)
        lengths = torch.empty(count, device=self.device, dtype=torch.int32)
        valid = torch.empty(count, device=self.device, dtype=torch.bool)
        overflow = torch.empty_like(valid)
        self.launch('preset_sample', (count*capacity+127)//128, 128,
                    [controls,reports,status,ctypes.c_double(dt),ctypes.c_int(capacity),
                     ctypes.c_int(count),commands,lengths,valid,overflow])
        # Driver launches use the caller's stream; the allocator must retain
        # scratch/input allocations until that stream has consumed them.
        for value in (workspace,start,goal,gripper):
            value.record_stream(torch.cuda.current_stream(self.device))
        return commands,lengths.long(),valid,overflow,status,reports,controls


@lru_cache(maxsize=8)
def preset_cuda(device):
    with torch.cuda.device(device):
        return PresetCUDA(device)
