"""Prepare headless NVIDIA dispatch and verify RTX before launching Kit."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


EGL_VENDOR_DIRS = ('/etc/glvnd/egl_vendor.d', '/usr/share/glvnd/egl_vendor.d')
VULKAN_ICD_DIRS = ('/etc/vulkan/icd.d', '/usr/share/vulkan/icd.d')
RTX_EXTENSIONS = {'VK_KHR_acceleration_structure', 'VK_KHR_ray_tracing_pipeline'}


def configure_graphics_environment(cache_dir):
    """Supply missing NVIDIA vendor discovery without replacing explicit choices."""
    if not any(key in os.environ for key in (
            '__EGL_VENDOR_LIBRARY_FILENAMES', '__EGL_VENDOR_LIBRARY_DIRS')):
        vendors = [p for directory in EGL_VENDOR_DIRS
                   for p in Path(directory).glob('*nvidia*.json')]
        if not vendors:
            # Some SDK images contain the injected libraries but omit GLVND's
            # vendor JSON. GLX's headless Vulkan path also needs this EGL lookup.
            C.CDLL('libEGL_nvidia.so.0')
            path = Path(cache_dir)/'nvidia_egl_vendor.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f'.{os.getpid()}.pending')
            temporary.write_text(json.dumps(dict(file_format_version='1.0.0',
                ICD=dict(library_path='libEGL_nvidia.so.0')))+'\n')
            temporary.replace(path)
            os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(path)
    if not any(key in os.environ for key in ('VK_DRIVER_FILES', 'VK_ICD_FILENAMES')):
        drivers = [p for directory in VULKAN_ICD_DIRS
                   for p in Path(directory).glob('*nvidia*.json')]
        if drivers:
            os.environ['VK_DRIVER_FILES'] = os.pathsep.join(map(str, drivers))


def probe_vulkan():
    """Run in a short-lived process so Kit retains its own loader lifetime."""
    # RTX alone can work while missing NGX silently disables DLSS/RR denoising.
    # The shared camera profile requires both, including in online collection.
    C.CDLL('libnvidia-ngx.so.1')
    class App(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p),
                    ('name', C.c_char_p), ('version', C.c_uint32),
                    ('engine', C.c_char_p), ('engineVersion', C.c_uint32),
                    ('apiVersion', C.c_uint32)]

    class Info(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p), ('flags', C.c_uint32),
                    ('app', C.POINTER(App)), ('layerCount', C.c_uint32),
                    ('layers', C.c_void_p), ('extensionCount', C.c_uint32),
                    ('extensions', C.c_void_p)]

    class Extension(C.Structure):
        _fields_ = [('name', C.c_char*256), ('version', C.c_uint32)]

    vk = C.CDLL('libvulkan.so.1')
    vk.vkCreateInstance.argtypes = [C.POINTER(Info), C.c_void_p, C.POINTER(C.c_void_p)]
    vk.vkCreateInstance.restype = C.c_int32
    vk.vkDestroyInstance.argtypes = [C.c_void_p, C.c_void_p]
    vk.vkDestroyInstance.restype = None
    vk.vkEnumeratePhysicalDevices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]
    vk.vkEnumeratePhysicalDevices.restype = C.c_int32
    vk.vkGetPhysicalDeviceProperties.argtypes = [C.c_void_p, C.c_void_p]
    vk.vkGetPhysicalDeviceProperties.restype = None
    vk.vkEnumerateDeviceExtensionProperties.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_void_p]
    vk.vkEnumerateDeviceExtensionProperties.restype = C.c_int32

    def check(code, operation):
        if code != 0:
            raise RuntimeError(f'{operation} failed with VkResult {code}')

    app = App(0, None, b'collection-graphics-preflight', 1, b'none', 1, (1 << 22)|(2 << 12))
    info = Info(1, None, 0, C.pointer(app), 0, None, 0, None)
    instance = C.c_void_p()
    check(vk.vkCreateInstance(C.byref(info), None, C.byref(instance)), 'vkCreateInstance')
    try:
        count = C.c_uint32()
        check(vk.vkEnumeratePhysicalDevices(instance, C.byref(count), None), 'device count')
        devices = (C.c_void_p*count.value)()
        check(vk.vkEnumeratePhysicalDevices(instance, C.byref(count), devices), 'device enumeration')
        result = []
        for device in devices:
            properties = C.create_string_buffer(4096)
            vk.vkGetPhysicalDeviceProperties(device, properties)
            header = C.cast(properties, C.POINTER(C.c_uint32))
            n = C.c_uint32()
            check(vk.vkEnumerateDeviceExtensionProperties(device, None, C.byref(n), None), 'extension count')
            extensions = (Extension*n.value)()
            check(vk.vkEnumerateDeviceExtensionProperties(device, None, C.byref(n), extensions), 'extension enumeration')
            names = {e.name.decode() for e in extensions}
            result.append(dict(name=properties.raw[20:276].split(b'\0')[0].decode(),
                vendor_id=header[2], ray_tracing=RTX_EXTENSIONS <= names))
        return result
    finally:
        vk.vkDestroyInstance(instance, None)


def prepare_graphics_runtime(*, needs_cameras):
    if not needs_cameras or not sys.platform.startswith('linux'):
        return
    try:
        configure_graphics_environment(Path(os.environ.get('XDG_CACHE_HOME', tempfile.gettempdir()))
                                       /'gr00t-graphics-runtime')
        result = subprocess.run([sys.executable, '-m', __name__, '--probe'],
            capture_output=True, text=True, timeout=20, check=True)
        devices = json.loads(result.stdout)
        nvidia = [d for d in devices if d['vendor_id'] == 0x10de and d['ray_tracing']]
        if not nvidia:
            raise RuntimeError(f'No NVIDIA Vulkan device with RTX support: {devices}')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        detail = (getattr(error, 'stderr', None) or str(error))
        raise RuntimeError('Camera collection requires NVIDIA NGX and working EGL/Vulkan dispatch before Kit; '
                           'check container driver libraries and vendor descriptors. '+str(detail)) from error
    print('[graphics] NVIDIA NGX/Vulkan/RTX preflight passed: '+', '.join(d['name'] for d in nvidia), flush=True)


if __name__ == '__main__':
    print(json.dumps(probe_vulkan()))
