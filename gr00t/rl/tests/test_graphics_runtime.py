import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from gr00t.rl.apps import graphics_runtime as graphics


@pytest.fixture
def discovery(monkeypatch, tmp_path):
    for key in ('__EGL_VENDOR_LIBRARY_FILENAMES', '__EGL_VENDOR_LIBRARY_DIRS',
                'VK_DRIVER_FILES', 'VK_ICD_FILENAMES'):
        monkeypatch.delenv(key, raising=False)
    egl = tmp_path/'egl'; egl.mkdir()
    vk = tmp_path/'vulkan'; vk.mkdir()
    monkeypatch.setattr(graphics, 'EGL_VENDOR_DIRS', [str(egl)])
    monkeypatch.setattr(graphics, 'VULKAN_ICD_DIRS', [str(vk)])
    return egl, vk


def test_missing_glvnd_descriptor_is_repaired_before_the_vulkan_probe(monkeypatch, tmp_path, discovery):
    _, vk = discovery
    driver = vk/'nvidia_icd.json'; driver.write_text('{}')
    loaded = []
    monkeypatch.setattr(graphics.C, 'CDLL', loaded.append)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    def probe(command, **kwargs):
        from pathlib import Path
        vendor = Path(os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'])
        assert vendor.is_file()
        assert json.loads(vendor.read_text())['ICD']['library_path'] == 'libEGL_nvidia.so.0'
        assert os.environ['VK_DRIVER_FILES'] == str(driver)
        assert command[-1] == '--probe' and kwargs['timeout'] == 20
        return SimpleNamespace(stdout=json.dumps([dict(name='RTX', vendor_id=0x10de, ray_tracing=True)]))
    monkeypatch.setattr(graphics.subprocess, 'run', probe)
    graphics.prepare_graphics_runtime(needs_cameras=True)
    assert loaded == ['libEGL_nvidia.so.0']


@pytest.mark.parametrize('egl_key', ['__EGL_VENDOR_LIBRARY_FILENAMES', '__EGL_VENDOR_LIBRARY_DIRS'])
@pytest.mark.parametrize('vk_key', ['VK_DRIVER_FILES', 'VK_ICD_FILENAMES'])
def test_explicit_vendor_choices_are_preserved(monkeypatch, tmp_path, discovery, egl_key, vk_key):
    monkeypatch.setenv(egl_key, '/chosen/egl')
    monkeypatch.setenv(vk_key, '/chosen/vulkan')
    monkeypatch.setattr(graphics.C, 'CDLL', lambda path: pytest.fail('Must preserve explicit dispatch'))
    graphics.configure_graphics_environment(tmp_path/'cache')
    assert os.environ[egl_key] == '/chosen/egl'
    assert os.environ[vk_key] == '/chosen/vulkan'
    assert not (tmp_path/'cache').exists()


def test_installed_egl_descriptor_is_reused(monkeypatch, tmp_path, discovery):
    egl, _ = discovery
    (egl/'10_nvidia.json').write_text('{}')
    monkeypatch.setattr(graphics.C, 'CDLL', lambda path: pytest.fail('Vendor is already installed'))
    graphics.configure_graphics_environment(tmp_path/'cache')
    assert '__EGL_VENDOR_LIBRARY_FILENAMES' not in os.environ
    assert not (tmp_path/'cache').exists()


@pytest.mark.parametrize('devices', [[], [dict(name='software', vendor_id=0x10005, ray_tracing=False)],
                                  [dict(name='NVIDIA', vendor_id=0x10de, ray_tracing=False)]])
def test_unusable_vulkan_fails_before_kit_even_when_cuda_is_available(monkeypatch, devices):
    monkeypatch.setattr(graphics, 'configure_graphics_environment', lambda path: None)
    monkeypatch.setattr(graphics.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=json.dumps(devices)))
    with pytest.raises(RuntimeError, match='before Kit'):
        graphics.prepare_graphics_runtime(needs_cameras=True)


@pytest.mark.parametrize('error', [subprocess.TimeoutExpired('probe', 20),
    subprocess.CalledProcessError(1, 'probe', stderr='ERROR_INCOMPATIBLE_DRIVER')])
def test_failed_or_stuck_probe_stops_collection(monkeypatch, error):
    monkeypatch.setattr(graphics, 'configure_graphics_environment', lambda path: None)
    def fail(*args, **kwargs):raise error
    monkeypatch.setattr(graphics.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='before Kit'):
        graphics.prepare_graphics_runtime(needs_cameras=True)


def test_canonical_without_cameras_does_not_require_a_render_device(monkeypatch):
    monkeypatch.setattr(graphics, 'configure_graphics_environment', lambda path: pytest.fail('No cameras'))
    monkeypatch.setattr(graphics.subprocess, 'run', lambda *a, **k: pytest.fail('No cameras'))
    graphics.prepare_graphics_runtime(needs_cameras=False)


def test_missing_ngx_cannot_silently_disable_camera_denoising(monkeypatch):
    def missing(path):
        assert path == 'libnvidia-ngx.so.1'
        raise OSError('NGX driver library missing')
    monkeypatch.setattr(graphics.C, 'CDLL', missing)
    with pytest.raises(OSError, match='NGX driver library missing'):
        graphics.probe_vulkan()
