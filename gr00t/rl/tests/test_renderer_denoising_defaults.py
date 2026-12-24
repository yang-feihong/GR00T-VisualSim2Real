"""Shared rendering matches visual_wholebody's teleop/VLA launch profile."""
import argparse
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class RendererDenoisingDefaultsTest(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "third_party/visual_wholebody_lowlevel/legged_gym/utils/isaaclab_app.py"
        spec = importlib.util.spec_from_file_location("renderer_defaults_under_test", source)
        self.renderer = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"torch": ModuleType("torch")}):
            spec.loader.exec_module(self.renderer)
        isaaclab = ModuleType("isaaclab")
        isaaclab.app = ModuleType("isaaclab.app")
        isaaclab.app.AppLauncher = SimpleNamespace(add_app_launcher_args=lambda parser: None)
        self.parser = argparse.ArgumentParser()
        with patch.dict("sys.modules", {"isaaclab": isaaclab, "isaaclab.app": isaaclab.app}):
            self.renderer.add_app_launcher_args(self.parser)
        self.args = self.parser.parse_args([])
        self.renderer._capture_renderer_feature_settings(self.args)
        self.values = {}
        settings = SimpleNamespace(set=self.values.__setitem__, get=self.values.get)
        carb = ModuleType("carb")
        carb.settings = ModuleType("carb.settings")
        carb.settings.get_settings = lambda: settings
        self.modules = {"carb": carb, "carb.settings": carb.settings}
        self.settings = settings

    def apply(self):
        with patch.dict("sys.modules", self.modules):
            self.renderer.apply_renderer_feature_settings()

    def test_shared_default_matches_visual_wholebody_launchers(self):
        self.apply()
        for name in ("reflections", "translucency", "caustics", "indirectDiffuse", "ambientOcclusion"):
            self.assertIs(self.values[f"/rtx/{name}/enabled"], True)
        self.assertIs(self.values["/rtx/raytracing/subsurface/enabled"], True)
        self.assertEqual(self.values["/rtx/directLighting/sampledLighting/samplesPerPixel"], 2)
        self.assertEqual(self.values["/rtx/reflections/sampledLighting/samplesPerPixel"], 2)

    def test_online_and_replay_restore_the_same_image_quality(self):
        defaults = {
            "/rtx/directLighting/sampledLighting/denoisingTechnique": 5,
            "/rtx/directLighting/sampledLighting/enforceDenoiser": False,
            "/rtx/raytracing/autoToggleDenoiserSettings": True,
        }
        self.values.update(defaults)
        self.values['/rtx-transient/dldenoiser/enabled'] = False
        self.values['/rtx/post/aa/op'] = 0
        self.apply()
        for key, value in defaults.items():
            self.assertEqual(self.values[key], value)
        self.assertIs(self.values['/rtx-transient/dldenoiser/enabled'], True)
        self.assertIs(self.values['/rtx-transient/dlssg/enabled'], False)
        self.assertEqual(self.values['/rtx/post/aa/op'], 3)
        self.assertEqual(self.values['/rtx/post/dlss/execMode'], 1)
        with patch.dict('sys.modules', self.modules):
            expected = self.renderer.renderer_feature_settings_snapshot()
        for replay, dagger in ((False, False), (False, True), (True, False)):
            self.args.replay_source_dataset_dir = '/source' if replay else None
            self.args.dagger = dagger
            self.renderer._capture_renderer_feature_settings(self.args)
            self.apply()
            with patch.dict('sys.modules', self.modules):
                self.assertEqual(self.renderer.renderer_feature_settings_snapshot(), expected)

    def test_runtime_quality_drift_is_detected(self):
        self.apply()
        self.values['/rtx-transient/dldenoiser/enabled'] = False
        with patch.dict('sys.modules', self.modules):
            with self.assertRaisesRegex(RuntimeError, 'changed after'):
                self.renderer.renderer_feature_settings_snapshot()

    def test_explicit_renderer_overrides_remain_supported(self):
        args = self.parser.parse_args([
            '--rtx_reflections', 'false', '--rtx_direct_lighting_spp', '16',
            '--rtx_reflections_spp', '1',
        ])
        self.renderer._capture_renderer_feature_settings(args)
        self.apply()
        self.assertIs(self.values["/rtx/reflections/enabled"], False)
        self.assertEqual(self.values["/rtx/directLighting/sampledLighting/samplesPerPixel"], 16)
        self.assertEqual(self.values["/rtx/reflections/sampledLighting/samplesPerPixel"], 1)

    def test_reapply_restores_defaults_after_simulator_preset(self):
        self.apply()
        self.values["/rtx/reflections/enabled"] = False
        self.values["/rtx/directLighting/sampledLighting/samplesPerPixel"] = 16
        self.apply()
        self.assertIs(self.values["/rtx/reflections/enabled"], True)
        self.assertEqual(self.values["/rtx/directLighting/sampledLighting/samplesPerPixel"], 2)

    def test_invalid_sample_counts_are_rejected(self):
        for name in ('rtx_direct_lighting_spp', 'rtx_reflections_spp'):
            with self.subTest(name=name):
                args = self.parser.parse_args(['--' + name, '0'])
                with self.assertRaisesRegex(ValueError, 'at least 1'):
                    self.renderer._capture_renderer_feature_settings(args)

    def test_ignored_renderer_configuration_does_not_silently_continue(self):
        self.settings.set = lambda key, value: None
        with self.assertRaisesRegex(RuntimeError, "required RTX camera settings"):
            self.apply()


if __name__ == "__main__":
    unittest.main()
