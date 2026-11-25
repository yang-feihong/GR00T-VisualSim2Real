"""Common camera setup must retain denoising across simulator presets."""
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
        self.renderer._capture_renderer_feature_settings(SimpleNamespace(
            rtx_reflections=False, rtx_translucency=False,
            rtx_subsurface_scattering=False, rtx_caustics=False,
            rtx_indirect_diffuse=False, rtx_ambient_occlusion=False,
            rtx_direct_lighting_spp=16, rtx_reflections_spp=1,
        ))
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

    def test_common_default_keeps_validated_direct_light_denoiser(self):
        self.apply()
        self.assertEqual(self.values["/rtx/directLighting/sampledLighting/denoisingTechnique"], 2)
        self.assertIs(self.values["/rtx/directLighting/sampledLighting/enforceDenoiser"], True)
        self.assertIs(self.values["/rtx/raytracing/autoToggleDenoiserSettings"], False)

    def test_reapply_restores_defaults_after_simulator_preset(self):
        self.apply()
        self.values["/rtx/directLighting/sampledLighting/denoisingTechnique"] = 5
        self.values["/rtx/raytracing/autoToggleDenoiserSettings"] = True
        self.apply()
        self.assertEqual(self.values["/rtx/directLighting/sampledLighting/denoisingTechnique"], 2)
        self.assertIs(self.values["/rtx/raytracing/autoToggleDenoiserSettings"], False)

    def test_ignored_renderer_configuration_does_not_silently_continue(self):
        self.settings.set = lambda key, value: None
        with self.assertRaisesRegex(RuntimeError, "required RTX camera settings"):
            self.apply()


if __name__ == "__main__":
    unittest.main()
