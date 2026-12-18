"""Reset texture waits and settling steps cannot draw before the shared capture."""
from types import SimpleNamespace as NS
import pytest
from gr00t.rl.auto_open.initialization_render import defer_initialization_render


class Sim:
    def __init__(self):self.renders=0;self.physics_steps=0
    def has_rtx_sensors(self):return True
    def has_gui(self):return False
    def render(self):self.renders+=1
    def step(self):self.physics_steps+=1


def reset(env):
    with defer_initialization_render(env):
        # Mirrors the SDK's reset branch, including the dangerous texture wait.
        if env.sim.has_rtx_sensors():
            env.sim.render()
            pytest.fail('initial reset must not enter the texture-render branch')


def step(env):
    with defer_initialization_render(env):
        env.sim.step()
        if env.sim.has_gui() or env.sim.has_rtx_sensors():env.sim.render()


def test_two_resets_and_all_initial_physics_steps_draw_zero_then_one_capture():
    env=NS(sim=Sim(),_initial_camera_capture_pending=True)
    reset(env);reset(env)
    for _ in range(100):step(env)
    assert env.sim.physics_steps==100 and env.sim.renders==0
    assert env.sim.has_rtx_sensors() and 'has_rtx_sensors' not in vars(env.sim)
    # Explicit capture still uses the real renderer and clears startup deferral.
    env.sim.render();env._initial_camera_capture_pending=False
    assert env.sim.renders==1
    step(env)
    assert env.sim.renders==2  # Normal execution resumes its SDK policy.


def test_exception_and_nested_calls_restore_the_original_sensor_demand():
    env=NS(sim=Sim(),_initial_camera_capture_pending=True)
    custom=lambda:True;env.sim.has_rtx_sensors=custom
    with pytest.raises(ValueError):
        with defer_initialization_render(env):
            with defer_initialization_render(env):assert not env.sim.has_rtx_sensors()
            assert not env.sim.has_rtx_sensors()
            raise ValueError()
    assert env.sim.has_rtx_sensors is custom


def test_non_deferred_and_gui_execution_keep_their_existing_behavior():
    env=NS(sim=Sim(),_initial_camera_capture_pending=False)
    step(env);assert env.sim.renders==1
    env._initial_camera_capture_pending=True;env.sim.has_gui=lambda:True
    step(env);assert env.sim.renders==2
