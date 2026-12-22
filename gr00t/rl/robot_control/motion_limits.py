"""Single motion-rate contract shared by commands, planning and acceptance.

These are task-command limits, not actuator gains or contact-stability gates.
Changing a limit here must affect retiming, duration estimation and final rate
acceptance together. Keep this module independent of stage/execution imports.
"""

GRIPPER_COMMAND_MAX_SPEED_RAD_S = 0.8  # opening and closing, rad/s
EE_TRANSLATION_SPEED_M_S = 0.10
EE_ROTATION_STEP_RAD = 0.025  # allowed Cartesian rotation per control tick
