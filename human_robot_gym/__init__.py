"""This is the human-robot-gym."""
# flake8: noqa
import os
from robosuite.environments.base import make

from human_robot_gym.controllers.failsafe_controller.failsafe_controller import (
    FailsafeController,
)

from human_robot_gym.environments.manipulation.human_env import HumanEnv
from human_robot_gym.environments.manipulation.reach_human_env import ReachHuman

from robosuite.environments import ALL_ENVIRONMENTS
from robosuite.controllers import ALL_CONTROLLERS, load_controller_config
from robosuite.robots import ALL_ROBOTS
from robosuite.models.grippers import ALL_GRIPPERS
if not os.environ.get("DISPLAY"):  # HY
    try:  # HY
        from robosuite.utils import opencv_renderer as _hrg_opencv_renderer  # HY
    except ImportError:  # HY
        _hrg_opencv_renderer = None  # HY
    if _hrg_opencv_renderer is not None:  # HY
        def _hrg_headless_render(self):  # HY
            if self.keypress_callback:  # HY
                self.keypress_callback(-1)  # HY
        _hrg_opencv_renderer.OpenCVRenderer.render = _hrg_headless_render  # HY

__version__ = "0.1.0"
__logo__ = """
                                        
  .,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,.   
  .                                 .   
  .............            ,(/,,(##..   
  .*,,,,(,,,,,(    (#(/*,,,,,/*  /,*.   
  .*,,,,(,,,,,(  */###(#*(.      /,(.   
  .*,,,,*......   (/*/(        //##*.   
  .*,,,,,         *,,,/      *   .* .   
  .*,,,,,         *,,,/       .*.   .   
  .*,,,,,         *,,,/             .   
  .*,,,,(,,,,,(   *,,,/             .   
  .*,,,,(,,,,,(,,,/,,,/             .   
  .*,,,,(,,,,,(,,,/,,,/             .   
  ..*****,,,,,*,,,*,,,,             .   
  .                                 .   
                                        
"""

human_robot_gym_root = os.path.dirname(__file__)
