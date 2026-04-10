import robosuite as suite
from human_robot_gym.utils.mjcf_utils import file_path_completion, merge_configs
from robosuite.controllers import load_controller_config

controller_conig_path = file_path_completion(
    "controllers/failsafe_controller/config/failsafe.json"
)
robot_conig_path = file_path_completion("models/robots/config/schunk.json")
controller_config = load_controller_config(custom_fpath=controller_conig_path)
robot_config = load_controller_config(custom_fpath=robot_conig_path)
controller_config = merge_configs(controller_config, robot_config)

env = suite.make(
    "CollaborativeHammeringCart",
    robots="Schunk",  # use Schunk robot
    use_camera_obs=False,  # do not use pixel observations
    has_offscreen_renderer=False,  # not needed since not using pixel obs
    has_renderer=False,  # no render to avoid UI
    render_camera=None,
    render_collision_mesh=False,
    control_freq=20,  # control should happen fast enough so that simulation looks smooth
    hard_reset=False,
    horizon=1000,
    done_at_success=False,
    controller_configs=[controller_config],
    shield_type="SSM",
    visualize_failsafe_controller=False,
    visualize_pinocchio=False,
    base_human_pos_offset=[0.2, -0.9, 0.0],
    human_rand=[0, 0.0, 0.0],
    verbose=True,
    seed=0,
)
print('ENV CREATED')
