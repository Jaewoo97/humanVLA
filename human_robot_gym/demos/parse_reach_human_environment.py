import os
import time
import shutil
import numpy as np

from PIL import Image
import robosuite as suite
from robosuite.controllers import load_controller_config

from human_robot_gym.demonstrations.experts import ReachHumanExpert
from human_robot_gym.utils.mjcf_utils import file_path_completion, merge_configs
import human_robot_gym.environments.manipulation.reach_human_env  # noqa: F401
import human_robot_gym.robots  # noqa: F401
from human_robot_gym.wrappers.visualization_wrapper import VisualizationWrapper
from human_robot_gym.wrappers.collision_prevention_wrapper import (
    CollisionPreventionWrapper,
)
from human_robot_gym.wrappers.expert_obs_wrapper import ExpertObsWrapper


# ---------------------------
# Camera helpers
# ---------------------------
def _guess_robot_base_name(env):
    """
    Heuristic to find a likely robot base body name.
    Adjust if you know the exact body/site to follow.
    """
    model = env.sim.model
    nbody = model.nbody
    candidates = []
    for i in range(nbody):
        name = model.body_id2name(i)
        if not name:
            continue
        low = name.lower()
        if "base" in low or "robot0" in low:
            candidates.append(name)
    base_like = [n for n in candidates if "base" in n.lower()]
    if base_like:
        return base_like[0]
    if candidates:
        return candidates[0]
    # Fallback: body 1 is usually the first non-world body (0 is world)
    return model.body_id2name(1)


def configure_topdown_camera(env, *, cam_height=1.2, top_cam_name=None, claim_cam_index=0):
    """
    Configure a camera to be top-down above the robot base.
    - If `top_cam_name` exists in the model, it will be used.
    - Else, repurpose camera at `claim_cam_index` to be a top-down camera.

    Returns:
        camera_name (str): The name of the camera to use for rendering.
    """
    model = env.sim.model

    # Choose / resolve camera id
    cam_id = None
    if top_cam_name is not None:
        try:
            cam_id = model.camera_name2id(top_cam_name)
        except Exception:
            cam_id = None

    if cam_id is None:
        if model.ncam <= 0:
            raise RuntimeError("This model has no cameras to claim. Add at least one camera to the MJCF.")
        cam_id = int(np.clip(claim_cam_index, 0, model.ncam - 1))

    # Attach claimed camera to robot base
    base_name = _guess_robot_base_name(env)
    base_bid = model.body_name2id(base_name)

    # Camera orientation:
    # In MuJoCo, a camera looks along its local -Z axis. If world Z is up and we want to look down,
    # attaching the camera to the base with identity quaternion (w,x,y,z = 1,0,0,0) and placing it
    # at +Z above the base gives a top-down view.
    model.cam_bodyid[cam_id] = base_bid
    model.cam_pos[cam_id] = np.array([0.0, 0.0, cam_height], dtype=np.float64)
    model.cam_quat[cam_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    cam_name = model.camera_id2name(cam_id)
    if cam_name is None:
        cam_name = f"claimed_cam_{cam_id}"
    return cam_name


def main():
    # ---------------------------
    # Controller / robot configs
    # ---------------------------
    controller_conig_path = file_path_completion(
        "controllers/failsafe_controller/config/failsafe.json"
    )
    robot_conig_path = file_path_completion("models/robots/config/schunk.json")

    controller_config = load_controller_config(custom_fpath=controller_conig_path)
    robot_config = load_controller_config(custom_fpath=robot_conig_path)
    controller_config = merge_configs(controller_config, robot_config)
    controller_configs = [controller_config]

    # ---------------------------
    # Environment
    # ---------------------------
    env = ExpertObsWrapper(
        suite.make(
            "ReachHuman",
            robots="Schunk",
            robot_base_offset=[0, 0, 0],
            use_camera_obs=False,
            has_offscreen_renderer=False,
            has_renderer=True,
            render_camera=None,
            render_collision_mesh=False,
            reward_shaping=True,
            control_freq=5,
            hard_reset=False,
            horizon=1000,
            controller_configs=controller_configs,
            shield_type="SSM",
            visualize_failsafe_controller=True,
            visualize_pinocchio=False,
            base_human_pos_offset=[1.0, 0.0, 0.0],
            verbose=True,
            goal_dist=1e-4,
            human_rand=[1.0, 0.5, 0.2],
        ),
        agent_keys=[
            "object-state",
            "robot0_proprio-state",
            "goal_difference",  # may not exist in raw obs; wrapper may add it if supported
        ],
        expert_keys=["goal_difference"],
    )

    env = CollisionPreventionWrapper(
        env=env, collision_check_fn=env.check_collision_action, replace_type=0
    )

    env = VisualizationWrapper(env)

    expert = ReachHumanExpert(
        observation_space=env.observation_space,
        action_space=env.action_space,
        signal_to_noise_ratio=0.99,
    )

    expert_obs_wrapper = ExpertObsWrapper.get_from_wrapped_env(env=env)

    # ---------------------------
    # Run episodes and log topview frames only on success
    # ---------------------------
    t_max = 70
    episodes = 20
    width, height = 1024, 768

    root_save_dir = "test_imgs"
    os.makedirs(root_save_dir, exist_ok=True)

    success_count = 0

    for i_episode in range(episodes):
        observation = env.reset()

        # Configure the top-down camera (re-run each reset to ensure attachment)
        # If you already have a named top camera in the model (e.g., "topview"),
        # set TOP_CAM_NAME = "topview" and it will be used directly.
        TOP_CAM_NAME = None  # e.g., "topview" if defined in MJCF; otherwise None to claim index 0
        top_cam_name = configure_topdown_camera(
            env,
            cam_height=1.2,
            top_cam_name=TOP_CAM_NAME,
            claim_cam_index=0,
        )

        # Print available cameras once per episode (optional)
        camera_infos = [env.sim.model.camera_id2name(i) for i in range(env.sim.model.ncam)]
        print(f"[Episode {i_episode}] Cameras: {camera_infos} | Using: {top_cam_name}")

        # Temporary episode folder; will be kept only if success
        ep_tmp_dir = os.path.join(root_save_dir, f"ep{i_episode:03d}_attempt")
        if os.path.exists(ep_tmp_dir):
            shutil.rmtree(ep_tmp_dir)
        os.makedirs(ep_tmp_dir, exist_ok=True)

        t1 = time.time()
        prev_goals = 0
        episode_success = False

        for t in range(t_max):
            expert_observation = expert_obs_wrapper.current_expert_observation
            action = expert(expert_observation)

            observation, reward, done, info = env.step(action)

            # Save frame from the configured top camera
            frame = env.sim.render(width=width, height=height, camera_name=top_cam_name, depth=False)
            Image.fromarray(frame).save(os.path.join(ep_tmp_dir, f"{top_cam_name}_t{t:03d}.png"))

            # Detect per-step goal increments
            goals = int(info.get("n_goal_reached", 0))
            if goals > prev_goals:
                print(f"[ep {i_episode}] goal reached at t={t} (n_goal_reached={goals})")
            prev_goals = goals

            if done or t == t_max - 1:
                # Define per-episode success
                import pdb;pdb.set_trace()
                episode_success = (int(info.get("n_goal_reached", 0)) > 0)
                # If you want to be strict, add collision constraints:
                # episode_success = (int(info.get("n_goal_reached", 0)) > 0 and
                #                    int(info.get("n_collisions_critical", 0)) == 0 and
                #                    not bool(info.get("timeout", False)))

                print(
                    f"Episode finished after {t + 1} steps | "
                    f"success={episode_success} | goals={int(info.get('n_goal_reached', 0))} | "
                    f"collisions_critical={int(info.get('n_collisions_critical', 0))} | "
                    f"timeout={bool(info.get('timeout', False))}"
                )

                # Keep or delete frames
                if episode_success:
                    success_count += 1
                    final_dir = os.path.join(root_save_dir, f"ep{i_episode:03d}_success")
                    if os.path.exists(final_dir):
                        shutil.rmtree(final_dir)
                    os.rename(ep_tmp_dir, final_dir)
                else:
                    shutil.rmtree(ep_tmp_dir)

                break

        fps = (t + 1) / (time.time() - t1)
        print(f"Episode {i_episode}, fps = {fps:.2f}")

    print("Total successes:", success_count)


if __name__ == "__main__":
    main()
