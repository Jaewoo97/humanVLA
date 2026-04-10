"""
Demo script for the collaborative stacking environment using a failsafe controller.
Press 'o' to switch between scripted expert and keyboard control.

Saves one rendered image per step and deletes them if the episode's
max_stack_height is below a threshold.

Now with a bird's-eye camera centered over the stacking area.
"""

# put at the very top of your script
import os
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("EGL_DEVICE_ID", "0")  # optional: pick GPU 0
# no 'import glfw' in a headless script

import time
import shutil
import numpy as np
import glfw
from PIL import Image

import robosuite as suite
from robosuite.controllers import load_controller_config

from human_robot_gym.utils.mjcf_utils import file_path_completion, merge_configs
from human_robot_gym.utils.cart_keyboard_controller import KeyboardControllerAgentCart
from human_robot_gym.utils.env_util import ExpertObsWrapper
from human_robot_gym.demonstrations.experts import PickPlaceHumanCartExpert
import human_robot_gym.robots  # noqa: F401
from human_robot_gym.wrappers.visualization_wrapper import VisualizationWrapper
from human_robot_gym.wrappers.collision_prevention_wrapper import (
    CollisionPreventionWrapper,
)
from human_robot_gym.wrappers.ik_position_delta_wrapper import IKPositionDeltaWrapper
from human_robot_gym.wrappers.action_based_expert_imitation_reward_wrapper import (
    CartActionBasedExpertImitationRewardWrapper
)

# ---------------------------
# Config knobs
# ---------------------------
SAVE_ROOT = "runs"
IMG_W, IMG_H = 1024, 768
STACK_HEIGHT_THRESH = 3   # meters; tweak to your task (e.g., 2 cubes * 0.04 m)
PREF_CAM_NAMES = ("birdview", "topview", "agentview")  # preferred camera names in order
BIRD_HEIGHT = 3.0    # meters above stacking center
BIRD_FOVY = 60.0      # degrees

# -------- Human 3D joints extraction helpers --------
def _discover_human_joint_site_ids(sim, min_sites: int = 10):
    """
    Heuristically pick MuJoCo *sites* that look like human keypoints.
    Returns (site_ids, site_names) in a stable order.
    """
    m = sim.model
    names = []
    ids = []

    # 1) collect all site names
    all_site_ids = list(range(m.nsite))
    all_site_names = [m.site_id2name(i) for i in all_site_ids]

    # 2) heuristics to keep only anatomical-looking sites
    ANATOMY_KEYWORDS = [
        "pelvis","hip","spine","torso","chest","neck","head",
        "shoulder","elbow","wrist","hand",
        "knee","ankle","foot","toe",
        "ear","eye",
    ]
    PREFIX_HINTS = ["human", "kp_", "joint_", "jnt_", "body_", "kpt_"]

    def looks_anatomical(n):
        ln = (n or "").lower()
        if any(p in ln for p in PREFIX_HINTS):
            return True
        if any(k in ln for k in ANATOMY_KEYWORDS):
            return True
        return False

    for sid, sname in zip(all_site_ids, all_site_names):
        if sname is None:
            continue
        if looks_anatomical(sname):
            ids.append(sid)
            names.append(sname)

    # 3) make ordering stable and somewhat meaningful:
    #    try to order by a COCO-like skeleton if possible; otherwise alphabetical
    COARSE_ORDER = [
        "pelvis","hip","spine","torso","chest","neck","head",
        "shoulder_l","left_shoulder","l_shoulder",
        "elbow_l","left_elbow","l_elbow",
        "wrist_l","left_wrist","l_wrist","hand_l","left_hand","l_hand",
        "shoulder_r","right_shoulder","r_shoulder",
        "elbow_r","right_elbow","r_elbow",
        "wrist_r","right_wrist","r_wrist","hand_r","right_hand","r_hand",
        "hip_l","left_hip","l_hip",
        "knee_l","left_knee","l_knee",
        "ankle_l","left_ankle","l_ankle","foot_l","left_foot","l_foot",
        "hip_r","right_hip","r_hip",
        "knee_r","right_knee","r_knee",
        "ankle_r","right_ankle","r_ankle","foot_r","right_foot","r_foot",
    ]
    def order_key(name):
        ln = name.lower()
        # find first matching token index, else large number to push to end
        for rank, token in enumerate(COARSE_ORDER):
            if token in ln:
                return (0, rank, ln)
        return (1, 9999, ln)

    # sort names + ids together by our key
    ordered = sorted(zip(names, ids), key=lambda x: order_key(x[0]))
    if not ordered:
        # fallback: keep at least something so you see what's available
        ordered = sorted(
            [(n, i) for n, i in zip(all_site_names, all_site_ids) if n is not None],
            key=lambda x: x[0].lower()
        )[:max(min_sites, 5)]

    names, ids = zip(*ordered)
    return list(ids), list(names)



def get_human_joints_world(sim, site_ids):
    """
    Returns [J, 3] array of site world positions for given site ids.
    """
    x = sim.data.site_xpos  # [nsite, 3]
    return np.stack([x[sid].copy() for sid in site_ids], axis=0)


def pick_camera_name(env, preferred_seq=PREF_CAM_NAMES):
    """Legacy helper (unused if we force bird's-eye), kept for compatibility."""
    model = env.sim.model
    cam_names = [model.camera_id2name(i) for i in range(model.ncam)]
    cam_names = [c for c in cam_names if c is not None]
    if not cam_names:
        raise RuntimeError("No cameras found in the model. Add one to the MJCF.")
    for pref in preferred_seq:
        if pref in cam_names:
            return pref
    return cam_names[0]

if __name__ == "__main__":
    os.makedirs(SAVE_ROOT, exist_ok=True)

    pybullet_urdf_file = file_path_completion(
        "models/assets/robots/schunk/robot_pybullet.urdf"
    )
    controller_conig_path = file_path_completion(
        "controllers/failsafe_controller/config/failsafe.json"
    )
    robot_conig_path = file_path_completion("models/robots/config/schunk.json")

    controller_config = load_controller_config(custom_fpath=controller_conig_path)
    robot_config = load_controller_config(custom_fpath=robot_conig_path)
    controller_config = merge_configs(controller_config, robot_config)
    controller_configs = [controller_config]

    # ---------------------------
    # Environment (viewer ON, offscreen renderer OFF)
    # ---------------------------
    rsenv = suite.make(
        "CollaborativeStackingCart",
        robots="Schunk",  # Schunk robot
        use_camera_obs=False,
        has_offscreen_renderer=False,   # viewer only; we still repurpose a camera for env.sim.render
        has_renderer=True,              # on-screen viewer enabled
        render_camera=None,
        render_collision_mesh=False,
        reward_shaping=False,
        control_freq=20,
        hard_reset=False,
        horizon=5000,
        done_at_success=False,
        controller_configs=controller_configs,
        shield_type="PFL",
        visualize_failsafe_controller=False,
        visualize_pinocchio=False,
        base_human_pos_offset=[0.0, 0.0, 0.0],
        verbose=True,
        object_gripped_reward=-0.5,
        second_cube_at_target_reward=0,
        fourth_cube_at_target_reward=0.5,
        human_animation_freq=100,
    )

    env = ExpertObsWrapper(
        env=rsenv,
        agent_keys=[
            "object_gripped",
            "vec_eef_to_next_objective",
            "robot0_gripper_qpos",
            "robot0_gripper_qvel",
        ],
        expert_keys=[
            "object_gripped",
            "vec_eef_to_object",
            "vec_eef_to_target",
            "robot0_gripper_qpos",
        ],
    )
    env = CollisionPreventionWrapper(
        env=env, collision_check_fn=env.check_collision_action, replace_type=0,
    )
    env = VisualizationWrapper(env)

    action_limits = np.array([[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]])
    env = IKPositionDeltaWrapper(env=env, urdf_file=pybullet_urdf_file, action_limits=action_limits)

    kb_agent = KeyboardControllerAgentCart(env=env)
    expert = PickPlaceHumanCartExpert(
        observation_space=env.observation_space,
        action_space=env.action_space,
        signal_to_noise_ratio=0.99,
    )

    env = CartActionBasedExpertImitationRewardWrapper(
        env=env,
        expert=expert,
        alpha=0.0,
        beta=0.95,
        iota_m=0.01,
        iota_g=0.01,
    )

    sc_agent = PickPlaceHumanCartExpert(
        observation_space=env.observation_space,
        action_space=env.action_space,
        signal_to_noise_ratio=0.98,
    )

    use_kb_agent = False

    def switch_agent():
        nonlocal_use = globals().get("use_kb_agent")
        globals()["use_kb_agent"] = not nonlocal_use

    kb_agent.add_keypress_callback(glfw.KEY_O, lambda *_: switch_agent())

    expert_obs_wrapper = ExpertObsWrapper.get_from_wrapped_env(env)

    episodes = 100
    for i_episode in range(episodes):
        observation = env.reset()
        human_site_ids, human_site_names = _discover_human_joint_site_ids(env.sim)
        human_joint_seq = []  # will hold [T, J, 3]
        # --- Initialize frame schedulers ---
        # Use simulation time for exact save cadence
        sim_t = float(env.sim.data.time)
        print(f'Recording FPS: {sim_t}')
        # import pdb;pdb.set_trace()
        next_frame_t = sim_t  # save immediately at the first step; use sim_t + FRAME_DT to delay first save

        # For optional realtime pacing
        last_wall = time.perf_counter()

        t1 = time.time()
        t = 0

        # Configure / move a camera to bird's-eye over current stacking zone
        # bird_cam_name = configure_birdeye_camera(env, height=BIRD_HEIGHT, fovy=BIRD_FOVY)
        print(f"[Episode {i_episode}]")

        # Temp folder for frames
        ep_tmp_dir = os.path.join(SAVE_ROOT, f"ep{i_episode:03d}_attempt")
        if os.path.exists(ep_tmp_dir):
            shutil.rmtree(ep_tmp_dir)
        ep_tmp_dir_bird = os.path.join(ep_tmp_dir, 'bird')
        ep_tmp_dir_side = os.path.join(ep_tmp_dir, 'side')
        ep_tmp_dir_front = os.path.join(ep_tmp_dir, 'front')
        os.makedirs(ep_tmp_dir_front, exist_ok=True)
        os.makedirs(ep_tmp_dir_bird, exist_ok=True)
        os.makedirs(ep_tmp_dir_side, exist_ok=True)

        last_info = {}
        actions = []
        observations = []
        while True:
            observations_temp = []
            loop_start = time.perf_counter()

            # Decide which agent acts
            expert_observation = expert_obs_wrapper.current_expert_observation
            for e_key in sorted(expert_observation.keys()):
                if expert_observation[e_key].dtype is not np.float64: foo_obs = expert_observation[e_key].astype(np.float64)
                else: foo_obs = expert_observation[e_key]
                if len(foo_obs.shape) == 0:
                    observations_temp.append(foo_obs.item())
                else:
                    for idx_foo in range(foo_obs.shape[0]):
                        observations_temp.append(foo_obs[idx_foo])
            observations.append(np.array(observations_temp))
            # import pdb;pdb.set_trace()
                
            action = kb_agent() if use_kb_agent else sc_agent(expert_observation)
            actions.append(action)
            
            # Render once per scheduled frame
            frame = env.sim.render(width=IMG_W, height=IMG_H, camera_name='birdview', depth=False)
            frame = env.sim.render(width=IMG_W, height=IMG_H, camera_name='birdview', depth=False)
            Image.fromarray(frame).save(os.path.join(ep_tmp_dir_bird, f"birdview_t{t:04d}.png"))
            
            frame_front = env.sim.render(width=IMG_W, height=IMG_H, camera_name='frontview', depth=False)
            frame_front = Image.fromarray(frame_front)
            frame_front = frame_front.transpose(Image.FLIP_TOP_BOTTOM)
            frame_front.save(os.path.join(ep_tmp_dir_front, f"frontview_t{t:04d}.png"))
            
            frame_side = env.sim.render(width=IMG_W, height=IMG_H, camera_name='sideview', depth=False)
            frame_side = Image.fromarray(frame_side)
            frame_side = frame_side.transpose(Image.FLIP_TOP_BOTTOM)
            frame_side.save(os.path.join(ep_tmp_dir_side, f"sideview_t{t:04d}.png"))

            # Step sim (advances simulation time by ~1/control_freq)
            # sample human joints (world frame) this step
            human_joints_now = get_human_joints_world(env.sim, human_site_ids)  # [J, 3]
            human_joint_seq.append(human_joints_now)
            # import pdb;pdb.set_trace()

            observation, reward, done, info = env.step(action)
            
            last_info = info

            # if sim jumped past multiple frame slots (rare with small FRAME_DT), catch up:
        
            # Termination conditions (based on saved frames or steps — here tied to saved frames)
            t += 1
            if t > 1000:
                break
            if done:
                print(f"Episode finished after saving {t} frames")
                break

            

        # Keep or delete based on max_stack_height
        max_stack_height = float(last_info.get("max_stack_height", 0.0))
        success = max_stack_height >= float(STACK_HEIGHT_THRESH)

        if success:
            final_dir = os.path.join(SAVE_ROOT, f"ep{i_episode:03d}_success")
            if os.path.exists(final_dir):
                shutil.rmtree(final_dir)
            os.rename(ep_tmp_dir, final_dir)
            actions = np.stack(actions)
            np.save(os.path.join(final_dir, 'actions.npy'), actions)
            observations = np.stack(observations)
            np.save(os.path.join(final_dir, 'observations.npy'), observations)
            human_joint_seq = np.stack(human_joint_seq)
            np.save(os.path.join(final_dir, 'human_joints.npy'), human_joint_seq)
            print(f"[Episode {i_episode}] success: kept frames (max_stack_height={max_stack_height:.3f} m)")
        else:
            shutil.rmtree(ep_tmp_dir)
            print(f"[Episode {i_episode}] not successful: deleted frames (max_stack_height={max_stack_height:.3f} m)")

        # fps = t / (time.time() - t1)
        # print(f"Episode {i_episode}, fps = {fps:.2f}")