"""
Evaluate a 3-frame (video) SmolVLA policy on the LIBERO benchmark.

- Feeds temporally stacked frames at offsets [-2*stride, -1*stride, 0] by default,
  e.g., [-10, -5, 0] when stride=5 and window=3.
- Assumes the video model expects 'observation.images.image' and (optionally)
  'observation.images.wrist_image' as [B, T, C, H, W] float32 in [0,1].
- Low-dim state is kept as [B, D] by default; can be repeated to [B, T, D] via flag.

Usage:
  python eval_LIBERO_video.py --policy_path /path/to/smolvlavideo/checkpoint \
                              --task_suite_name libero_spatial \
                              --temporal_stride 5 --temporal_window 3 \
                              --temporal_order past_to_now \
                              --num_trials_per_task 50 \
                              --video_out_path runs/libero_videos
"""

import collections
import dataclasses
import logging
import math
import pathlib
import json
import time
from typing import List

import cv2
import draccus
import imageio
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from tqdm import tqdm

from lerobot.policies.smolvlavideo.modeling_smolvlavideo import SmolVLAVideoPolicy

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    # --- Policy / device ---
    policy_path: str = "lerobot/smolvla_base_video"

    # --- LIBERO environment-specific parameters ---
    task_suite_name: str = "libero_spatial"
    """Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90"""
    num_steps_wait: int = 10
    """Number of steps to wait for objects to stabilize in sim."""
    num_trials_per_task: int = 50
    """Number of rollouts per task."""

    # --- Temporal stacking ---
    temporal_window: int = 3               # e.g., 3 frames
    temporal_stride: int = 5               # e.g., 5 env steps between frames
    temporal_order: str = "past_to_now"    # {"past_to_now", "now_to_past"}
    pad_mode: str = "edge"                 # {"edge"}: clamp to earliest frame if index < 0

    # --- Evaluation arguments ---
    out_path: str = "data/libero"
    """Path to save videos."""
    device: str = "cuda"
    """Device to use for evaluation."""

    seed: int = 7
    """Random Seed (for reproducibility)"""

    # Debug / safety
    assert_input_shapes: bool = True

def _quat2axisangle(quat):
    """
    Copied from robosuite:
    https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

class TemporalBuffer:
    """Keeps per-step frames and provides [-2s, -s, 0] (or [0, -s, -2s]) stacks."""
    def __init__(self):
        self.agent: List[np.ndarray] = []
        self.wrist: List[np.ndarray] = []
        self.states: List[np.ndarray] = []

    def push(self, obs):
        # Rotate 180° to match training preprocessing
        agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

        state = np.concatenate(
            (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ).astype(np.float32)

        self.agent.append(agent)
        self.wrist.append(wrist)
        self.states.append(state)

    def __len__(self):
        return len(self.agent)

    def _index_or_edge(self, idx):
        if idx < 0:
            return 0
        if idx >= len(self.agent):
            return len(self.agent) - 1
        return idx

    def get_stack(self, window, stride, order="past_to_now"):
        """
        Return lists [A_t0, A_t1, A_t2], [W_t0,...], [S_t*] according to order.
        
        past_to_now:  [-2s, -s, 0] relative to current (last) index
        now_to_past:  [0, -s, -2s]
        """
        assert len(self.agent) > 0, "Buffer is empty."
        cur = len(self.agent) - 1
        if order == "past_to_now":
            rel = [-(window - 1 - i) * stride for i in range(window)]  # e.g., [-2s, -s, 0]
        elif order == "now_to_past":
            rel = [0, -stride, -2 * stride][:window]
        else:
            raise ValueError(f"Unknown temporal_order: {order}")

        idxs = [self._index_or_edge(cur + r) for r in rel]
        A = [self.agent[i] for i in idxs]
        W = [self.wrist[i] for i in idxs]
        S = [self.states[i] for i in idxs]
        return A, W, S


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _to_tensor_video(frames: List[np.ndarray], device: str) -> torch.Tensor:
    """
    frames: list length T, each HxWx3 uint8-like array in [0..255]
    returns: [1, T, C, H, W] float32 in [0,1]
    """
    frames = [torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1) for f in frames]  # [C,H,W]
    vid = torch.stack(frames, dim=0)                    # [T,C,H,W]
    return vid.unsqueeze(0).to(device=device, dtype=torch.float32)


def _to_tensor_state(states: List[np.ndarray], device: str) -> torch.Tensor:
    """
    states: list length T of [D] vectors
    returns: [1, T, D]
    """
    states = [torch.from_numpy(s.astype(np.float32)) for s in states]  # [D]
    st = torch.stack(states, dim=0)                                    # [T,D]
    return st.unsqueeze(0).to(device=device, dtype=torch.float32)      # [1,T,D]


def _max_steps_for_suite(task_suite_name: str) -> int:
    if task_suite_name == "libero_spatial":
        return 220
    elif task_suite_name == "libero_object":
        return 280
    elif task_suite_name == "libero_goal":
        return 300
    elif task_suite_name == "libero_10":
        return 520
    elif task_suite_name == "libero_90":
        return 400
    else:
        return 520


@draccus.wrap()
def eval_libero_video(args: Args) -> None:
    # Seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load policy (video model checkpoint)
    policy = SmolVLAVideoPolicy.from_pretrained(args.policy_path)
    policy.to(args.device)
    policy.eval()

    # --- Initialize LIBERO task suite ---
    benchmark_dict = benchmark.get_benchmark_dict()
    try:
        task_suite = benchmark_dict[args.task_suite_name]()
    except KeyError:
        raise ValueError(
            f"Unknown task suite: {args.task_suite_name}. "
            f"Available options are: {list(benchmark_dict.keys())}"
        )
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    out_dir = pathlib.Path(args.out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_steps = _max_steps_for_suite(args.task_suite_name)

    # ---- JSONL results file ----
    results_path = out_dir / "eval_results.jsonl"
    logging.info(f"Writing JSONL logs to: {results_path}")
    jf = open(results_path, "w", encoding="utf-8")
    # meta line
    meta = {
        "type": "meta",
        "policy_path": args.policy_path,
        "task_suite_name": args.task_suite_name,
        "temporal_window": args.temporal_window,
        "temporal_stride": args.temporal_stride,
        "temporal_order": args.temporal_order,
        "num_trials_per_task": args.num_trials_per_task,
        "num_steps_wait": args.num_steps_wait,
        "seed": args.seed,
        "timestamp": time.time(),
    }
    jf.write(json.dumps(meta, ensure_ascii=False) + "\n")
    jf.flush()

    # --- Evaluation Loop ---
    total_episodes, total_successes = 0, 0
    for task_id in tqdm(range(num_tasks_in_suite), desc="Tasks"):
        # Get task
        task = task_suite.get_task(task_id)
        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm(
            range(min(args.num_trials_per_task, len(initial_states))),
            desc=f"Task {task_id}: {task.language}",
            leave=False,
        ):
            logging.info(f"\nTask: {task_description}")

            # Reset environment and policy
            env.reset()
            policy.reset()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            buf = TemporalBuffer()

            # Collect frames during the initial wait (lets objects settle AND fills buffer)
            for _ in range(args.num_steps_wait):
                buf.push(obs)
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

            # Ensure buffer has enough history for first policy call:
            needed = (args.temporal_window - 1) * args.temporal_stride + 1
            while len(buf) < needed:
                buf.push(obs)
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

            # Setup
            t = 0
            frames = []
            done = False

            logging.info(f"Starting episode {task_episodes + 1}...")
            while t < max_steps:
                try:
                    # Push current observation before acting
                    buf.push(obs)

                    # Build temporal stacks
                    A_list, W_list, S_list = buf.get_stack(
                        args.temporal_window, args.temporal_stride, order=args.temporal_order
                    )

                    # For logging video (use current agentview)
                    frames.append(A_list[-1])

                    # Tensors to device
                    img_vid = _to_tensor_video(A_list, args.device)            # [1,T,C,H,W]
                    wrist_vid = _to_tensor_video(W_list, args.device)          # [1,T,C,H,W]
                    state_tensor = _to_tensor_state(S_list, args.device)       # [1,T,D]

                    if args.assert_input_shapes:
                        assert img_vid.dim() == 5 and wrist_vid.dim() == 5 and state_tensor.dim() == 3

                    # Build observation dict expected by SmolVLA policy
                    observation = {
                        "observation.images.image": img_vid,            # [1,T,C,H,W]
                        "observation.images.wrist_image": wrist_vid,    # [1,T,C,H,W]
                        "observation.state": state_tensor,              # [1,T,D]
                        "task": task_description,
                    }

                    # Query model to get action
                    with torch.inference_mode():
                        action_tensor = policy.select_action(observation)
                    action = action_tensor.detach().cpu().numpy()[0]

                    # Map gripper action (keep consistent with original script)
                    action[-1] = 0.1 - action[-1]       # 1 -> 0.1

                    # Execute action in environment
                    obs, _, done, _ = env.step(action)
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_").replace("/", "_")
            video_out_dir = out_dir / "videos"
            video_out_dir.mkdir(parents=True, exist_ok=True)
            video_path = video_out_dir / f"rollout_task_{task_id}_episode_{episode_idx}_{task_segment}_{suffix}.mp4"
            writer = imageio.get_writer(video_path, fps=30)
            for image in frames:
                writer.append_data(image)
            writer.close()
            logging.info(f"Saved video to {video_path}")

            # --- JSONL: per-episode line ---
            overall_rate = (total_successes / total_episodes) if total_episodes > 0 else 0.0
            episode_record = {
                "type": "episode",
                "task_id": task_id,
                "task_language": task_description,
                "episode_idx": episode_idx,
                "success": bool(done),
                "video_path": str(video_path),
                "cumulative_overall": {
                    "episodes": total_episodes,
                    "successes": total_successes,
                    "success_rate": round(overall_rate, 6),
                },
                "timestamp": time.time(),
            }
            jf.write(json.dumps(episode_record, ensure_ascii=False) + "\n")
            jf.flush()

            # Log current results
            logging.info(f"Success: {done}")
            if total_episodes > 0:
                logging.info(f"# episodes completed so far: {total_episodes}")
                logging.info(f"# successes: {total_successes} ({overall_rate * 100:.1f}%)")

        # Log final results for the task
        if task_episodes > 0:
            logging.info(f"Task {task_id} success rate: {float(task_successes) / float(task_episodes):.2f}")
        if total_episodes > 0:
            logging.info(f"Cumulative success rate: {float(total_successes) / float(total_episodes):.2f}")
        
        task_summary = {
            "type": "task_summary",
            "task_id": task_id,
            "task_language": task_description,
            "episodes": task_episodes,
            "successes": task_successes,
            "success_rate": round((task_successes / task_episodes) if task_episodes > 0 else 0.0, 6),
            "timestamp": time.time(),
        }
        jf.write(json.dumps(task_summary, ensure_ascii=False) + "\n")
        jf.flush()

    logging.info("--- Evaluation finished ---")
    if total_episodes > 0:
        logging.info(f"Total success rate: {float(total_successes) / float(total_episodes):.2f}")
    logging.info(f"Total episodes: {total_episodes}")
    logging.info(f"Total successes: {total_successes}")

    # --- JSONL: final summary line ---
    final_rate = (total_successes / total_episodes) if total_episodes > 0 else 0.0
    summary = {
        "type": "overall_summary",
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "total_success_rate": round(final_rate, 6),
        "timestamp": time.time(),
    }
    jf.write(json.dumps(summary, ensure_ascii=False) + "\n")
    jf.flush()
    jf.close()

    cv2.destroyAllWindows()







if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    eval_libero_video()
