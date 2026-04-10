#!/usr/bin/env python3
"""
CHICO trajectory prediction evaluation for SmolVLAVideo.

- Assumes policy.select_action(observation) returns a sequence of future states:
    [H, 27] or [1, H, 27], where 27 = 9 keypoints * 3D (meters).
- We compute standard trajectory metrics:
    ADE-3D, FDE-3D, MPJPE, Velocity RMSE, Accel RMSE, Hit@{2cm,5cm}.
- Multiview frames (cam_03, cam_06, cam_12) + past low-dim state are stacked as [1,T,C,H,W] / [1,T,27],
  where T = temporal_window.

Usage:
  python eval_CHICO_video.py \
      --dataset_root /path/to/chico_root \
      --policy_path /path/to/checkpoint_or_hub_id \
      --pred_horizon 10 \
      --temporal_window 3 --temporal_stride 2 \
      --out_path runs/chico_eval
"""

'''
evaluation과정에서 0번째 frame부터 전체다 evaluation 수행함. 
이때 0 이전의 frame을 필요로 할 경우 0 전의 frame은 모두 0초의 frame으로 대체하여 입력함.
예시) observation 3, stride 5의 경우 현재 6번 frame에서 7~16번 frame 예측시 0,1,6 프레임이 입력으로 들어감.
'''

'''
ADE-3D (Average Displacement Error): 시간·조인트 평균 3D 위치 오차

FDE-3D (Final Displacement Error): 마지막 시점의 3D 위치 오차

MPJPE (Mean Per-Joint Position Error): 전 프레임·조인트 평균 3D 오차 (ADE와 유사하지만 명시적으로 표기)

Velocity RMSE / Accel RMSE: 1차/2차 차분으로 속도·가속도 시계열 오차 (fps 사용)

Hit@τ: 오차가 τ(2cm, 5cm) 이하인 프레임 비율
'''

import os
import json
import math
import dataclasses
import logging
import pathlib
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from tqdm import tqdm
import pandas as pd
import imageio
import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import matplotlib.pyplot as plt

try:
    import draccus
    USE_DRACCUS = True
except Exception:
    import argparse
    USE_DRACCUS = False

# ----------------------------------------------------------------------
# Policy import (must implement select_action(observation) -> future seq)
# ----------------------------------------------------------------------
from lerobot.policies.smolvlavideo.modeling_smolvlavideo import SmolVLAVideoPolicy


# ----------------------------- Args -----------------------------------
@dataclasses.dataclass
class Args:
    # Paths
    dataset_root: str = "data/chico"         # directory containing data/ and videos/
    policy_path: str = "lerobot/smolvla_base_video"
    out_path: str = "runs/chico_eval"

    # Episode selection
    chunk_id: int = 0
    episode_start: int = 0
    episode_end: int = -1            # -1 => all
    max_episodes: int = -1           # cap total episodes evaluated

    # Temporal stacking (past frames for context)
    temporal_window: int = 3
    temporal_stride: int = 2         # frames between stacked timesteps
    pad_mode: str = "edge"           # ["edge"] pad with earliest available

    # Prediction horizon (length of sequence the policy returns)
    pred_horizon: int = 10

    # Cameras to use (keys in info.features and video folder names)
    cams: Tuple[str, ...] = ("observation.images.cam_03",
                             "observation.images.cam_06",
                             "observation.images.cam_12")

    # Sampling granularity
    step_stride: int = 1             # slide start index by this many frames
    min_context: int = 0             # require at least this many frames before t (0 ok)

    # Device / misc
    device: str = "cuda"
    seed: int = 7
    assert_shapes: bool = True
    save_episode_csv: bool = True    # per-episode CSV of metrics
    save_jsonl: bool = True          # global JSONL with per-sample metrics

    # Task language (optional; mapped from task_index)
    use_task_language: bool = True

    # Optional: which key to pass horizon under (adjust to your policy if needed)
    horizon_key: str = "prediction_horizon"
    
    # Viz
    viz_enable: bool = True
    viz_cam: str = ""                 # 비우면 args.cams[0] 사용
    viz_panel_width: int = 480        # 우측 3D 패널 가로(px)
    viz_elev: float = 20.0            # 3D 카메라 고도
    viz_azim: float = -60.0           # 3D 카메라 방위


# ------------------------- Task language map ---------------------------
TASK_COMMANDS = [
    "Hold the metallic tile while the human hits it with a hammer.",                      # 0 Hammering
    "Place light pieces on the high shelf while avoiding the human arm.",                # 1 High shelf lifting
    "Place plastic pieces at the four table corners for the human to remove.",           # 2 Precision P&P
    "Place plastic pieces randomly on the table for the human to remove.",               # 3 Random P&P
    "Inspect the tile while the human polishes its border.",                             # 4 Surface polishing
    "Move the heavy floor tiles from the bay to the target location.",                   # 5 Heavy P&P
    "Move small light objects across the bench while working near the human arm.",       # 6 Light P&P
]

KUKA_LINKS = [
    [0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8]
]

# ----------------------------- Utils ----------------------------------
def _to_tensor_video(frames: List[np.ndarray], device: str) -> torch.Tensor:
    """
    frames: list length T of HxWx3 uint8
    return: [1, T, C, H, W] float32 in [0,1]
    """
    tlist = []
    for f in frames:
        if f.dtype != np.uint8:
            f = f.astype(np.uint8)
        x = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0  # [C,H,W]
        tlist.append(x)
    vid = torch.stack(tlist, dim=0)  # [T,C,H,W]
    return vid.unsqueeze(0).to(device=device, dtype=torch.float32)


def _to_tensor_state(states: List[np.ndarray], device: str) -> torch.Tensor:
    """
    states: list length T of [27] float arrays
    return: [1, T, 27]
    """
    t = torch.from_numpy(np.stack(states, axis=0)).float()  # [T,27]
    return t.unsqueeze(0).to(device=device, dtype=torch.float32)


def _index_or_edge(idx: int, n: int) -> int:
    if idx < 0:
        return 0
    if idx >= n:
        return n - 1
    return idx


def _stack_indices(cur: int, window: int, stride: int, length: int) -> List[int]:
    # indices relative to current index 'cur' (inclusive)
    rel = [-(window - 1 - i) * stride for i in range(window)]  # e.g., [-2s, -s, 0]
    idxs = [_index_or_edge(cur + r, length) for r in rel]
    return idxs


def _state27_to_9x3(arr: np.ndarray) -> np.ndarray:
    """[..., 27] -> [..., 9, 3]"""
    return arr.reshape(arr.shape[:-1] + (9, 3))


def _l2(a: np.ndarray, b: np.ndarray, axis=-1) -> np.ndarray:
    return np.linalg.norm(a - b, axis=axis)


def _seq_vel_acc(x: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    x: [H,9,3] positions in meters
    returns:
      vel: [H-1,9,3] m/s
      acc: [H-2,9,3] m/s^2
    """
    vel = (x[1:] - x[:-1]) * fps
    acc = (vel[1:] - vel[:-1]) * fps
    return vel, acc


def _metrics_for_sample(pred: np.ndarray, gt: np.ndarray, fps: float) -> Dict[str, float]:
    """
    pred, gt: [H,9,3] in meters
    """
    assert pred.shape == gt.shape
    H = pred.shape[0]

    # Per-frame per-joint 3D error
    err = _l2(pred, gt, axis=-1)  # [H,9]

    ade = float(err.mean())                     # mean over time and joints
    fde = float(err[-1].mean())                # final step mean over joints
    mpjpe = float(err.mean())                  # same numeric as ADE; explicit key

    out = {
        "ADE_3D_m": ade,
        "FDE_3D_m": fde,
        "MPJPE_m": mpjpe,
    }

    # Velocity / Accel RMSE
    if H >= 2:
        v_pred, a_pred = _seq_vel_acc(pred, fps)
        v_gt, a_gt = _seq_vel_acc(gt, fps)
        v_rmse = float(np.sqrt(np.mean((v_pred - v_gt) ** 2)))
        out["Vel_RMSE_mps"] = v_rmse
        if H >= 3:
            a_rmse = float(np.sqrt(np.mean((a_pred - a_gt) ** 2)))
            out["Acc_RMSE_mps2"] = a_rmse

    # Hit@τ
    for tau_cm, name in [(0.02, "Hit@2cm"), (0.05, "Hit@5cm")]:
        hit = (err <= tau_cm).mean()  # fraction over (H*9)
        out[name] = float(hit)

    return out


class EpisodeVideoReader:
    """
    Sequential video readers for cameras.
    Provides get_frame(idx) by decoding sequentially and caching.
    """
    def __init__(self, vid_paths: Dict[str, str]):
        self.readers = {}
        self.buffers = {}
        for k, p in vid_paths.items():
            self.readers[k] = imageio.get_reader(p, format="ffmpeg")
            self.buffers[k] = []

    def get_frame(self, cam_key: str, idx: int) -> np.ndarray:
        buf = self.buffers[cam_key]
        rd = self.readers[cam_key]
        # decode ahead if needed
        while len(buf) <= idx:
            try:
                frame = rd.get_next_data()
            except Exception:
                # if stream exhausted, repeat last
                if len(buf) == 0:
                    raise RuntimeError(f"No frames decoded for {cam_key}")
                frame = buf[-1]
            buf.append(frame)
        return buf[idx]

    def close(self):
        for r in self.readers.values():
            try:
                r.close()
            except Exception:
                pass


def _build_observation(
    imgs_by_cam: Dict[str, List[np.ndarray]],
    states_win: List[np.ndarray],
    device: str,
    task_text: Optional[str],
    horizon_key: str,
    H: int,
) -> Dict[str, torch.Tensor]:
    """
    imgs_by_cam: {cam_key: [Twin x H x W x 3]}
    states_win:  [Twin x 27]
    Adds horizon as observation[horizon_key] to tell policy how many steps to predict.
    """
    obs = {}
    for cam_key, frames in imgs_by_cam.items():
        obs[cam_key] = _to_tensor_video(frames, device)  # [1,T,C,H,W]
    obs["observation.state"] = _to_tensor_state(states_win, device)  # [1,T,27]
    if task_text:
        obs["task"] = task_text
    # pass horizon hint (edit the key if your policy expects a different name)
    obs[horizon_key] = torch.tensor([H], device=device, dtype=torch.int64)
    return obs


def _episode_paths(info: dict, root: pathlib.Path, chunk: int, epi: int, cams: Tuple[str, ...]) -> Tuple[pathlib.Path, Dict[str, str]]:
    # parquet path
    data_rel = info["data_path"].format(episode_chunk=chunk, episode_index=epi)
    pqt_path = root / data_rel
    # videos
    vid_paths = {}
    for cam_key in cams:
        video_key = cam_key # "observation.images.cam_03"
        vid_rel = info["video_path"].format(episode_chunk=chunk, video_key=video_key, episode_index=epi)
        vid_paths[cam_key] = str(root / vid_rel)
    return pqt_path, vid_paths


def _task_text_from_index(idx: int) -> str:
    if 0 <= idx < len(TASK_COMMANDS):
        return TASK_COMMANDS[idx]
    return ""


######### 3D Skeleton viz ##########

def _compute_bounds_3d(pred_seq: np.ndarray, gt_seq: np.ndarray, margin: float = 0.02):
    """
    pred_seq, gt_seq: [H,9,3] (meters)
    시퀀스 전체에서 x/y/z 최소~최대 구해 margin만큼 여유를 둠.
    """
    both = np.concatenate([pred_seq.reshape(-1,3), gt_seq.reshape(-1,3)], axis=0)
    mn = both.min(axis=0); mx = both.max(axis=0)
    # 퇴화 방지
    span = np.maximum(mx - mn, 1e-3)
    mn = mn - margin * span
    mx = mx + margin * span
    return mn, mx

def _render_skeleton_panel_3d(
    pred_9x3: np.ndarray, gt_9x3: np.ndarray,
    bounds: Tuple[np.ndarray, np.ndarray],
    panel_size: Tuple[int, int],
    elev: float, azim: float,
    links=KUKA_LINKS,
) -> np.ndarray:
    """
    한 프레임의 3D 패널을 그림.
    return: RGB uint8 [H, W, 3]
    """
    Hpx, Wpx = panel_size
    fig = plt.figure(figsize=(Wpx/100.0, Hpx/100.0), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elev, azim=azim)

    # 축 범위 고정 (시퀀스 전체 bounds)
    mn, mx = bounds
    ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1], mx[1]); ax.set_zlim(mn[2], mx[2])
    # 등비율
    span = mx - mn
    ax.set_box_aspect((span[0], span[1], span[2]))

    # 그리드/축 라벨은 지움(영상 패널 깔끔)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")

    # GT (green)
    for a,b in links:
        ax.plot([gt_9x3[a,0], gt_9x3[b,0]],
                [gt_9x3[a,1], gt_9x3[b,1]],
                [gt_9x3[a,2], gt_9x3[b,2]], color=(0,1,0), linewidth=2)
    ax.scatter(gt_9x3[:,0], gt_9x3[:,1], gt_9x3[:,2], color=(0,1,0), s=12)

    # Pred (red)
    for a,b in links:
        ax.plot([pred_9x3[a,0], pred_9x3[b,0]],
                [pred_9x3[a,1], pred_9x3[b,1]],
                [pred_9x3[a,2], pred_9x3[b,2]], color=(1,0,0), linewidth=2, alpha=0.9)
    ax.scatter(pred_9x3[:,0], pred_9x3[:,1], pred_9x3[:,2], color=(1,0,0), s=12)

    # 캔버스 → numpy
    canvas = FigureCanvas(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())[:, :, :3]  # RGBA -> RGB
    plt.close(fig)
    return buf

def _make_viz_clip_3d(
    reader: 'EpisodeVideoReader',
    cam_key: str,
    pred_seq_9x3: np.ndarray,  # [H,9,3]
    gt_seq_9x3: np.ndarray,    # [H,9,3]
    t0: int,                   # pred[0] ↔ frame t0+1
    fps: float,
    out_path: pathlib.Path,
    panel_w: int,
    elev: float,
    azim: float,
):
    Hseq = pred_seq_9x3.shape[0]
    # 기준 프레임 사이즈
    fr0 = reader.get_frame(cam_key, t0+1)  # RGB
    cam_h, cam_w = fr0.shape[0], fr0.shape[1]
    panel_h, panel_w = cam_h, panel_w

    # 시퀀스 공통 bounds
    bounds = _compute_bounds_3d(pred_seq_9x3, gt_seq_9x3, margin=0.05)

    writer = imageio.get_writer(str(out_path), fps=fps)
    try:
        for k in range(Hseq):
            fr = reader.get_frame(cam_key, t0 + 1 + k)  # RGB
            panel_rgb = _render_skeleton_panel_3d(
                pred_9x3=pred_seq_9x3[k],
                gt_9x3=gt_seq_9x3[k],
                bounds=bounds,
                panel_size=(panel_h, panel_w),
                elev=elev, azim=azim,
            )
            # 사이즈 보정 및 합치기
            if fr.shape[0] != cam_h:
                fr = cv2.resize(fr, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
            if panel_rgb.shape[0] != panel_h or panel_rgb.shape[1] != panel_w:
                panel_rgb = cv2.resize(panel_rgb, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

            combo = np.concatenate([fr, panel_rgb], axis=1)  # [H, W+panel_w, 3]
            writer.append_data(combo)
    finally:
        writer.close()

#################################

def evaluate(args: Args) -> None:
    logging.basicConfig(level=logging.INFO)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = pathlib.Path(args.dataset_root)
    info_json_path = root / "meta" / "info.json"
    with open(info_json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    fps = float(info.get("fps", 25.0))
    total_episodes = int(info.get("total_episodes", 0))

    # Episode range
    e0 = max(0, args.episode_start)
    e1 = total_episodes if args.episode_end < 0 else min(total_episodes, args.episode_end)
    ep_indices = list(range(e0, e1))
    if args.max_episodes > 0:
        ep_indices = ep_indices[: args.max_episodes]
    if len(ep_indices) == 0:
        logging.info("No episodes selected.")
        return
    logging.info(f"Evaluating episodes: {ep_indices[0]} .. {ep_indices[-1]} (count={len(ep_indices)})")

    # Load policy
    policy = SmolVLAVideoPolicy.from_pretrained(args.policy_path)
    policy.to(args.device)
    policy.eval()

    out_path = pathlib.Path(args.out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_fp = None
    jsonl_fp_summary = None
    if args.save_jsonl:
        jsonl_fp = open(out_path / "eval_results.jsonl", "w", encoding="utf-8")
        jsonl_fp_summary = open(out_path / "eval_results_summary.jsonl", "w", encoding="utf-8")

    # Global accumulators
    agg_keys = ["ADE_3D_m", "FDE_3D_m", "MPJPE_m", "Vel_RMSE_mps", "Acc_RMSE_mps2", "Hit@2cm", "Hit@5cm"]
    global_sums = {k: 0.0 for k in agg_keys}
    global_cnt = 0

    for epi in tqdm(ep_indices, desc="Episodes"):
        pqt_path, vid_paths = _episode_paths(info, root, args.chunk_id, epi, args.cams)
        if not pqt_path.exists():
            logging.warning(f"Missing parquet: {pqt_path}")
            continue
        miss = [k for k, v in vid_paths.items() if not os.path.exists(v)]
        if miss:
            logging.warning(f"Missing videos for episode {epi}: {miss}")
            continue

        # Load parquet
        df = pd.read_parquet(pqt_path)
        assert "observation.state" in df.columns, "Parquet missing observation.state"
        states = np.stack(df["observation.state"].to_numpy(), axis=0).astype(np.float32)  # [N,27]
        N = states.shape[0]

        # Task language
        task_text = ""
        if args.use_task_language and "task_index" in df.columns:
            t_idx = int(df["task_index"].iloc[0])
            task_text = _task_text_from_index(t_idx)

        # Open videos
        reader = EpisodeVideoReader(vid_paths)

        # Per-episode accumulators
        ep_recs = []
        ep_sums = {k: 0.0 for k in agg_keys}
        ep_cnt = 0

        # Iterate starting indices
        Twin = args.temporal_window
        stride = args.temporal_stride
        H = args.pred_horizon

        t_min = args.min_context
        t_max = N - 1 - H  # need H future frames
        t0_mid = (t_min + t_max) // 2 if t_max >= t_min else -1
        saved_viz = False
        
        if t_max < t_min:
            logging.warning(f"Episode {epi}: too short (N={N}) for horizon H={H}")
            reader.close()
            continue

        for t0 in tqdm(range(t_min, t_max + 1, args.step_stride), desc="Time Steps", leave=False):
            # Build context indices and observation
            idxs = _stack_indices(t0, Twin, stride, N)
            imgs_by_cam = {}
            for cam_key in args.cams:
                frames = [reader.get_frame(cam_key, j) for j in idxs]
                imgs_by_cam[cam_key] = frames
            states_win = [states[j] for j in idxs]

            observation = _build_observation(
                imgs_by_cam=imgs_by_cam,
                states_win=states_win,
                device=args.device,
                task_text=task_text if args.use_task_language else None,
                horizon_key=args.horizon_key,
                H=H,
            )

            # Query model for H-step future states (sequence)
            with torch.inference_mode():
                action_tensor = policy.predict_action_chunk(observation)  # [1,H,27]
            if isinstance(action_tensor, torch.Tensor):
                action_tensor = action_tensor.detach().cpu().numpy()
            action_tensor = np.asarray(action_tensor)
            if action_tensor.ndim == 3 and action_tensor.shape[0] == 1:
                action_tensor = action_tensor[0]                # [H,27]
            if action_tensor.shape[0] > H:
                action_tensor = action_tensor[:H]
            if action_tensor.ndim != 2 or action_tensor.shape[1] != 27:
                raise ValueError(f"Policy output shape expected [H,27] or [1,H,27], got {action_tensor.shape}")

            pred27 = action_tensor                       # [H,27]
            gt27 = states[t0 + 1 : t0 + 1 + H]  # [H,27]

            # reshape to [H,9,3]
            pred = _state27_to_9x3(pred27)
            gt = _state27_to_9x3(gt27)

            rec = _metrics_for_sample(pred, gt, fps)
            rec_out = {"episode": int(epi), "t0": int(t0), **rec}
            ep_recs.append(rec_out)

            # accumulate
            for k in agg_keys:
                if k in rec:
                    ep_sums[k] += rec[k]
            ep_cnt += 1

            # JSONL (per-sample)
            if jsonl_fp is not None:
                jsonl_fp.write(json.dumps(rec_out) + "\n")
                jsonl_fp.flush()
            
            # === 3D 비주얼라이즈 (에피소드당 1회, 중앙 시점) ===
            if args.viz_enable and (not saved_viz) and (t0 == t0_mid):
                viz_cam = args.viz_cam if args.viz_cam else args.cams[0]
                cam_short = viz_cam.split(".")[-1]
                viz_path = out_path / f"episode_{epi:06d}_t{t0:06d}_{cam_short}_pred_vs_gt_3d.mp4"
                _make_viz_clip_3d(
                    reader=reader,
                    cam_key=viz_cam,
                    pred_seq_9x3=pred,
                    gt_seq_9x3=gt,
                    t0=t0,
                    fps=fps,
                    out_path=viz_path,
                    panel_w=args.viz_panel_width,
                    elev=args.viz_elev,
                    azim=args.viz_azim,
                )
                logging.info(f"[Episode {epi}] Saved 3D viz: {viz_path}")
                saved_viz = True

        # Episode summary
        if ep_cnt > 0:
            ep_avg = {k: (ep_sums[k] / ep_cnt) if ep_cnt > 0 else float("nan") for k in agg_keys}
            logging.info(
                f"[Episode {epi}] samples={ep_cnt} "
                + " ".join([f"{k}={ep_avg[k]:.4f}" for k in ["ADE_3D_m", "FDE_3D_m", "MPJPE_m", "Hit@2cm", "Hit@5cm"]])
            )
            
            # JSONL per episode summary
            episode_summary = {"type": "episode_summary", "episode": int(epi), "samples": ep_cnt, **ep_avg}
            if jsonl_fp is not None:
                jsonl_fp.write(json.dumps(episode_summary) + "\n")
                jsonl_fp.flush()
            if jsonl_fp_summary is not None:
                jsonl_fp_summary.write(json.dumps(episode_summary) + "\n")
                jsonl_fp_summary.flush()

            # Save CSV per episode
            if args.save_episode_csv:
                df_out = pd.DataFrame(ep_recs)
                df_out.to_csv(out_path / f"episode_{epi:06d}_metrics.csv", index=False)

            # Global accumulate (episode-averaged)
            for k in agg_keys:
                v = ep_avg[k]
                if not math.isnan(v):
                    global_sums[k] += v
            global_cnt += 1

        reader.close()

    # Final summary
    if global_cnt > 0:
        global_avg = {k: global_sums[k] / global_cnt for k in agg_keys}
        logging.info("--- Overall (episode-averaged) ---")
        for k, v in global_avg.items():
            logging.info(f"{k}: {v:.6f}")
        # Save final JSON
        summary = {"type": "overall_summary", "episodes": global_cnt, **global_avg}
        with open(out_path / "overall_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if jsonl_fp is not None:
            jsonl_fp.write(json.dumps(summary) + "\n")
            jsonl_fp.flush()
            jsonl_fp.close()
        if jsonl_fp_summary is not None:
            jsonl_fp_summary.write(json.dumps(summary) + "\n")
            jsonl_fp_summary.flush()
            jsonl_fp_summary.close()
    else:
        logging.info("No episodes evaluated.")


def _main():
    if USE_DRACCUS:
        @draccus.wrap()
        def _wrapped(args: Args):
            evaluate(args)
        _wrapped()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset_root", type=str, required=True)
        parser.add_argument("--policy_path", type=str, required=True)
        parser.add_argument("--out_path", type=str, default="runs/chico_eval")
        parser.add_argument("--chunk_id", type=int, default=0)
        parser.add_argument("--episode_start", type=int, default=0)
        parser.add_argument("--episode_end", type=int, default=-1)
        parser.add_argument("--max_episodes", type=int, default=-1)
        parser.add_argument("--temporal_window", type=int, default=3)
        parser.add_argument("--temporal_stride", type=int, default=2)
        parser.add_argument("--pred_horizon", type=int, default=10)
        parser.add_argument("--step_stride", type=int, default=1)
        parser.add_argument("--min_context", type=int, default=0)
        parser.add_argument("--device", type=str, default="cuda")
        parser.add_argument("--use_task_language", action="store_true")
        parser.add_argument("--cams", type=str, nargs="+",
                            default=["observation.images.cam_03", "observation.images.cam_06", "observation.images.cam_12"])
        parser.add_argument("--horizon_key", type=str, default="prediction_horizon")
        parser.add_argument("--viz_enable", action="store_true")
        parser.add_argument("--viz_cam", type=str, default="")
        parser.add_argument("--viz_panel_width", type=int, default=480)
        parser.add_argument("--viz_elev", type=float, default=20.0)
        parser.add_argument("--viz_azim", type=float, default=-60.0)

        args_ns = parser.parse_args()
        args = Args(
            dataset_root=args_ns.dataset_root,
            policy_path=args_ns.policy_path,
            out_path=args_ns.out_path,
            chunk_id=args_ns.chunk_id,
            episode_start=args_ns.episode_start,
            episode_end=args_ns.episode_end,
            max_episodes=args_ns.max_episodes,
            temporal_window=args_ns.temporal_window,
            temporal_stride=args_ns.temporal_stride,
            pred_horizon=args_ns.pred_horizon,
            step_stride=args_ns.step_stride,
            min_context=args_ns.min_context,
            device=args_ns.device,
            use_task_language=args_ns.use_task_language,
            cams=tuple(args_ns.cams),
            horizon_key=args_ns.horizon_key,
            viz_enable=args_ns.viz_enable,
            viz_cam=args_ns.viz_cam,
            viz_panel_width=args_ns.viz_panel_width,
            viz_elev=args_ns.viz_elev,
            viz_azim=args_ns.viz_azim,
        )
        evaluate(args)


if __name__ == "__main__":
    _main()
