#!/usr/bin/env python3
"""
CHICO trajectory prediction evaluation for SmolVLAVideo.

- policy select_action/predict_action_chunk returns future states:
    [H, 27] or [1, H, 27], where 27 = 9 keypoints * 3D (meters).
- Metrics per-sample (next-only):
    ADE-3D, FDE-3D, MPJPE, Velocity RMSE, Accel RMSE, Hit@{2cm,5cm}.
- Multi-view frames + past state stacked as [1,T,C,H,W] / [1,T,27].
- NEW: Aggregate overlapping predictions across all t0 → one full-length
  predicted skeleton sequence; save a full-length 3D viz MP4.

Usage:
  python eval_CHICO_video.py \
      --dataset_root /path/to/chico_root \
      --policy_path /path/to/checkpoint_or_hub_id \
      --pred_horizon 10 \
      --temporal_window 3 --temporal_stride 2 \
      --out_path runs/chico_eval
      
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_CHICO_video2_split.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_trainset_b32_o2s5/checkpoints/002000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot_skeleton_split --out_path=outputs_eval/smolvlavideo_so100_trained/chico_valset_b32_o2s5_22k_nactionstep50 --temporal_window=2 --temporal_stride=5 --pred_horizon=50 --split_name=val
"""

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

import os
os.environ.setdefault("MPLBACKEND", "Agg")     # matplotlib: GUI 미사용
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # Qt: 오프스크린
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")    # GLX 피하기(옵션)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")     # 잡로그 억제(옵션)
os.environ.setdefault("NUMEXPR_MAX_THREADS", "8")      # 과한 쓰레딩 억제(옵션)

import matplotlib as mpl
mpl.use("Agg")  # safety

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
from lerobot.policies.smolvlavideo.modeling_smolvlavideo import SmolVLAVideoPolicy

# ----------------------------- Args -----------------------------------
@dataclasses.dataclass
class Args:
    # Paths
    dataset_root: str = "data/chico"         # directory containing data/ and videos/
    policy_path: str = "lerobot/smolvla_base_video"
    out_path: str = "runs/chico_eval"
    
    # Split
    split_name: str = ""                     # optional split name from meta/splits.json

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
    save_jsonl: bool = True          # global JSONL of per-sample metrics

    # Task language (optional; mapped from task_index)
    use_task_language: bool = True

    # Horizon hint key (if your policy uses it)
    horizon_key: str = "prediction_horizon"

    # ============== Visualization options ==============
    # One mid-clip viz (kept; optional)
    viz_enable: bool = True
    viz_cam: str = ""                 # empty -> args.cams[0]
    viz_panel_width: int = 480        # right 3D panel width
    viz_elev: float = 20.0
    viz_azim: float = -60.0

    # ============== Full-episode aggregation & viz ==============
    full_viz_enable: bool = True
    full_viz_cam: str = ""            # empty -> args.cams[0]

    # Aggregation mode: exp | linear | avg | topk
    aggregate_mode: str = "exp"
    aggregate_half_life: float = 3.0  # for exp (frames)
    aggregate_topk: int = 3           # for topk
    # clamp extremely small weights to 0 for stability
    aggregate_weight_eps: float = 1e-6


# ------------------------- Task language map ---------------------------
TASK_COMMANDS = [
    "Hold the metallic tile while the human hits it with a hammer.",
    "Place light pieces on the high shelf while avoiding the human arm.",
    "Place plastic pieces at the four table corners for the human to remove.",
    "Place plastic pieces randomly on the table for the human to remove.",
    "Inspect the tile while the human polishes its border.",
    "Move the heavy floor tiles from the bay to the target location.",
    "Move small light objects across the bench while working near the human arm.",
]

# ------------------------- KUKA skeleton links ------------------------
KUKA_LINKS = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8]]

# ----------------------------- Utils ----------------------------------
def _to_tensor_video(frames: List[np.ndarray], device: str) -> torch.Tensor:
    tlist = []
    for f in frames:
        if f.dtype != np.uint8:
            f = f.astype(np.uint8)
        x = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
        tlist.append(x)
    vid = torch.stack(tlist, dim=0)
    return vid.unsqueeze(0).to(device=device, dtype=torch.float32)

def _to_tensor_state(states: List[np.ndarray], device: str) -> torch.Tensor:
    t = torch.from_numpy(np.stack(states, axis=0)).float()
    return t.unsqueeze(0).to(device=device, dtype=torch.float32)

def _index_or_edge(idx: int, n: int) -> int:
    if idx < 0:
        return 0
    if idx >= n:
        return n - 1
    return idx

def _stack_indices(cur: int, window: int, stride: int, length: int) -> List[int]:
    rel = [-(window - 1 - i) * stride for i in range(window)]
    idxs = [_index_or_edge(cur + r, length) for r in rel]
    return idxs

def _state27_to_9x3(arr: np.ndarray) -> np.ndarray:
    return arr.reshape(arr.shape[:-1] + (9, 3))

def _l2(a: np.ndarray, b: np.ndarray, axis=-1) -> np.ndarray:
    return np.linalg.norm(a - b, axis=axis)

def _seq_vel_acc(x: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    vel = (x[1:] - x[:-1]) * fps
    acc = (vel[1:] - vel[:-1]) * fps
    return vel, acc

def _metrics_for_sample(pred: np.ndarray, gt: np.ndarray, fps: float) -> Dict[str, float]:
    assert pred.shape == gt.shape
    H = pred.shape[0]
    err = _l2(pred, gt, axis=-1)  # [H,9]
    ade = float(err.mean())
    fde = float(err[-1].mean())
    mpjpe = float(err.mean())
    out = {"ADE_3D_m": ade, "FDE_3D_m": fde, "MPJPE_m": mpjpe}
    if H >= 2:
        v_pred, a_pred = _seq_vel_acc(pred, fps)
        v_gt, a_gt = _seq_vel_acc(gt, fps)
        out["Vel_RMSE_mps"] = float(np.sqrt(np.mean((v_pred - v_gt) ** 2)))
        if H >= 3:
            out["Acc_RMSE_mps2"] = float(np.sqrt(np.mean((a_pred - a_gt) ** 2)))
    for tau, name in [(0.02, "Hit@2cm"), (0.05, "Hit@5cm")]:
        out[name] = float((err <= tau).mean())
    return out

class EpisodeVideoReader:
    def __init__(self, vid_paths: Dict[str, str]):
        self.readers = {}
        self.buffers = {}
        for k, p in vid_paths.items():
            self.readers[k] = imageio.get_reader(p, format="ffmpeg")
            self.buffers[k] = []
    def get_frame(self, cam_key: str, idx: int) -> np.ndarray:
        buf = self.buffers[cam_key]
        rd = self.readers[cam_key]
        while len(buf) <= idx:
            try:
                frame = rd.get_next_data()
            except Exception:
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

def _build_observation(imgs_by_cam: Dict[str, List[np.ndarray]],
                       states_win: List[np.ndarray],
                       device: str,
                       task_text: Optional[str],
                       horizon_key: str,
                       H: int) -> Dict[str, torch.Tensor]:
    obs = {}
    for cam_key, frames in imgs_by_cam.items():
        obs[cam_key] = _to_tensor_video(frames, device)
    obs["observation.state"] = _to_tensor_state(states_win, device)
    if task_text:
        obs["task"] = task_text
    obs[horizon_key] = torch.tensor([H], device=device, dtype=torch.int64)
    return obs

def _episode_paths(info: dict, root: pathlib.Path, chunk: int, epi: int, cams: Tuple[str, ...]) -> Tuple[pathlib.Path, Dict[str, str]]:
    data_rel = info["data_path"].format(episode_chunk=chunk, episode_index=epi)
    pqt_path = root / data_rel
    vid_paths = {}
    for cam_key in cams:
        video_key = cam_key# .split(".")[-1]  # "observation.images.cam_06"
        vid_rel = info["video_path"].format(episode_chunk=chunk, video_key=video_key, episode_index=epi)
        vid_paths[cam_key] = str(root / vid_rel)
    return pqt_path, vid_paths

def _task_text_from_index(idx: int) -> str:
    if 0 <= idx < len(TASK_COMMANDS):
        return TASK_COMMANDS[idx]
    return ""

# ---------------------- 3D rendering helpers --------------------------
def _compute_bounds_3d(pred_seq: np.ndarray, gt_seq: np.ndarray, margin: float = 0.02):
    both = np.concatenate([pred_seq.reshape(-1,3), gt_seq.reshape(-1,3)], axis=0)
    mn = both.min(axis=0); mx = both.max(axis=0)
    span = np.maximum(mx - mn, 1e-3)
    mn = mn - margin * span
    mx = mx + margin * span
    return mn, mx

def _render_skeleton_panel_3d(pred_9x3: np.ndarray, gt_9x3: np.ndarray,
                              bounds: Tuple[np.ndarray, np.ndarray],
                              panel_size: Tuple[int, int],
                              elev: float, azim: float,
                              links=KUKA_LINKS) -> np.ndarray:
    Hpx, Wpx = panel_size
    fig = plt.figure(figsize=(Wpx/100.0, Hpx/100.0), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elev, azim=azim)
    mn, mx = bounds
    ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1], mx[1]); ax.set_zlim(mn[2], mx[2])
    span = mx - mn
    ax.set_box_aspect((span[0], span[1], span[2]))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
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
    canvas = FigureCanvas(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return buf

def _make_full_viz_clip_3d(reader: 'EpisodeVideoReader',
                           cam_key: str,
                           pred_full_9x3: np.ndarray,   # [T,9,3]
                           gt_full_9x3: np.ndarray,     # [T,9,3]
                           t_start: int,                # usually 1
                           fps: float,
                           out_path: pathlib.Path,
                           panel_w: int,
                           elev: float,
                           azim: float):
    assert pred_full_9x3.shape == gt_full_9x3.shape
    T = pred_full_9x3.shape[0]
    fr0 = reader.get_frame(cam_key, t_start)  # RGB at first evaluated frame
    cam_h, cam_w = fr0.shape[0], fr0.shape[1]
    panel_h, panel_w = cam_h, panel_w
    bounds = _compute_bounds_3d(pred_full_9x3, gt_full_9x3, margin=0.05)
    writer = imageio.get_writer(str(out_path), fps=fps)
    try:
        for i in range(T):
            t = t_start + i
            fr = reader.get_frame(cam_key, t)
            panel_rgb = _render_skeleton_panel_3d(
                pred_9x3=pred_full_9x3[i],
                gt_9x3=gt_full_9x3[i],
                bounds=bounds,
                panel_size=(panel_h, panel_w),
                elev=elev, azim=azim,
            )
            if fr.shape[0] != cam_h:
                fr = cv2.resize(fr, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
            if panel_rgb.shape[0] != panel_h or panel_rgb.shape[1] != panel_w:
                panel_rgb = cv2.resize(panel_rgb, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
            combo = np.concatenate([fr, panel_rgb], axis=1)
            writer.append_data(combo)
    finally:
        writer.close()

# --------------------------- Aggregation -------------------------------
def _horizon_weight(k: int, H: int, mode: str, half_life: float, topk: int) -> float:
    # k: 1..H (1 means t0+1)
    if mode == "avg":
        return 1.0
    elif mode == "linear":
        return float(H - k + 1)
    elif mode == "topk":
        return 1.0 if k <= topk else 0.0
    # default exp
    lam = math.log(2) / max(half_life, 1e-6)
    return float(math.exp(-lam * k))

# ------------------------------ Eval ----------------------------------
def evaluate(args: Args) -> None:
    logging.basicConfig(level=logging.INFO)
    np.random.seed(args.seed); torch.manual_seed(args.seed)

    root = pathlib.Path(args.dataset_root)
    info_json_path = root / "meta" / "info.json"
    with open(info_json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    fps = float(info.get("fps", 25.0))
    total_episodes = int(info.get("total_episodes", 0))

    # 1) split_name 우선
    ep_indices = None
    if getattr(args, "split_name", ""):
        splits_path = root / "meta" / "splits.json"
        if splits_path.exists():
            with open(splits_path, "r", encoding="utf-8") as sf:
                sp = json.load(sf)
            ep_indices = sp.get("episodes", {}).get(args.split_name)
            if not ep_indices:
                logging.warning(f"Split '{args.split_name}' not found or empty in {splits_path}. Falling back to range.")
        else:
            logging.warning(f"No splits.json at {splits_path}. Falling back to range.")

    # 2) 기본 범위 선택(기존 로직)
    if not ep_indices:
        e0 = max(0, args.episode_start)
        e1 = total_episodes if args.episode_end < 0 else min(total_episodes, args.episode_end)
        ep_indices = list(range(e0, e1))
    
    if args.max_episodes > 0:
        ep_indices = ep_indices[: args.max_episodes]
    if not ep_indices:
        logging.info("No episodes selected."); return
    logging.info(f"Evaluating episodes: {ep_indices[0]} .. {ep_indices[-1]} (count={len(ep_indices)})")

    policy = SmolVLAVideoPolicy.from_pretrained(args.policy_path)
    policy.to(args.device); policy.eval()

    out_path = pathlib.Path(args.out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_fp = open(out_path / "eval_results.jsonl", "w", encoding="utf-8") if args.save_jsonl else None
    jsonl_fp_summary = open(out_path / "eval_results_summary.jsonl", "w", encoding="utf-8") if args.save_jsonl else None

    agg_keys = ["ADE_3D_m", "FDE_3D_m", "MPJPE_m", "Vel_RMSE_mps", "Acc_RMSE_mps2", "Hit@2cm", "Hit@5cm"]
    global_sums = {k: 0.0 for k in agg_keys}; global_cnt = 0

    for epi in tqdm(ep_indices, desc="Episodes"):
        pqt_path, vid_paths = _episode_paths(info, root, args.chunk_id, epi, args.cams)
        if not pqt_path.exists():
            logging.warning(f"Missing parquet: {pqt_path}"); continue
        miss = [k for k, v in vid_paths.items() if not os.path.exists(v)]
        if miss:
            logging.warning(f"Missing videos for episode {epi}: {miss}"); continue

        df = pd.read_parquet(pqt_path)
        assert "observation.state" in df.columns, "Parquet missing observation.state"
        states = np.stack(df["observation.state"].to_numpy(), axis=0).astype(np.float32)  # [N,27]
        N = states.shape[0]

        task_text = ""
        if args.use_task_language and "task_index" in df.columns:
            task_text = _task_text_from_index(int(df["task_index"].iloc[0]))

        reader = EpisodeVideoReader(vid_paths)

        ep_recs = []; ep_sums = {k: 0.0 for k in agg_keys}; ep_cnt = 0

        Twin, stride, H = args.temporal_window, args.temporal_stride, args.pred_horizon
        t_min = args.min_context
        t_max = N - 1 - H  # need future frames t0+1 .. t0+H
        if t_max < t_min:
            logging.warning(f"Episode {epi}: too short (N={N}) for H={H}")
            reader.close(); continue

        # -------- Aggregation buffers (for full-video) --------
        pred_sum = np.zeros((N, 27), dtype=np.float64)
        weight_sum = np.zeros((N,), dtype=np.float64)
        contrib_count = np.zeros((N,), dtype=np.int32)
        eff_k_sum = np.zeros((N,), dtype=np.float64)

        # Midpoint single-clip (optional)
        t0_mid = (t_min + t_max) // 2
        saved_mid_viz = False

        for t0 in tqdm(range(t_min, t_max + 1, args.step_stride), desc="Time Steps", leave=False):
            idxs = _stack_indices(t0, Twin, stride, N)
            imgs_by_cam = {}
            for cam_key in args.cams:
                imgs_by_cam[cam_key] = [reader.get_frame(cam_key, j) for j in idxs]
            states_win = [states[j] for j in idxs]

            observation = _build_observation(
                imgs_by_cam=imgs_by_cam,
                states_win=states_win,
                device=args.device,
                task_text=task_text if args.use_task_language else None,
                horizon_key=args.horizon_key,
                H=H,
            )

            # Try predict_action_chunk; fallback to select_action
            with torch.inference_mode():
                if hasattr(policy, "predict_action_chunk"):
                    action_tensor = policy.predict_action_chunk(observation)
                else:
                    action_tensor = policy.select_action(observation)
            a = action_tensor.detach().cpu().numpy() if isinstance(action_tensor, torch.Tensor) else np.asarray(action_tensor)
            if a.ndim == 3 and a.shape[0] == 1:
                a = a[0]
            if a.shape[0] > H: a = a[:H]
            if a.ndim != 2 or a.shape[1] != 27:
                raise ValueError(f"Policy output shape expected [H,27]/[1,H,27], got {a.shape}")

            pred27 = a                               # [H,27], pred[k-1] ↔ t0+k
            gt27 = states[t0 + 1 : t0 + 1 + H]       # [H,27]
            pred = _state27_to_9x3(pred27); gt = _state27_to_9x3(gt27)

            # --- metrics for this sample (sequence) ---
            rec = _metrics_for_sample(pred, gt, fps)
            rec_out = {"episode": int(epi), "t0": int(t0), **rec}
            ep_recs.append(rec_out)
            for k in agg_keys:
                if k in rec: ep_sums[k] += rec[k]
            ep_cnt += 1
            if jsonl_fp is not None:
                jsonl_fp.write(json.dumps(rec_out) + "\n"); jsonl_fp.flush()

            # --- aggregation into per-frame targets t=t0+1..t0+H ---
            for k_step in range(1, H + 1):
                t = t0 + k_step
                if t >= N: break
                w = _horizon_weight(k_step, H, args.aggregate_mode, args.aggregate_half_life, args.aggregate_topk)
                if w <= args.aggregate_weight_eps:  # ignore tiny weights
                    continue
                pred_sum[t] += w * pred27[k_step - 1]
                weight_sum[t] += w
                contrib_count[t] += 1
                eff_k_sum[t] += w * k_step

            # --- optional: one mid-clip viz (as before), now 3D ---
            if args.viz_enable and (not saved_mid_viz) and (t0 == t0_mid):
                viz_cam = args.viz_cam if args.viz_cam else args.cams[0]
                cam_short = viz_cam.split(".")[-1]
                mid_video_path = out_path / "videos_mid_prediction"
                mid_video_path.mkdir(parents=True, exist_ok=True)
                viz_path = mid_video_path / f"episode_{epi:06d}_t{t0:06d}_{cam_short}_pred_vs_gt_3d.mp4"
                _make_full_viz_clip_3d(  # reuse full renderer for H frames only
                    reader=reader,
                    cam_key=viz_cam,
                    pred_full_9x3=pred,   # [H,9,3]
                    gt_full_9x3=gt,       # [H,9,3]
                    t_start=t0+1,
                    fps=fps,
                    out_path=viz_path,
                    panel_w=args.viz_panel_width,
                    elev=args.viz_elev,
                    azim=args.viz_azim,
                )
                logging.info(f"[Episode {epi}] Saved mid 3D viz: {viz_path}")
                saved_mid_viz = True

        # Episode summary (per-sample averages)
        if ep_cnt > 0:
            ep_avg = {k: (ep_sums[k] / ep_cnt) for k in agg_keys}
            logging.info(f"[Episode {epi}] samples={ep_cnt} " +
                         " ".join([f"{k}={ep_avg[k]:.4f}" for k in ["ADE_3D_m","FDE_3D_m","MPJPE_m","Hit@2cm","Hit@5cm"]]))
            episode_summary = {"type": "episode_summary", "episode": int(epi), "samples": ep_cnt, **ep_avg}
            if jsonl_fp is not None:
                jsonl_fp.write(json.dumps(episode_summary) + "\n"); jsonl_fp.flush()
            if jsonl_fp_summary is not None:
                jsonl_fp_summary.write(json.dumps(episode_summary) + "\n"); jsonl_fp_summary.flush()
            if args.save_episode_csv:
                per_episode_path = out_path / "per_episode_csv"
                per_episode_path.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ep_recs).to_csv(per_episode_path / f"episode_{epi:06d}_metrics.csv", index=False)
            for k in agg_keys:
                global_sums[k] += ep_avg[k]
            global_cnt += 1

        # ---------------- Full-episode aggregated prediction ----------------
        # valid frames we predicted for: t in [1 .. N-1]
        t_start = 1
        t_end = N - 1
        valid_mask = (weight_sum[t_start:t_end+1] > 0)
        if valid_mask.any() and args.full_viz_enable:
            # build aggregated sequence
            agg_pred27 = np.zeros((t_end - t_start + 1, 27), dtype=np.float32)
            for i, t in enumerate(range(t_start, t_end + 1)):
                if weight_sum[t] > 0:
                    agg_pred27[i] = (pred_sum[t] / weight_sum[t]).astype(np.float32)
                else:
                    # fallback: copy previous or GT to avoid black frames
                    agg_pred27[i] = states[t]  # GT fallback
            agg_pred = _state27_to_9x3(agg_pred27)   # [T,9,3]
            gt_full = _state27_to_9x3(states[t_start:t_end+1])

            # episode-level metrics over full sequence
            full_metrics = _metrics_for_sample(agg_pred, gt_full, fps)
            # save per-episode aggregated metrics json
            per_episode_weighted_path = out_path / "per_episode_weighted"
            per_episode_weighted_path.mkdir(parents=True, exist_ok=True)
            with open(per_episode_weighted_path / f"episode_{epi:06d}_aggregated_metrics.json", "w", encoding="utf-8") as fjs:
                json.dump({
                    "type": "aggregated_full_sequence",
                    "episode": int(epi),
                    "frames": int(t_end - t_start + 1),
                    "contributors_mean": float(contrib_count[t_start:t_end+1][valid_mask].mean()),
                    "effective_k_mean": float((eff_k_sum[t_start:t_end+1][valid_mask] / np.maximum(weight_sum[t_start:t_end+1][valid_mask], 1e-9)).mean()),
                    **full_metrics
                }, fjs, indent=2)

            # render full 3D viz mp4
            viz_cam_full = args.full_viz_cam if args.full_viz_cam else args.cams[0]
            cam_short = viz_cam_full.split(".")[-1]
            full_video_path = out_path / "videos_full_aggregated"
            full_video_path.mkdir(parents=True, exist_ok=True)
            viz_full_path = full_video_path / f"episode_{epi:06d}_full_{cam_short}_pred_vs_gt_3d.mp4"
            _make_full_viz_clip_3d(
                reader=reader,
                cam_key=viz_cam_full,
                pred_full_9x3=agg_pred,     # [T,9,3]
                gt_full_9x3=gt_full,        # [T,9,3]
                t_start=t_start,
                fps=fps,
                out_path=viz_full_path,
                panel_w=args.viz_panel_width,
                elev=args.viz_elev,
                azim=args.viz_azim,
            )
            logging.info(f"[Episode {epi}] Saved FULL 3D viz: {viz_full_path}")

        reader.close()

    # Final overall
    if global_cnt > 0:
        global_avg = {k: global_sums[k] / global_cnt for k in agg_keys}
        logging.info("--- Overall (episode-averaged) ---")
        for k, v in global_avg.items(): logging.info(f"{k}: {v:.6f}")
        summary = {"type": "overall_summary", "episodes": global_cnt, **global_avg}
        with open(out_path / "overall_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if jsonl_fp is not None:
            jsonl_fp.write(json.dumps(summary) + "\n"); jsonl_fp.flush(); jsonl_fp.close()
        if jsonl_fp_summary is not None:
            jsonl_fp_summary.write(json.dumps(summary) + "\n"); jsonl_fp_summary.flush(); jsonl_fp_summary.close()
    else:
        logging.info("No episodes evaluated.")

# ------------------------------ Main ----------------------------------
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
        # viz
        parser.add_argument("--viz_enable", type=bool, default=True)
        parser.add_argument("--viz_cam", type=str, default="")
        parser.add_argument("--viz_panel_width", type=int, default=480)
        parser.add_argument("--viz_elev", type=float, default=20.0)
        parser.add_argument("--viz_azim", type=float, default=-60.0)
        # full viz & aggregation
        parser.add_argument("--full_viz_enable", type=bool, default=True)
        parser.add_argument("--full_viz_cam", type=str, default="")
        parser.add_argument("--aggregate_mode", type=str, default="exp", choices=["exp","linear","avg","topk"])
        parser.add_argument("--aggregate_half_life", type=float, default=3.0)
        parser.add_argument("--aggregate_topk", type=int, default=3)
        parser.add_argument("--aggregate_weight_eps", type=float, default=1e-6)
        
        parser.add_argument("--split_name", type=str, default="",
                    help="빈 문자열이면 기존 episode_start/end 사용. 'train' 또는 'val' 주면 meta/splits.json의 인덱스를 사용")
        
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
            full_viz_enable=args_ns.full_viz_enable,
            full_viz_cam=args_ns.full_viz_cam,
            aggregate_mode=args_ns.aggregate_mode,
            aggregate_half_life=args_ns.aggregate_half_life,
            aggregate_topk=args_ns.aggregate_topk,
            aggregate_weight_eps=args_ns.aggregate_weight_eps,
            split_name=args_ns.split_name,
        )
        evaluate(args)

if __name__ == "__main__":
    _main()
