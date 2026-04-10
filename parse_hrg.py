#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
runs/ep002_success/{bird,front,side} + actions.npy  ->  LeRobot v2.1 변환기
- 이미지 시퀀스 3뷰를 mp4로 패킹하여 observation.images.* 로 저장
- actions.npy (N,4)를 parquet의 "action"으로 저장
- observation.state는 (N,4)로 action을 그대로 복사(시스템 호환성 용)
"""

from tqdm import tqdm
import argparse
import json
import os
import re
from glob import glob
from typing import Dict, Tuple, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import cv2
except Exception:
    cv2 = None

# ----------------- 유틸 -----------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

# ----------------- 러닝 통계 -----------------
from dataclasses import dataclass, field

@dataclass
class RunningStats1D:
    count: int = 0
    s: np.ndarray | None = None
    s2: np.ndarray | None = None
    minv: np.ndarray | None = None
    maxv: np.ndarray | None = None

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if self.s is None:
            d = x.shape[-1]
            self.s = np.zeros(d, dtype=np.float64)
            self.s2 = np.zeros(d, dtype=np.float64)
            self.minv = np.full(d, np.inf, dtype=np.float64)
            self.maxv = np.full(d, -np.inf, dtype=np.float64)
        self.s += x.sum(axis=0)
        self.s2 += (x * x).sum(axis=0)
        self.minv = np.minimum(self.minv, x.min(axis=0))
        self.maxv = np.maximum(self.maxv, x.max(axis=0))
        self.count += x.shape[0]

    def as_dict(self):
        if self.count <= 0:
            return {"min": [], "max": [], "mean": [], "std": [], "count": [0]}
        mean = (self.s / self.count)
        var = (self.s2 / self.count) - (mean ** 2)
        var = np.maximum(var, 0.0)
        return {
            "min": self.minv.tolist(),
            "max": self.maxv.tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "count": [int(self.count)],
        }

@dataclass
class RunningImageChannelStats:
    frames: int = 0
    mean_sum: np.ndarray   = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    mean_sq_sum: np.ndarray= field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    var_sum: np.ndarray    = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    minv: np.ndarray       = field(default_factory=lambda: np.full(3, np.inf,  dtype=np.float64))
    maxv: np.ndarray       = field(default_factory=lambda: np.full(3, -np.inf, dtype=np.float64))

    def update_bgr_u8(self, frame_bgr_u8: np.ndarray):
        rgb64 = frame_bgr_u8[..., ::-1].astype(np.float64) / 255.0
        ch_min  = rgb64.min(axis=(0,1))
        ch_max  = rgb64.max(axis=(0,1))
        ch_mean = rgb64.mean(axis=(0,1))
        ch_var  = rgb64.var(axis=(0,1))
        self.mean_sum    += ch_mean
        self.mean_sq_sum += ch_mean * ch_mean
        self.var_sum     += ch_var
        self.frames      += 1
        self.minv = np.minimum(self.minv, ch_min)
        self.maxv = np.maximum(self.maxv, ch_max)

    def finalize(self):
        if self.frames <= 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z, z, z
        mean = self.mean_sum / self.frames
        e_var = self.var_sum / self.frames
        e_mean_sq = self.mean_sq_sum / self.frames
        var = e_var + (e_mean_sq - mean * mean)
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)
        return self.minv, self.maxv, mean, std

# ----------------- 이미지 → 비디오 -----------------
def read_first_image_shape(img_path: str) -> Optional[Tuple[int, int]]:
    if cv2 is None:
        return None
    img = cv2.imread(img_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    return h, w

def images_to_video(
    img_files: List[str],
    dst_path: str,
    out_size: Tuple[int, int],
    fps: float,
    max_frames: int,
    stats_acc: RunningImageChannelStats | None = None,
) -> int:
    if cv2 is None:
        raise RuntimeError("OpenCV not available. Install opencv-python.")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_path, fourcc, fps, out_size)
    written = 0
    for i, p in enumerate(img_files):
        if written >= max_frames:
            break
        frame = cv2.imread(p)
        if frame is None:
            continue
        resized = cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
        writer.write(resized)
        if stats_acc is not None:
            stats_acc.update_bgr_u8(resized)
        written += 1
    writer.release()
    return written

# ----------------- 메타/파일 작성 -----------------
def write_tasks_jsonl(meta_dir: str):
    ensure_dir(meta_dir)
    with open(os.path.join(meta_dir, "tasks.jsonl"), "w", encoding="utf-8") as f:
        # 단일 태스크 "default"
        f.write(json.dumps({"task_index": 0, "task": "Collaboratively take turns stacking cubes with a person."}, ensure_ascii=False) + "\n")

def append_episode_meta(meta_dir: str, episode_index: int, length: int, task_text: str="default", crash_tag: int=0):
    ensure_dir(meta_dir)
    with open(os.path.join(meta_dir, "episodes.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"episode_index": episode_index, "length": int(length), "tasks": [task_text], "crash": crash_tag}, ensure_ascii=False) + "\n")

def write_episode_stats_line(
    meta_dir: str,
    episode_index: int,
    obs_state: np.ndarray,   # (T, D)
    action: np.ndarray,      # (T, 4)
    fps: float,
    img_stats_per_key: Dict[str, Tuple[RunningImageChannelStats, Tuple[int,int]]],
):
    T = obs_state.shape[0]
    st_obs = RunningStats1D(); st_obs.update(obs_state)
    st_act = RunningStats1D(); st_act.update(action)

    frame_idx = np.arange(T, dtype=np.int64)
    ts = frame_idx.astype(np.float32) / float(fps)
    st_ts = RunningStats1D(); st_ts.update(ts[:, None])
    st_fi = RunningStats1D(); st_fi.update(frame_idx[:, None])

    out = {"episode_index": episode_index, "stats": {}}
    for k, (acc, (H, W)) in img_stats_per_key.items():
        if acc.frames == 0:
            continue
        ch_min, ch_max, ch_mean, ch_std = acc.finalize()
        out["stats"][k] = {
            "min":  [[[float(ch_min[0])]], [[float(ch_min[1])]], [[float(ch_min[2])]]],
            "max":  [[[float(ch_max[0])]], [[float(ch_max[1])]], [[float(ch_max[2])]]],
            "mean": [[[float(ch_mean[0])]], [[float(ch_mean[1])]], [[float(ch_mean[2])]]],
            "std":  [[[float(ch_std[0])]],  [[float(ch_std[1])]],  [[float(ch_std[2])]]],
            "count": [int(acc.frames)],
        }
    out["stats"]["observation.state"] = st_obs.as_dict()
    out["stats"]["action"] = st_act.as_dict()
    out["stats"]["timestamp"] = st_ts.as_dict()
    out["stats"]["frame_index"] = st_fi.as_dict()

    ensure_dir(meta_dir)
    with open(os.path.join(meta_dir, "episodes_stats.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")

def save_info_json(
    out_dir: str,
    fps: float,
    num_episodes: int,
    total_frames: int,
    video_shapes: Dict[str, Tuple[int, int]],
    action_dim: int = 4,
    state_dim: int = 4,
):
    num_train_episodes = int(num_episodes * 0.85)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "generic",
        "total_episodes": num_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": int(len(video_shapes) * num_episodes) if video_shapes else 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{num_train_episodes}", "val": f"{num_train_episodes}:{num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [action_dim]},
            "observation.state": {"dtype": "float32", "shape": [state_dim]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
        },
    }
    for vkey, (H, W) in video_shapes.items():
        info["features"][f"observation.images.{vkey}"] = {
            "dtype": "video",
            "shape": [int(H), int(W), 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": float(fps),
                "video.height": int(H),
                "video.width": int(W),
                "video.channels": 3,
                "video.codec": "mp4v",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    ensure_dir(os.path.join(out_dir, "meta"))
    with open(os.path.join(out_dir, "meta", "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

# ----------------- 메인 -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default='/mnt/jaewoo4tb2/human-robot-gym-yyh/runs', help="Path to runs/ (contains ep folders)")
    ap.add_argument("--out_root", default='/mnt/jaewoo4tb2/human-robot-gym-yyh/runs_parsed', help="Output dataset root in LeRobot format")
    ap.add_argument("--fps", type=float, default=20.0, help="FPS for output videos")
    ap.add_argument("--scale", type=float, default=0.5, help="Resize factor for frames")
    ap.add_argument("--no_videos", action="store_true", help="Skip video writing (parquet/meta only)")
    args = ap.parse_args()

    ep_dirs = glob(args.runs_root + '/*')
    episode_idx = 0
    total_frames = 0
    for ep_dir in tqdm(ep_dirs):
        bird_dir = os.path.join(ep_dir, "bird")
        front_dir = os.path.join(ep_dir, "front")
        side_dir = os.path.join(ep_dir, "side")
        actions_dir = os.path.join(ep_dir, "actions.npy")
        observations_dir = os.path.join(ep_dir, "observations.npy")
        for d in [bird_dir, front_dir, side_dir]:
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Missing view dir: {d}")

        # 이미지 파일 수집 & 정렬
        def list_images(d):
            files = sorted(glob(os.path.join(d, "*.png")) + glob(os.path.join(d, "*.jpg")), key=natural_sort_key)
            if len(files) == 0:
                raise FileNotFoundError(f"No images in {d}")
            return files

        bird_imgs  = list_images(bird_dir)
        front_imgs = list_images(front_dir)
        side_imgs  = list_images(side_dir)

        # 프레임 정합(최소 길이에 맞춤)
        N_imgs = min(len(bird_imgs), len(front_imgs), len(side_imgs))

        # actions 로드 (N,4)
        actions = np.load(actions_dir)
        if actions.ndim != 2 or actions.shape[1] != 4:
            raise ValueError(f"actions.npy must be (N,4), got {actions.shape}")
        N = min(N_imgs, actions.shape[0])
        if N < actions.shape[0] or N < N_imgs:
            print(f"[INFO] Trimming to N={N} frames (images={N_imgs}, actions={actions.shape[0]})")
        total_frames += N

        bird_imgs  = bird_imgs[:N]
        front_imgs = front_imgs[:N]
        side_imgs  = side_imgs[:N]
        actions    = actions[:N].astype(np.float32)

        # observation.state: 여기서는 action을 그대로 복사하여 (N,4) 저장
        observations = np.load(observations_dir)
        obs_state = observations.copy()[:N].astype(np.float32)

        # 비디오 shape 계산
        video_shapes: Dict[str, Tuple[int,int]] = {}
        if not args.no_videos:
            first_shape = read_first_image_shape(bird_imgs[0])
            if first_shape is None:
                raise RuntimeError("Failed to read first image for shape.")
            H0, W0 = first_shape
            H = int(H0 * args.scale); W = int(W0 * args.scale)
            H = (H // 2) * 2; W = (W // 2) * 2
            video_shapes["bird"]  = (H, W)
            video_shapes["front"] = (H, W)
            video_shapes["side"]  = (H, W)

        # parquet 작성
        ensure_dir(os.path.join(args.out_root, "data", "chunk-000"))
        table = pa.table({
            "observation.state": pa.array([obs_state[i] for i in range(N)]),
            "action":            pa.array([actions[i]    for i in range(N)]),
            "timestamp":         pa.array((np.arange(N, dtype=np.float32) / args.fps).tolist()),
            "episode_index":     pa.array(np.full(N, episode_idx, dtype=np.int64).tolist()),
            "frame_index":       pa.array(np.arange(N, dtype=np.int64).tolist()),
            "task_index":        pa.array(np.zeros(N, dtype=np.int64).tolist()),  # single task: 0
            "index":             pa.array(np.arange(N, dtype=np.int64).tolist()),
        })
        pq.write_table(table, os.path.join(args.out_root, "data", "chunk-000", f"episode_{episode_idx:06d}.parquet"))

        # meta 파일들
        write_tasks_jsonl(os.path.join(args.out_root, "meta"))
        append_episode_meta(os.path.join(args.out_root, "meta"), episode_idx, N, task_text="default", crash_tag=0)

        # 비디오 작성 + 채널 통계
        img_stats_per_key: Dict[str, Tuple[RunningImageChannelStats, Tuple[int,int]]] = {}
        if not args.no_videos:
            out_base = os.path.join(args.out_root, "videos", "chunk-000")
            for vkey, imgs in [("bird", bird_imgs), ("front", front_imgs), ("side", side_imgs)]:
                out_dir = os.path.join(out_base, f"observation.images.{vkey}")
                ensure_dir(out_dir)
                dst = os.path.join(out_dir, f"episode_{episode_idx:06d}.mp4")
                H, W = video_shapes[vkey]
                acc = RunningImageChannelStats()
                written = images_to_video(imgs, dst, (W, H), fps=args.fps, max_frames=N, stats_acc=acc)
                if written != N:
                    print(f"[WARN] Video {vkey}: written {written}/{N}")
                img_stats_per_key[f"observation.images.{vkey}"] = (acc, (H, W))

        # 에피소드 통계
        write_episode_stats_line(
            meta_dir=os.path.join(args.out_root, "meta"),
            episode_index=episode_idx,
            obs_state=obs_state,
            action=actions,
            fps=args.fps,
            img_stats_per_key=img_stats_per_key,
        )

        # info.json
        save_info_json(
            out_dir=args.out_root,
            fps=args.fps,
            num_episodes=len(ep_dirs),
            total_frames=total_frames,
            video_shapes=video_shapes,
            action_dim=actions.shape[-1],
            state_dim=observations.shape[-1],
        )

        print(f"Done. {os.path.basename(ep_dir)}, total frames: {N}. Output -> {args.out_root}")
        episode_idx += 1

if __name__ == "__main__":
    main()
