#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pprint import pformat

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import (
    LeRobotDataset,
    LeRobotDatasetMetadata,
    MultiLeRobotDataset,
)
from lerobot.datasets.transforms import ImageTransforms

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def resolve_delta_timestamps(
    cfg: PreTrainedConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}           # HY if need to change the fps for selecting frame, change here or add new key for ds_meta

    for key in ds_meta.features:
        if key == "next.reward" and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == "action" and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith("observation.") and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps

### HY
def _parse_split_ranges(spec: str, total_episodes: int | None = None) -> list[int]:
    """
    '0:13,14:58,60:80,82:97,...' -> [ints...]
    end는 exclusive. 토큰이 'N' 하나면 단일 에피소드로 간주.
    """
    out: list[int] = []
    if not isinstance(spec, str):
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            a, b = tok.split(":", 1)
            a = int(a)
            b = int(b) if b != "" else (total_episodes if total_episodes is not None else a)
            out.extend(range(a, b))
        else:
            out.append(int(tok))
    return out

def _ensure_train_episodes_from_meta(cfg, ds_meta):
    # 이미 list[int]로 지정돼 있으면 건드리지 않음
    eps = getattr(cfg.dataset, "episodes", None)
    eps_is_list_int = isinstance(eps, (list, tuple)) and all(isinstance(x, int) for x in eps)
    if eps_is_list_int:
        return

    # 메타에서 splits / splits_indices 찾기
    meta_info = getattr(ds_meta, "info", {}) if hasattr(ds_meta, "info") else {}
    splits = getattr(ds_meta, "splits", None) or meta_info.get("splits")
    splits_indices = getattr(ds_meta, "splits_indices", None) or meta_info.get("splits_indices")
    total_eps_raw = getattr(ds_meta, "total_episodes", None) or meta_info.get("total_episodes", None)
    try:
        total_eps = int(total_eps_raw) if total_eps_raw is not None else None
    except Exception:
        total_eps = None

    train_list: list[int] | None = None
    if isinstance(splits_indices, dict) and "train" in splits_indices:
        # 이미 정수 리스트가 있으면 그대로 사용
        train_list = [int(x) for x in splits_indices["train"]]
    elif isinstance(splits, dict) and "train" in splits:
        # 범위 문자열을 파싱
        train_list = _parse_split_ranges(splits["train"], total_eps)

    if train_list:
        cfg.dataset.episodes = train_list
        print(f"[INFO] Using train split from dataset metadata: {len(train_list)} episodes.")
    else:
        print("[WARN] No 'train' split found in dataset metadata; using all episodes (episodes=None).")
### HY

def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    '''
    cfg.dataset
    DatasetConfig(repo_id='aopolin-lv/libero_spatial_no_noops_lerobot_v21', 
                  root='/mnt/hoyong4/vla/lerobot/data/aopolin-lv/libero_spatial_no_noops_lerobot_v21', 
                  episodes=None, 
                  image_transforms=ImageTransformsConfig(enable=False, 
                                                         max_num_transforms=3, 
                                                         random_order=False, 
                                                         tfs={'brightness': ImageTransformConfig(weight=1.0, type='ColorJitter', kwargs={'brightness': (0.8, 1.2)}),
                                                              'contrast': ImageTransformConfig(weight=1.0, type='ColorJitter', kwargs={'contrast': (0.8, 1.2)}), 
                                                              'saturation': ImageTransformConfig(weight=1.0, type='ColorJitter', kwargs={'saturation': (0.5, 1.5)}), 
                                                              'hue': ImageTransformConfig(weight=1.0, type='ColorJitter', kwargs={'hue': (-0.05, 0.05)}), 
                                                              'sharpness': ImageTransformConfig(weight=1.0, type='SharpnessJitter', kwargs={'sharpness': (0.5, 1.5)})
                                                          }), 
                  revision=None, 
                  use_imagenet_stats=True, 
                  video_backend='torchcodec')
    '''
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )
    
    if isinstance(cfg.dataset.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        '''
        LeRobotDatasetMetadata({
            Repository ID: 'aopolin-lv/libero_spatial_no_noops_lerobot_v21',
            Total episodes: '432',
            Total frames: '52970',
            Features: '['observation.images.wrist_image', 'observation.images.image', 'observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']',
        })',
        '''
        delta_timestamps = resolve_delta_timestamps(cfg.policy, ds_meta)
        '''
        delta_timestamps.keys(): ['action', 'observation.state', 'observation.images.up', 'observation.images.side']
        action: len 50 start from 0. [0.0, 0.03333333333333333, 0.06666666666666667, 0.1, 0.13333333333333333, 0.16666666666666666, ..
        observation.state: len 1. [0.0]
        observation.iamges.up: len 1. [0.0]
        observation.images.side: len 1. [0.0]
        '''
        ### HY: add cfg.dataset.episodes if meta has splits
        _ensure_train_episodes_from_meta(cfg, ds_meta)

        dataset = LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=cfg.dataset.episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,      # None
            revision=cfg.dataset.revision,
            video_backend=cfg.dataset.video_backend,
        )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset
