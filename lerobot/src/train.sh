# Start from Pretrained VLM + scratch Action Expert
# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/train.py \
#   --policy.type=smolvla \
#   --policy.load_vlm_weights=true \
#   --policy.vlm_model_name=/mnt/hoyong4/vla/lerobot/checkpoint/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
#   --policy.repo_id=lerobot/smolvla_base \
#   --dataset.repo_id=aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --dataset.root=/mnt/hoyong4/vla/lerobot/data/aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --batch_size=64 \
#   --steps=200000 \
#   --output_dir=outputs/smolvlm2_scratchA_b64/libero \
#   --job_name=smolvla_smolvlm2_scratchA_b64 \
#   --policy.device=cuda \
#   --wandb.enable=true \
#   --eval_freq=10000 \
#   --save_freq=10000

# # Start from SO100 pretrained smolvla checkpoint
# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/train.py \
#   --policy.path=/mnt/hoyong4/vla/lerobot/checkpoint/lerobot/smolvla_base \
#   --policy.repo_id=lerobot/smolvla_base \
#   --policy.load_vlm_weights=true \
#   --policy.vlm_model_name=/mnt/hoyong4/vla/lerobot/checkpoint/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
#   --policy.n_obs_steps=1 \
#   --dataset.repo_id=aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --dataset.root=/mnt/hoyong4/vla/lerobot/data/aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --batch_size=32 \
#   --steps=200000 \
#   --output_dir=outputs/so100_trained_b32/libero_b32 \
#   --job_name=smolvla_so100_trained_libero_b32 \
#   --policy.device=cuda \
#   --wandb.enable=true \
#   --eval_freq=10000 \
#   --save_freq=10000

#########################################################################

# CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/train.py \
#   --policy.path=/mnt/hoyong4/vla/lerobot/checkpoint/lerobot/smolvla_base \
#   --policy.repo_id=lerobot/smolvla_base \
#   --policy.load_vlm_weights=true \
#   --policy.vlm_model_name=/mnt/hoyong4/vla/lerobot/checkpoint/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
#   --policy.n_obs_steps=5 \
#   --dataset.repo_id=lerobot/svla_so101_pickplace \
#   --dataset.root=/mnt/hoyong4/vla/lerobot/data/lerobot/svla_so101_pickplace \
#   --batch_size=64 \
#   --steps=200000 \
#   --output_dir=outputs/so100_debug/svla_so101_pickplace \
#   --job_name=smolvla_so101_pickplace_debug \
#   --policy.device=cuda \
#   --wandb.enable=true \
#   --eval_freq=10000 \
#   --save_freq=10000 

# # Start from SO100 pretrained smolvla checkpoint (smolvlavideo) (action_delta_stride: not implemented yet)
# CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/train.py \
#   --policy.path=/mnt/hoyong4/vla/lerobot/checkpoint/lerobot/smolvla_base_video \
#   --policy.repo_id=lerobot/smolvla_base_video \
#   --policy.load_vlm_weights=true \
#   --policy.vlm_model_name=/mnt/hoyong4/vla/lerobot/checkpoint/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
#   --policy.n_obs_steps=1 \
#   --policy.observation_delta_stride=5 \
#   --policy.n_action_steps=50 \
#   --policy.action_delta_stride=1 \
#   --dataset.repo_id=aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --dataset.root=/mnt/hoyong4/vla/lerobot/data/aopolin-lv/libero_spatial_no_noops_lerobot_v21 \
#   --batch_size=64 \
#   --steps=200000 \
#   --output_dir=outputs/smolvlavideo_so100_trained/libero_b64_o1 \
#   --job_name=smolvlavideo_so100_trained_libero_b64_o1 \
#   --policy.device=cuda \
#   --wandb.enable=true \
#   --eval_freq=10000 \
#   --save_freq=10000

# Start from SO100 pretrained smolvla checkpoint (smolvlavideo) + chico dataset
# B32, o3, stride 5 -> OOM
# B16, o3, stride 5 -> 20GB
# B32, o2, stride 5 -> 23GB
# B64, o1 -> 21GB
CUDA_VISIBLE_DEVICES=1 python lerobot/scripts/train.py \
  --policy.path=/mnt/jaewoo4tb2/human-robot-gym-yyh/lerobot/checkpoint/lerobot/smolvla_base_video \
  --policy.repo_id=lerobot/smolvla_base_video \
  --policy.load_vlm_weights=true \
  --policy.vlm_model_name=/mnt/jaewoo4tb2/human-robot-gym-yyh/lerobot/checkpoint/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --policy.n_obs_steps=2 \
  --policy.observation_delta_stride=5 \
  --policy.n_action_steps=50 \
  --policy.action_delta_stride=1 \
  --dataset.repo_id=lerobot/chico_lerobot_skeleton_split \
  --dataset.root=/mnt/jaewoo4tb2/human-robot-gym-yyh/lerobot/data/hrg_v1 \
  --batch_size=16 \
  --steps=200000 \
  --output_dir=outputs/smolvlavideo_so100_trained/hrg_trainset_v1_b16_o2s5 \
  --job_name=smolvlavideo_so100_trained_hrg_trainset_b32_o2s5 \
  --policy.device=cuda \
  --wandb.enable=true \
  --eval_freq=2000 \
  --save_freq=2000
