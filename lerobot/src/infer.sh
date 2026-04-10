# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/ssd1/openvla/lerobot/src/outputs/smolvla/libero/checkpoints/last/pretrained_model --video_out_path=epoch_long/smolvla_vlm_freezeX/videos
# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/ssd1/openvla/lerobot/src/outputs/smolvla_vlm_freezeX/libero/checkpoints/last/pretrained_model --video_out_path=epoch_long/smolvla_vlm_freezeX/videos
# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/ssd1/openvla/lerobot/src/outputs/smolvla_vlm_only_vis/libero/checkpoints/last/pretrained_model --video_out_path=epoch_long/smolvla_vlm_only_vis/videos

# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/ssd1/openvla/lerobot/src/outputs/kimchi/libero/checkpoints/last/pretrained_model --video_out_path=action01_20_nactionstep/kimchi_last/videos
# CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/ssd1/openvla/lerobot/src/outputs/kimchi192/libero/checkpoints/last/pretrained_model --video_out_path=epoch_long/kimch_192_50/videos


#############

CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/so100_trained_b64/libero/checkpoints/last/pretrained_model --video_out_path=outputs_eval/nactionstep10/so100_trained_b64/videos
CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/eval_LIBERO.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/so100_trained_b64/libero/checkpoints/050000/pretrained_model --video_out_path=outputs_eval/smolvla_so100_trained_libero_b64_50k/videos

CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/eval_LIBERO_video.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/libero_b32_o3s5/checkpoints/050000/pretrained_model --out_path=outputs_eval/smolvlavideo_so100_trained/libero_b32_o3s5_50k_nactionstep10 --temporal_window=3 --temporal_stride=5

CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/eval_CHICO_video2.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_b32_o2s5/checkpoints/002000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot --out_path=outputs_eval/smolvlavideo_so100_trained/chico_b32_o2s5_2k_nactionstep50 --temporal_window=2 --temporal_stride=5 --pred_horizon=50

# libero vb32o1 50k n10 
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO_video.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/libero_b32_o1/checkpoints/050000/pretrained_model --out_path=outputs_eval/smolvlavideo_so100_trained/libero_b32_o1_50k_nactionstep10 --temporal_window=1 --temporal_stride=1

# libero vb64o1 50k n10
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_LIBERO_video.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/libero_b64_o1/checkpoints/050000/pretrained_model --out_path=outputs_eval/smolvlavideo_so100_trained/libero_b64_o1_50k_nactionstep10 --temporal_window=1 --temporal_stride=1

# chico vb32o2s5 22k n50 
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_CHICO_video2.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_b32_o2s5/checkpoints/022000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot --out_path=outputs_eval/smolvlavideo_so100_trained/chico_b32_o2s5_22k_nactionstep50 --temporal_window=2 --temporal_stride=5 --pred_horizon=50

# chico vb64o1 22k n50 
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_CHICO_video2.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_b64_o1/checkpoints/022000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot --out_path=outputs_eval/smolvlavideo_so100_trained/chico_b64_o1_22k_nactionstep50 --temporal_window=1 --temporal_stride=1 --pred_horizon=50

# chico2 vb32o2s5 8k n50 (TODO)
CUDA_VISIBLE_DEVICES=3 python lerobot/scripts/eval_CHICO_video2.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_b32_o2s5/checkpoints/022000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot --out_path=outputs_eval/smolvlavideo_so100_trained/chico_b32_o2s5_8k_nactionstep50 --temporal_window=2 --temporal_stride=5 --pred_horizon=50


### Split. (add only split at chico_lerobot_skeleton data)
CUDA_VISIBLE_DEVICES=2 python lerobot/scripts/eval_CHICO_video2_split.py --policy_path=/mnt/hoyong4/vla/lerobot/src/outputs/smolvlavideo_so100_trained/chico_trainset_b32_o2s5/checkpoints/050000/pretrained_model --dataset_root=/mnt/hoyong4/vla/lerobot/data/chico_lerobot_skeleton_split --out_path=outputs_eval/smolvlavideo_so100_trained/chico_valset_b32_o2s5_50k_nactionstep50 --temporal_window=2 --temporal_stride=5 --pred_horizon=50 --split_name=val
