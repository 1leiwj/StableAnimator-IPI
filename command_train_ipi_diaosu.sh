#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
output_dir=./checkpoints/Animation_ipi_diaosu
validation_steps=50
validation_driver=./animation_data/rec/001
validation_pose="$validation_driver/aposes"
validation_npy="$validation_driver/poses_dense.npy"
validation_ref=./animation_data/cec/30260/images/frame_0.png
run_args=(--resume_from_checkpoint=latest)
case "${1:-legacy}" in
    legacy) ;;
    fresh20k|fresh20k_pose_only)
        base="${STABLEANIMATOR_WEIGHTS:-./checkpoints/Animation}"
        if [[ "$1" == "fresh20k_pose_only" ]]; then
            output_dir="${TRAIN_OUTPUT_DIR:-./checkpoints/Animation_official_pose_only_fresh20k}"
        else
            output_dir="${TRAIN_OUTPUT_DIR:-./checkpoints/Animation_official_legacy_ipi_fresh20k}"
        fi
        validation_steps=500
        validation_driver=./basic_infer/ces/30008
        validation_pose="$validation_driver/poses"
        validation_npy="$validation_driver/poses_dense133.npy"
        validation_ref=./basic_infer/ces/30008.jpg
        for file in "$base"/{pose_net,face_encoder,unet}.pth "$validation_npy" "$validation_ref" \
            ./animation_data/{diaosu_rec,diaosu_vec,video_dec_path}.txt; do
            [[ -s "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
        done
        for folder in "$validation_driver/images" "$validation_pose"; do
            [[ -d "$folder" ]] || { echo "Missing folder: $folder" >&2; exit 1; }
        done
        for manifest in ./animation_data/{diaosu_rec,diaosu_vec,video_dec_path}.txt; do
            echo "Checking RGB and dense poses in $manifest"
            python tools/check_ipi_training_poses.py "$manifest"
        done
        mkdir -p -- "$(dirname "$output_dir")"
        mkdir -- "$output_dir" || { echo "Fresh training needs a new TRAIN_OUTPUT_DIR: $output_dir" >&2; exit 1; }
        run_args=(--stableanimator_init_dir="$base" --target_frame_pose --max_train_steps="${MAX_TRAIN_STEPS:-20000}" --num_frames=14)
        if [[ "$1" == "fresh20k_pose_only" ]]; then
            run_args+=(--disable_ipi)
            echo "Fresh PoseNet-only baseline training | base=$base | steps=0..${MAX_TRAIN_STEPS:-20000} | output=$output_dir"
        else
            echo "Fresh legacy IPI training | base=$base | steps=0..${MAX_TRAIN_STEPS:-20000} | output=$output_dir"
        fi
        ;;
    resume_pose_only)
        output_dir="${TRAIN_OUTPUT_DIR:-./checkpoints/Animation_official_pose_only_fresh20k}"
        validation_steps=500
        validation_driver=./basic_infer/ces/30008
        validation_pose="$validation_driver/poses"
        validation_npy="$validation_driver/poses_dense133.npy"
        validation_ref=./basic_infer/ces/30008.jpg
        run_args=(--resume_from_checkpoint=latest --target_frame_pose --max_train_steps="${MAX_TRAIN_STEPS:-20000}" --num_frames=14 --disable_ipi)
        echo "Resuming PoseNet-only baseline training | output=$output_dir"
        ;;
    *) echo "Usage: bash $0 [legacy|fresh20k|fresh20k_pose_only|resume_pose_only]" >&2; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}" accelerate launch --main_process_port "${MAIN_PROCESS_PORT:-29600}" train_ipi_diaosunoshijian.py \
 --pretrained_model_name_or_path="./checkpoints/stable-video-diffusion-img2vid-xt" \
 --output_dir="$output_dir" \
 --data_root_path="./animation_data" \
 --rec_data_path="./animation_data/diaosu_rec.txt" \
 --vec_data_path="./animation_data/diaosu_vec.txt" \
 --clay_data_path="./animation_data/video_dec_path.txt" \
 --validation_image_folder="$validation_driver/images" \
 --validation_control_folder="$validation_pose" \
 --validation_image="$validation_ref" \
 --pose_data_path="$validation_npy" \
 --num_workers=8 \
 --lr_warmup_steps=500 \
 --seed=42 \
 --sample_n_frames=14 \
 --learning_rate=5e-6 \
 --per_gpu_batch_size=1 \
 --num_train_epochs=200 \
 --mixed_precision="bf16" \
 --gradient_accumulation_steps=2 \
 --checkpointing_steps="${CHECKPOINTING_STEPS:-500}" \
 --validation_steps="$validation_steps" \
 --gradient_checkpointing \
 --checkpoints_total_limit=20 \
 --use_8bit_adam \
 "${run_args[@]}"
