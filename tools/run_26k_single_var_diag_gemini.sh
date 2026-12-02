#!/usr/bin/env bash
# Strictly single-variable inference diagnoses on checkpoint-26000 (30008 frames 60..80).
# Every case matches basic_infer/30008_sleeve_compare_60steps/step26000/inference_settings.json
# on all parameters except ONE isolated variable.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=3 bash tools/run_26k_single_var_diag_gemini.sh [p04|p06|p01|all]
set -euo pipefail
cd "$(dirname "$0")/.."

case_name="${1:-all}"
gpu="${CUDA_VISIBLE_DEVICES:-3}"
out_root="${OUT_ROOT:-./basic_infer/30008_26k_single_var_diag_gemini}"
expected_frames=20

is_complete_run() {
    local dir="$1"
    [[ -s "$dir/inference_settings.json" && -s "$dir/a-6-3.mp4" && -d "$dir/animated_images" ]] || return 1
    local i
    for ((i = 0; i < expected_frames; i++)); do
        [[ -s "$dir/animated_images/frame_${i}.png" ]] || return 1
    done
    local png_count
    png_count=$(find "$dir/animated_images" -maxdepth 1 -type f -name 'frame_*.png' | wc -l)
    [[ "$png_count" -eq "$expected_frames" ]] || return 1
    return 0
}

run_one() {
    local name="$1"
    shift
    local out_dir="$out_root/$name"
    if is_complete_run "$out_dir"; then
        echo "[SKIP] $name is already complete ($expected_frames frames + settings + mp4): $out_dir"
        return 0
    fi
    if [[ -e "$out_dir" ]]; then
        echo "[ERROR] Incomplete or partial output directory exists for $name: $out_dir" >&2
        echo "        Inspect and remove $out_dir manually before rerunning so partial runs are never masked." >&2
        exit 1
    fi
    echo "=== Running single-variable diagnosis: $name -> $out_dir ==="
    env \
        CUDA_VISIBLE_DEVICES="$gpu" \
        CHECKPOINT_STEP=26000 \
        CHECKPOINT_ROOT=./checkpoints/Animation_official_legacy_ipi_from20000_texture26k \
        DRIVING_DIR=./basic_infer/ces/30008 \
        REFERENCE_IMAGE=./basic_infer/ces/30008/images/frame_0.png \
        FRAME_START=60 FRAME_END=80 SOURCE_TIMELINE=1 RETARGET=0 \
        POSE_RENDER_MODE=training POSE_COORDINATE_SPACE=normalized \
        IPI_TEMPORAL_V2=0 NO_IPI=0 IS_STATUE=0 \
        DRIVING_CLIP_PREPROCESS=rgb \
        WIDTH=512 HEIGHT=768 TILE_SIZE=20 FRAMES_OVERLAP=6 NUM_INFERENCE_STEPS=60 \
        POSE_SCALE=3 IPI_SCALE=1 \
        GUIDANCE_SCALE=1 MIN_GUIDANCE_SCALE=1 MAX_GUIDANCE_SCALE=1 \
        MOTION_BUCKET_ID=300 FPS_TIME_ID=6 NOISE_AUG_STRENGTH=0 SEED=23123134 \
        SKIP_GIF=1 \
        OUTPUT_DIR="$out_dir" \
        "$@" \
        bash command_ipi_infer.sh

    if ! is_complete_run "$out_dir"; then
        echo "[ERROR] Run finished but failed completeness check ($expected_frames frames + settings + mp4): $out_dir" >&2
        exit 1
    fi
}

case "$case_name" in
    p04)
        run_one "p04_legacy_dec_clip" DRIVING_CLIP_PREPROCESS=legacy_dec_train
        ;;
    p06)
        run_one "p06_is_statue1" IS_STATUE=1
        ;;
    p01)
        run_one "p01_pose_scale1" POSE_SCALE=1
        ;;
    all)
        run_one "p04_legacy_dec_clip" DRIVING_CLIP_PREPROCESS=legacy_dec_train
        run_one "p06_is_statue1" IS_STATUE=1
        run_one "p01_pose_scale1" POSE_SCALE=1
        ;;
    *)
        echo "Usage: bash $0 [p04|p06|p01|all]" >&2
        exit 2
        ;;
esac
