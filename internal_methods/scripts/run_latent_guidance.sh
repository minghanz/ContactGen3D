#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENGINE_ROOT="${REPO_ROOT}/internal_methods/feature_loss_engine"
cd "${ENGINE_ROOT}"

export WANDB_MODE=disabled
export CONTACTGEN3D_GSO_RENDER_ROOT="${REPO_ROOT}/demo/gso/rendered4_random_mask_50_test"
PYTHON_BIN="${PYTHON_BIN:-python}"
IMAGE_DIR="${REPO_ROOT}/demo/gso/half_mask_50"
POINTS_DIR="${REPO_ROOT}/demo/contact_points/baseline_half_both25_jsons"
REFERENCE_MESH_DIR="${REPO_ROOT}/internal_methods/reference_meshes/none_half"

test -d "${IMAGE_DIR}" || { echo "Missing input images: ${IMAGE_DIR}" >&2; exit 1; }
test -d "${POINTS_DIR}" || { echo "Missing contact points: ${POINTS_DIR}" >&2; exit 1; }
test -d "${REFERENCE_MESH_DIR}" || { echo "Missing reference meshes: ${REFERENCE_MESH_DIR}" >&2; exit 1; }

"${PYTHON_BIN}" inference_gso.py \
  --image_list_file ../../demo/image_list_oracle.csv \
  --input_dir ../../demo/gso \
  -gs drag \
  -gm feature \
  --use_new_guidance \
  --num_target_points 10 \
  --guidance_strength 1 \
  --neighborhood_size 25 \
  --crop_step 1 \
  --crop_mode both \
  --crop_width 25 \
  --file_vis_fmt png \
  --wandb_vis_fmt png \
  --guidance_schedule jelly_sweep_10_fixed \
  --log_postfix feature_new_guidance_augpack \
  --output_root ../../outputs/latent_guidance \
  --render_all_views \
  --render_output_dir ../../outputs/latent_guidance_imgs \
  --prefer_json_points \
  --alignment_params_dir ../../demo/contact_points/baseline_half_both25_jsons \
  --alignment_suffix "_converted_points.json" \
  --render_align_methods json_local_opt \
  --render_prealign_root ../../internal_methods/reference_meshes/none_half \
  --render_prealign_variant none-p60deg-c_right_2 \
  --target_point_neighbors 21 \
  --seed 1
