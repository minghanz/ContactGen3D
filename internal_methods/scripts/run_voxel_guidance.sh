#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export WANDB_MODE=disabled
PYTHON_BIN="${PYTHON_BIN:-python}"
IMAGE_DIR="demo/gso/half_mask_50"
POINTS_DIR="demo/contact_points/baseline_half_both25_jsons"
REFERENCE_MESH_DIR="internal_methods/reference_meshes/none_half"

test -d "${IMAGE_DIR}" || { echo "Missing input images: ${IMAGE_DIR}" >&2; exit 1; }
test -d "${POINTS_DIR}" || { echo "Missing contact points: ${POINTS_DIR}" >&2; exit 1; }
test -d "${REFERENCE_MESH_DIR}" || { echo "Missing reference meshes: ${REFERENCE_MESH_DIR}" >&2; exit 1; }

"${PYTHON_BIN}" inference_gso.py \
  --image_list_file demo/image_list_oracle.csv \
  --input_dir demo/gso \
  -gs drag \
  -gm voxel \
  --num_target_points 10 \
  --guidance_strength 1 \
  --neighborhood_size 25 \
  --crop_step 1 \
  --crop_mode both \
  --crop_width 25 \
  --file_vis_fmt png \
  --wandb_vis_fmt png \
  --use_json_points \
  --alignment_params_dir demo/contact_points/baseline_half_both25_jsons \
  --alignment_suffix "_converted_points" \
  --guidance_schedule jelly_sweep_10 \
  --output_root outputs/voxel_guidance \
  --render_all_views \
  --render_output_dir outputs/voxel_guidance_imgs \
  --target_point_neighbors 21 \
  --render_alignment_modes json_local_opt \
  --reference_mesh_root internal_methods/reference_meshes/none_half \
  --render_gt_root "" \
  --seed 1
