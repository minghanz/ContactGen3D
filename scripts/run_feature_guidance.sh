#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export WANDB_MODE=disabled
PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" inference_gso.py \
  --remote \
  --image_list_file demo/image_list.csv \
  --input_dir demo/gso \
  --crop_mode right \
  --crop_step 0 \
  --guidance_strategy drag \
  --guidance_mode voxel \
  --num_target_points 10 \
  --use_json_points \
  --render_all_views \
  --wandb_vis_fmt none \
  --guidance_strength 0 \
  --w_pos 0 \
  --w_neg 0 \
  --feature_guidance \
  --feature_step_size 5.0 \
  --feature_w_contact 1.0 \
  --feature_w_content 0.0 \
  --alignment_params_dir demo/contact_points/uncrop_c1_8_bx-50_both25_jsons \
  --alignment_suffix "_converted_points" \
  --target_point_neighbors 21 \
  --render_alignment_modes json_local_opt \
  --render_gt_root "" \
  --reference_mesh_root "" \
  --output_root outputs/feature_guidance \
  --render_output_dir outputs/feature_guidance_imgs
