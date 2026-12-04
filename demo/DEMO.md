# Demo Data

The demo uses one object from the Google Scanned Objects (GSO) dataset,
`Wilton_PreCut_Parchment_Sheets_10_x_15_24_sheets`.

```text
demo/
|-- image_list.csv                      image list for scripts/
|-- image_list_oracle.csv               image list for internal_methods/scripts/
|-- gso/
|   |-- half_mask_50/                   Original (oracle) input
|   |-- half_mask_50_aug_c1_8_bx-50/    Visible-part-based input
|   `-- rendered4_random_mask_50_test/  camera metadata
|-- contact_points/
|   |-- baseline_half_both25_jsons/     contact points for half_mask_50
|   `-- uncrop_c1_8_bx-50_both25_jsons/ contact points for half_mask_50_aug_c1_8_bx-50
`-- tools/                              augmentation script
```

`half_mask_50_aug_c1_8_bx-50` is generated from `half_mask_50` with
`bash demo/tools/run_augment.sh`. See `demo/tools/AUGMENT.md`.

## Files per Object

```text
demo/gso/<input_set>/<object_name>/<view>_occluded.png
demo/gso/<input_set>/<object_name>/<view>_combined_mask.png
demo/gso/<input_set>/<object_name>/<view>_masked_original.png
demo/gso/rendered4_random_mask_50_test/<object_name>/intrinsics.json
demo/gso/rendered4_random_mask_50_test/<object_name>/metadata.json
demo/contact_points/<json_set>/<object_name>_converted_points.json
```

- `<view>` is `elev<E>_azim<A>`, e.g. `elev66_azim225`. `metadata.json` must
  contain an entry in `views` with `file_path` `<view>.png`, `elevation`, and
  `azimuth`.
- `<view>_masked_original.png` is not needed when running with `--no_intr`.

## Image List (CSV)

```csv
# image_path,target_points,target_directions
half_mask_50_aug_c1_8_bx-50/<object_name>/elev66_azim225_occluded.png,"[[0.0, 0.0, 0.0]]","[[0.0, 0.0, 0.0]]"
```

- `image_path` is relative to `--input_dir`.
- `target_points` and `target_directions` are JSON lists of 3D vectors. With
  `--use_json_points`, they are used only when the contact JSON is missing.
- Lines starting with `#` are skipped.

## Contact Points (JSON)

File name: `<alignment_params_dir>/<object_name><alignment_suffix>.json`

```json
{
  "converted_pred_points": {
    "right_most_point_3d": [0.0, 0.0, 0.0],
    "right_most_point_normal": [1.0, 0.0, 0.0],
    "middle_point_3d": [0.0, 0.0, 0.0],
    "middle_point_normal": [0.0, 1.0, 0.0],
    "random_points": {
      "points_3d": [[0.0, 0.0, 0.0]],
      "normals": [[1.0, 0.0, 0.0]]
    }
  }
}
```

- `--num_target_points 1`: `right_most_point_3d`
- `--num_target_points 2`: `right_most_point_3d` and `middle_point_3d`
- `--num_target_points N > 2`: the first N entries of `random_points`
- Guidance directions are the negated normals.
- `--target_point_neighbors K` drops points closer than `K / 64` to an earlier
  kept point.

## Public Method Parameters

Both `scripts/run_baseline.sh` and `scripts/run_feature_guidance.sh` use:

```bash
--remote
--image_list_file demo/image_list.csv
--input_dir demo/gso
--crop_mode right
--crop_step 0
--guidance_strategy drag
--guidance_mode voxel
--num_target_points 10
--use_json_points
--render_all_views
--wandb_vis_fmt none
--guidance_strength 0
--w_pos 0
--w_neg 0
--alignment_params_dir demo/contact_points/uncrop_c1_8_bx-50_both25_jsons
--alignment_suffix "_converted_points"
--target_point_neighbors 21
--render_alignment_modes json_local_opt
--render_gt_root ""
--reference_mesh_root ""
```

`scripts/run_feature_guidance.sh` adds:

```bash
--feature_guidance
--feature_step_size 5.0
--feature_w_contact 1.0
--feature_w_content 0.0
```

Outputs:

```text
outputs/baseline, outputs/baseline_imgs                  run_baseline.sh
outputs/feature_guidance, outputs/feature_guidance_imgs  run_feature_guidance.sh
```

## Adding an Object

1. Put `<view>_occluded.png`, `<view>_combined_mask.png`, and
   `<view>_masked_original.png` under `demo/gso/<input_set>/<object_name>/`.
2. Put `intrinsics.json` and `metadata.json` under
   `demo/gso/rendered4_random_mask_50_test/<object_name>/`.
3. Put `<object_name>_converted_points.json` under
   `demo/contact_points/<json_set>/`.
4. Add a row `<input_set>/<object_name>/<view>_occluded.png,...` to the image
   list, and point `--alignment_params_dir` to `demo/contact_points/<json_set>`.
