# Paper Reproduction Scripts

Scripts for the voxel-space guidance (J_vox) and latent-space guidance (J_lat)
compared in the paper. Both use the Original (oracle) input.

```bash
bash internal_methods/scripts/run_voxel_guidance.sh
bash internal_methods/scripts/run_latent_guidance.sh
```

| Script | Image list | Contact points | Outputs |
|---|---|---|---|
| `run_voxel_guidance.sh` | `demo/image_list_oracle.csv` | `demo/contact_points/baseline_half_both25_jsons` | `outputs/voxel_guidance`, `outputs/voxel_guidance_imgs` |
| `run_latent_guidance.sh` | `demo/image_list_oracle.csv` | `demo/contact_points/baseline_half_both25_jsons` | `outputs/latent_guidance`, `outputs/latent_guidance_imgs` |

Both scripts use the reference meshes in `internal_methods/reference_meshes/none_half`.
The full parameters are in the scripts.

`run_latent_guidance.sh` runs from `internal_methods/feature_loss_engine`, a
separate copy of the code. It also loads
`microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16`, and its
`--alignment_suffix` includes `.json`.
