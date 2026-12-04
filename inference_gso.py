from contactgen3d.inference import run_inference
from amodal3r.pipelines import Amodal3RImageTo3DPipeline
import argparse
from PIL import Image
import os
import numpy as np
from amodal3r.utils.optional_wandb import wandb
import json
import csv
from amodal3r.utils.multi_step_schedule_utils import load_schedule_from_yaml, validate_schedule
from amodal3r.utils.main_utils import load_image_list, image_augment, load_image_list_from_json

from amodal3r.pipelines.samplers_feature_guidance.feature_guidance import compute_target_features

from contactgen3d.render_from_camera_frame import render_inputview_all_and_save_from_path, render_video_360_from_first_view
import torch

os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # for deterministic results


def params_from_args(args):
    guidance_params = {
        'target_point': [[0, 0.4, 0], [0, -0.4, 0]] if args.num_target_points == 2 else [[0, 0.4, 0]],
        # Example target points
        'guidance_strength': args.guidance_strength,  # Example guidance strength
    }
    if args.use_dir:
        guidance_params['target_direction'] = [[-1, 0, 0], [1, 0, 0]] if args.num_target_points == 2 else [[-1, 0, 0]]

    vis_params = {
        'visualize_voxels': True,
        'voxel_vis_method': 'scatter',
        'collate': True,
        'render_glb': args.render_glb,
        'save_gs': args.save_gs,
        'save_gif': args.save_gif,
        'enable_wis3d': args.wis3d,
        'save_voxel_data': True,
        'use_new_visualizer': True,
        'wandb_vis_fmt': args.wandb_vis_fmt,
        'file_vis_fmt': args.file_vis_fmt,
    }

    log_params = dict()
    if args.guidance_mode == 'none':
        guidance_codename = 'none'
    elif 'translation' in args.guidance_mode:
        guidance_codename = args.guidance_mode
    elif args.guidance_mode == 'pre_dn':
        guidance_codename = f"{args.guidance_strategy}-{args.guidance_mode}-{args.pre_denoising_mode}"
    else:
        guidance_codename = f"{args.guidance_strategy}-{args.guidance_mode}"
    if args.seed != 1:
        guidance_codename = guidance_codename + f"-s{args.seed}"
    if args.guidance_mode != 'none':
        guidance_codename = guidance_codename + f"-p{len(guidance_params['target_point'])}"
        if args.use_dir:
            guidance_codename = guidance_codename + f'-dir'
            if args.w_pos != 1.0:
                guidance_codename = guidance_codename + f'p{args.w_pos}'
            if args.w_neg != 1.0:
                guidance_codename = guidance_codename + f'n{args.w_neg}'
        guidance_codename = guidance_codename + f'-{args.guidance_schedule}'
        # guidance_codename = guidance_codename + f'-g{args.guidance_strength:.0f}'
        if args.guidance_strategy == 'drag':
            guidance_codename = guidance_codename + f'-nb{args.neighborhood_size}'
    if args.guidance_strategy == 'sampled_ray':
        guidance_codename = guidance_codename + '-p60deg'
    if args.xt_guidance_mode != 'x0_based':
        guidance_codename = guidance_codename + f'-{args.xt_guidance_mode}'
    log_params['guidance_codename'] = guidance_codename

    crop_codename = ''
    if args.crop_step > 0:
        crop_codename = f'c_{args.crop_mode}_{args.crop_step}'
    log_params['crop_codename'] = crop_codename
    log_params['cfg_codename'] = guidance_codename + '-' + crop_codename if crop_codename else guidance_codename

    if 'converted' in args.image_list_file:
        log_params['cfg_codename'] += '-realtgt'
        if args.fix_to_pred:
            log_params['cfg_codename'] += f'-predoff{args.offset_to_pred}'

    if args.run_name:
        log_params['cfg_codename'] = args.run_name

    log_params['no_intr'] = args.no_intr

    guidance_params['use_block_features'] = True
    guidance_params['feature_layers'] = [-1]
    guidance_params['feature_unpatchify'] = False

    guidance_params['use_block_features'] = True
    guidance_params['feature_layers'] = [-1]
    guidance_params['feature_unpatchify'] = False

    # xt-based guidance needs a non-None grad_norm_ref for gradient scaling.
    # If None leaks through, XtGradient may raise "Unknown grad_norm_ref: None".
    guidance_params['grad_norm_ref'] = 'x0'

    # Only enable denoiser feature guidance when the CLI flag is set.
    # (This avoids feature-tap execution in the default pipeline, which can break shapes in some settings.)
    guidance_params['feature_guidance'] = {
        "enabled": bool(args.feature_guidance),
        "mode": "contact",  # "mean" | "contact"
        "layers": ["mid", "late"],
        "layer_weights": {"mid": 1.0, "late": 1.0},
        "step_size": float(args.feature_step_size),
        "grad_eps": 1e-6,
        "neighborhood_size": int(args.feature_neighborhood_size),
        "w_contact": float(args.feature_w_contact),
        "w_content": float(args.feature_w_content),
    }

    return guidance_params, vis_params, log_params


parser = argparse.ArgumentParser(
    description="Run ContactGen3D inference on images.")
parser.add_argument('--image_list_file', type=str,
                    default='demo/image_list.csv',
                    help='Path to the input image list file.')
parser.add_argument('--input_dir', type=str,
                    default='demo/gso/',
                    help='Path to the input image directory.')
parser.add_argument('--remote', action='store_true',
                    help='Use remote rendering.')
parser.add_argument('--guidance_strategy', '-gs', type=str,
                    default='drag',
                    choices=['nearest_line', 'sampled_ray', \
                             'combined', 'none', 'drag'],
                    help='Guidance strategy to use for inference.')
parser.add_argument('--guidance_mode', '-gm', type=str,
                    default='voxel',
                    choices=['post_dn', 'pre_dn', 'translation_x', \
                             'translation_y', 'translation_z', \
                             'none', 'feature', 'voxel', \
                             "xt_direct", "xt_principled", \
                             "xt_lgd", "xt_sampling", "xt_sampling_jacobian"],
                    help='Guidance mode to use for inference.')
parser.add_argument('--xt_guidance_mode', '-xgm', type=str,
                    default='x0_based',
                    choices=["xt_direct", "xt_principled", \
                             "xt_lgd", "xt_sampling", "xt_sampling_jacobian", "x0_based"],
                    help='Guidance mode to use for inference.')
parser.add_argument('--pre_denoising_mode', '-prem', type=str,
                    default='interpolate_x0',
                    choices=['interpolate_x0', 'copy_x0', 'at_xt'],
                    help='Pre-denoising mode to use for inference.')
parser.add_argument('--seed', type=int, default=1,
                    help='Random seed for reproducibility.')
parser.add_argument('--num_target_points', type=int, default=2,
                    help='Number of target points for guidance.')
parser.add_argument('--use_dir', action='store_true',
                    help='Use target direction for guidance.')
parser.add_argument('--w_pos', type=float, default=1.0,
                    help='Weight for position guidance.')
parser.add_argument('--w_neg', type=float, default=1.0,
                    help='Weight for negative position guidance.')

parser.add_argument('--crop_mode', type=str, default='left',
                    choices=['left', 'right', 'both'],
                    help='Cropping mode: left, right, or both sides.')
parser.add_argument('--crop_width', type=int, default=50,
                    help='Pixels to crop per step.')
parser.add_argument('--crop_step', type=int, default=3,
                    help='Number of cropping steps to create copies.')
parser.add_argument('--no_pad', action='store_false', dest='pad',
                    help='Pad cropped images to maintain original size.')
parser.add_argument('--render_glb', action='store_true',
                    help='Render output as GLB files instead of PNGs.')
parser.add_argument('--save_gs', action='store_true',
                    help='Save Gaussian outputs as PLY files.')
parser.add_argument('--save_gif', action='store_true',
                    help='Save a 360-degree gif (Gaussians | mesh normals) as sample_multi.gif in each output folder.')
parser.add_argument('--wis3d', action='store_true',
                    help='Enable Wis3D visualization.')
parser.add_argument('--file_vis_fmt', type=str, default='png',
                    choices=['png', 'html', 'none'],
                    help='Visualization output mode (for vis_only).')
parser.add_argument('--wandb_vis_fmt', type=str, default='png',
                    choices=['png', 'html', 'none'],
                    help='Wandb logging mode for visualizations: png for static images, interactive for Plotly plots.')
parser.add_argument('--guidance_schedule', type=str, default='basic',
                    help='Path to the YAML configuration file for multi-step guidance schedules.')
parser.add_argument('--guidance_strength', '-g', type=float, default=1.0,
                    help='Base guidance strength multiplier.')
parser.add_argument('--use_new_guidance', action='store_true',
                    help='Use refactored GuidanceOrchestrator guidance system (sampler-side).')
parser.add_argument('--sweep_mode', action='store_true',
                    help='Enable sweep mode for hyperparameter tuning.')
parser.add_argument('--neighborhood_size', type=int, default=25,
                    help='Neighborhood size for drag guidance.')
parser.add_argument('--fix_to_pred', action='store_true',
                    help='the target points will be fixed to a distance to the pred mesh. ')
parser.add_argument('--offset_to_pred', type=float, default=0.0, help='Offset from the predicted mesh to target points')
parser.add_argument('--no_intr', action='store_true',
                    help='Disable LPIPS loss. Use this for images without known intrinsics.')

parser.add_argument('--feature_guidance', action='store_true',
                    help='Enable denoiser feature guidance.')
parser.add_argument('--feature_step_size', type=float, default=1.0,
                    help='Step size for denoiser feature guidance.')

parser.add_argument('--render_all_views', action='store_true',
                    help='Render all views from camera metadata for each object.')
parser.add_argument('--render_output_dir', type=str, default='rendered_all_views',
                    help='Output directory for rendered views.')
parser.add_argument('--alignment_params_dir', type=str,
                    default='demo/contact_points/uncrop_c1_8_bx-50_both25_jsons',
                    help='Directory containing alignment parameter JSON files')
parser.add_argument('--alignment_suffix', type=str, default='_converted_points',
                    help='Suffix for alignment parameter files')
parser.add_argument('--use_json_points', action='store_true',
                    help='Load target points from JSON files instead of CSV')
parser.add_argument('--target_point_neighbors', type=int, default=0, choices=range(65),
                    help='Neighborhood threshold in [0,64] for filtering close target points; '
                         'distance threshold is target_point_neighbors / 64.')
parser.add_argument('--render_360_video', action='store_true', help='Render 360-degree video frames')
parser.add_argument('--render_alignment_modes', type=str, default='json',
                    help='Comma-separated render alignment modes: json,post_icp,icp,json_plus_xyz,prealign_opt,json_local_opt')
parser.add_argument('--enable_discrete_axis_alignment', action='store_true',
                    help='Before rendering, brute-force XYZ rotations (0/90/180/270) to align with a reference mesh.')
parser.add_argument('--render_gt_root', type=str,
                    default='',
                    help='GT root for eval-style render alignment, e.g. {root}/{obj}/meshes/model.obj')
parser.add_argument('--render_gt_mesh_relpath', type=str, default='meshes/model.obj',
                    help='Relative GT mesh path under each object for eval-style render alignment.')
parser.add_argument('--post_icp_allow_rescale', action='store_true', default=True,
                    help='Allow extra scale optimization during eval-style post_icp coarse alignment.')
parser.add_argument('--no_post_icp_allow_rescale', dest='post_icp_allow_rescale', action='store_false',
                    help='Disable extra scale optimization during eval-style post_icp coarse alignment.')
parser.add_argument('--reference_mesh_root', type=str, default='',
                    help='Reference root dir, e.g. none_half. Expected path: {root}/outputs/{obj}/{reference_mesh_relpath}')
parser.add_argument('--reference_mesh_relpath', type=str, default='none-p60deg-c_right_2/mesh.ply',
                    help='Relative path under object folder to reference mesh.')
parser.add_argument('--axis_rotation_candidates', type=str, default='0,90,180,270',
                    help='Candidate degrees for X/Y/Z rotations, comma-separated.')
parser.add_argument('--axis_alignment_max_points', type=int, default=1500,
                    help='Max sampled points per mesh for discrete axis alignment.')
parser.add_argument('--render_prealign_root', type=str, default='',
                    help='Root for prealign reference mesh, e.g. none_half (expects outputs/{obj}/{render_prealign_relpath}).')
parser.add_argument('--render_prealign_relpath', type=str, default='none-p60deg-c_right_2/mesh.ply',
                    help='Relative mesh path under each object for prealign_opt mode.')
parser.add_argument('--prealign_yaw_candidates', type=str, default='0,90,180,270',
                    help='Yaw candidate degrees for prealign_opt mode.')
parser.add_argument('--prealign_scale_min', type=float, default=0.1,
                    help='Minimum scale bound for prealign_opt mode.')
parser.add_argument('--prealign_scale_max', type=float, default=5.0,
                    help='Maximum scale bound for prealign_opt mode.')
parser.add_argument('--prealign_n_samples', type=int, default=5000,
                    help='Number of sampled points for prealign_opt distance computation.')
parser.add_argument('--prealign_use_chamfer', action='store_true',
                    help='Use chamfer distance for prealign_opt (default is Hausdorff-like max NN distance).')

parser.add_argument('--output_root', type=str, default='outputs',
                    help='Root directory to save results (default: outputs).')
parser.add_argument('--run_name', type=str, default=None,
                    help='Override the auto-generated run folder name (e.g. "drag-voxel-p1-basic-nb25") '
                         'saved under each object. If unset, falls back to the auto-generated name.')

parser.add_argument('--target_points', type=str, default=None,
                    help='Override target points for ALL objects. JSON string, e.g. \'[[0.4,0,0],[-0.4,0,0]]\'')
parser.add_argument('--override_target_points', action='store_true',
                    help='If set, use --target_points (or params_from_args default) instead of points from --image_list_file.')

parser.add_argument('--feature_w_contact', type=float, default=1.0,
                    help='Weight for contact term in contact feature guidance.')
parser.add_argument('--feature_w_content', type=float, default=0.0,
                    help='Weight for content term in contact feature guidance.')
parser.add_argument('--feature_neighborhood_size', type=int, default=5,
                    help='Neighborhood size in feature grid for contact feature guidance.')



args = parser.parse_args()

axis_rotation_candidates = tuple(int(x.strip()) for x in args.axis_rotation_candidates.split(',') if x.strip())
if len(axis_rotation_candidates) == 0:
    axis_rotation_candidates = (0, 90, 180, 270)

prealign_yaw_candidates = tuple(int(x.strip()) for x in args.prealign_yaw_candidates.split(',') if x.strip())
if len(prealign_yaw_candidates) == 0:
    prealign_yaw_candidates = (0, 90, 180, 270)

supported_render_alignment_modes = ('json', 'post_icp', 'icp', 'json_plus_xyz', 'prealign_opt', 'json_local_opt')
render_alignment_modes = [m.strip() for m in args.render_alignment_modes.split(',') if m.strip()]
if args.enable_discrete_axis_alignment and 'json_plus_xyz' not in render_alignment_modes:
    render_alignment_modes.append('json_plus_xyz')
if len(render_alignment_modes) == 0:
    render_alignment_modes = ['json']
for mode in render_alignment_modes:
    if mode not in supported_render_alignment_modes:
        raise ValueError(
            f"Unsupported render alignment mode '{mode}'. "
            f"Supported: {supported_render_alignment_modes}"
        )

if args.sweep_mode:
    # In sweep mode, wandb.init() will automatically get sweep parameters
    # Don't set a manual run name - let wandb auto-generate unique names
    run = wandb.init(project="multi_step_guidance_schedules")

    # Get the sweep parameters from wandb config and convert from dot notation to nested structure
    flat_config = dict(run.config)

    # Convert dot notation back to nested structure
    multi_step_schedule = {}
    for key, value in flat_config.items():
        if key == 'neighborhood_size':
            args.neighborhood_size = value
        elif '.' in key:
            # Split on the first dot to get step_X.parameter_name
            step_key, param_name = key.split('.', 1)
            if step_key not in multi_step_schedule:
                multi_step_schedule[step_key] = {}
            multi_step_schedule[step_key][param_name] = value
        else:
            # Handle any non-dot parameters
            multi_step_schedule[key] = value

    validate_schedule(multi_step_schedule)

    use_feature_supervision = (args.guidance_mode == 'feature')

    new_config = {'sparse_structure_sampler': {'args': {
        'guidance_strategy': args.guidance_strategy,
        'guidance_mode': args.guidance_mode,
        'pre_denoising_mode': args.pre_denoising_mode,
        'guidance_strength': args.guidance_strength,
        'guidance_kwargs': {'w_pos': args.w_pos,
                            'w_neg': args.w_neg,
                            'w_empty': 0.0,
                            'neighborhood_size': args.neighborhood_size,
                            'use_feature_supervision': use_feature_supervision},
        'multi_step_schedule': multi_step_schedule,
        'xt_guidance_mode': args.xt_guidance_mode,
        'use_new_guidance': args.use_new_guidance,
    }}}

    # Huggingface checkpoint
    pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")
    # local checkpoint
    # pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("amodal3r_model")
    pipeline, config = Amodal3RImageTo3DPipeline._reinit_ss_sampler(pipeline,
                                                                    new_args=new_config)
    pipeline.cuda()

    pipeline, config = Amodal3RImageTo3DPipeline._reinit_ss_sampler(pipeline, new_args=new_config)
    pipeline.cuda()

    if args.guidance_mode == 'feature' or args.use_new_guidance:
        ss_encoder = pipeline.models.get('sparse_structure_encoder', None)
        if ss_encoder is not None:
            sampler = pipeline.sparse_structure_sampler
            gs = getattr(sampler, "guidance_strategy", None)
            if gs is not None:
                if hasattr(gs, "encoder"):
                    gs.encoder = ss_encoder
                elif hasattr(gs, "_drag_strategy") and hasattr(gs._drag_strategy, "encoder"):
                    gs._drag_strategy.encoder = ss_encoder

    guidance_params, vis_params, log_params = params_from_args(args)

    # Add sweep run ID to output path to prevent collisions between sweep runs
    sweep_run_id = run.id
    log_params['cfg_codename'] = f"{log_params['cfg_codename']}_sweep_{sweep_run_id}"

    arg_config = {}
    config['guidance_params'] = guidance_params
    config['vis_params'] = vis_params
    config['log_params'] = log_params

    log_params['output_root'] = args.output_root

    # Log the sweep parameters for this run
    sweep_params_dict_wandb = multi_step_schedule.copy()
    if 'neighborhood_size' in flat_config:
        sweep_params_dict_wandb['neighborhood_size'] = flat_config['neighborhood_size']
    wandb.log({"sweep_params": sweep_params_dict_wandb}, step=0)

else:
    # Load multi-step guidance schedule from YAML file
    guidance_schedule_config_file = 'config_guidance/multi_step_guidance_schedules.yaml'
    multi_step_schedule = load_schedule_from_yaml(
        guidance_schedule_config_file, args.guidance_schedule)
    validate_schedule(multi_step_schedule)

    use_feature_supervision = (args.guidance_mode == 'feature')

    new_config = {'sparse_structure_sampler': {'args': {
        'guidance_strategy': args.guidance_strategy,
        'guidance_mode': args.guidance_mode,
        'pre_denoising_mode': args.pre_denoising_mode,
        'guidance_strength': args.guidance_strength,
        'guidance_kwargs': {'w_pos': args.w_pos,
                            'w_neg': args.w_neg,
                            'w_empty': 0.0,
                            'neighborhood_size': args.neighborhood_size,
                            'use_feature_supervision': use_feature_supervision},
        'multi_step_schedule': multi_step_schedule,
        'xt_guidance_mode': args.xt_guidance_mode,
        'use_new_guidance': args.use_new_guidance,
    }}}

    # Huggingface checkpoint
    pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")
    pipeline, config = Amodal3RImageTo3DPipeline._reinit_ss_sampler(pipeline,
                                                                    new_args=new_config)
    pipeline.cuda()

    if args.guidance_mode == 'feature' or args.use_new_guidance:
        ss_encoder = pipeline.models.get('sparse_structure_encoder', None)
        if ss_encoder is not None:
            sampler = pipeline.sparse_structure_sampler
            gs = getattr(sampler, "guidance_strategy", None)
            if gs is not None:
                if hasattr(gs, "encoder"):
                    gs.encoder = ss_encoder
                elif hasattr(gs, "_drag_strategy") and hasattr(gs._drag_strategy, "encoder"):
                    gs._drag_strategy.encoder = ss_encoder

    guidance_params, vis_params, log_params = params_from_args(args)

    # ✅ IMPORTANT: respect CLI --output_root in NON-sweep mode too
    log_params['output_root'] = args.output_root

    config['guidance_params'] = guidance_params
    config['vis_params'] = vis_params
    config['log_params'] = log_params

    run = wandb.init(project="Amodal3R",
                     name=log_params['cfg_codename'], config=config)

if args.use_json_points:
    # Load target points from JSON files.
    images, masks, obj_names, \
        target_points_list, target_directions_list, \
        image_names_list, image_paths_list = load_image_list_from_json(
        args.image_list_file, args.input_dir, args.num_target_points,
        args.alignment_params_dir, args.alignment_suffix,
        args.target_point_neighbors
    )
    print("Using JSON files for target points")
else:
    # Load target points from the CSV file.
    images, masks, obj_names, \
        target_points_list, target_directions_list, \
        image_names_list, image_paths_list = load_image_list(
        args.image_list_file, args.input_dir, args.num_target_points,
        args.target_point_neighbors
    )
    print("Using CSV files for target points")

if args.crop_step > 0:
    images, masks = image_augment(images, masks,
                                  args.crop_step, args.crop_width, args.crop_mode, args.pad)

loss_dict_list = []
loss_dict_progress_by_obj = {}
error_dict_progress_by_obj = {}
# for i, (image, mask, output_name) in enumerate(zip(images, masks, output_names)):
for i, (image, mask, obj_name) in enumerate(zip(images, masks, obj_names)):
    print(f"Processing {obj_name}...")

    current_guidance_params = guidance_params.copy()

    if args.override_target_points:
        if args.target_points is not None:
            try:
                override_pts = json.loads(args.target_points)
            except json.JSONDecodeError as e:
                raise ValueError(f"--target_points is not valid JSON: {e}")
            current_guidance_params['target_point'] = override_pts
            print(f"Using target points FROM CLI: {override_pts}")
        else:
            # fall back to params_from_args default (already in current_guidance_params)
            print(f"Using target points FROM params_from_args: {current_guidance_params.get('target_point')}")
    else:
        current_guidance_params['target_point'] = target_points_list[i]
        print(f"Using target points FROM FILE: {target_points_list[i]}")

    if args.use_dir:
        current_guidance_params['target_direction'] = target_directions_list[i]
        print(f"Using target directions: {target_directions_list[i]}")


    # Update log_params with current object name and config codename
    current_log_params = log_params.copy()
    cfg_codename = current_log_params['cfg_codename']
    output_name = os.path.join(obj_name, cfg_codename)
    current_log_params['output_name'] = output_name
    current_log_params['obj_name'] = obj_name
    current_log_params['image_name'] = image_names_list[i]
    current_log_params['image_path'] = image_paths_list[i]

    # Create a copy of config with updated guidance params for this image
    current_config = config.copy()
    current_config['guidance_params'] = current_guidance_params
    current_config['log_params'] = current_log_params

    # --- compute target_feats for denoiser feature guidance (v0) ---
    if current_guidance_params.get('feature_guidance', {}).get('enabled', False):
        flow_model = pipeline.models['sparse_structure_flow_model']
        device = flow_model.device
        if isinstance(image, list):
            image0 = image[0]
            mask0 = mask[0]
        else:
            image0 = image
            mask0 = mask

        pre_img, pre_mask, pre_mask_occ = pipeline.preprocess_image_w_mask(image0, mask0, kernel_size=3)
        cond_stage_1 = pipeline.get_cond_w_masks([pre_img], [pre_mask], [pre_mask_occ], mask_encode_type="patcher",
                                                 stage="ss")
        cond_ref = cond_stage_1['cond'][:1].to(device)

        torch.manual_seed(args.seed)
        reso = flow_model.resolution
        x_t_ref = torch.randn(1, flow_model.in_channels, reso, reso, reso, device=device)

        t_ref = 1.0
        target_feats = compute_target_features(
            flow_model, x_t_ref, t_ref, cond_ref,
            current_guidance_params['feature_guidance']['layers']
        )

        visible_mask = 1.0 - torch.from_numpy(pre_mask).float()
        current_guidance_params['feature_guidance']['target_feats'] = target_feats
        current_guidance_params['feature_guidance']['mask_img'] = visible_mask

        current_config['guidance_params'] = current_guidance_params

    if isinstance(image, list):
        # If we have multiple cropped images, process them in a batch
        print(f"Batch processing {len(image)} cropped images for {obj_name}...")
        # log the images to wandb (first concatenate them horizontally)
        image_cat = np.concatenate([np.array(img) for img in image], axis=1)
        wandb.log({f'input/{obj_name}': wandb.Image(image_cat)}, step=0)
        outputs, loss_dict, ss_output = run_inference(pipeline, image, mask, output_name=output_name,
                                                      remote=args.remote, config=current_config, seed=args.seed)
    else:
        # Single image processing
        print(f"Processing single image for {obj_name}...")
        wandb.log({f'input/{obj_name}': wandb.Image(image)}, step=0)
        outputs, loss_dict, ss_output = run_inference(pipeline, [image], [mask], output_name=output_name,
                                                      remote=args.remote, config=current_config, seed=args.seed)

    current_image_path = image_paths_list[i]
    for alignment_mode in render_alignment_modes:
        mode_output_root = os.path.join(args.render_output_dir, alignment_mode)

        if args.render_all_views:
            try:
                print(f"\n🎬 Rendering all views for {obj_name} with mode={alignment_mode}...")
                object_render_dir = os.path.join(mode_output_root, obj_name)
                saved_files = render_inputview_all_and_save_from_path(
                    outputs=outputs,
                    image_path=current_image_path,
                    output_dir=object_render_dir,
                    apply_normalization=True,
                    alignment_params_dir=args.alignment_params_dir,
                    alignment_suffix=args.alignment_suffix,
                    alignment_mode=alignment_mode,
                    reference_mesh_root=args.reference_mesh_root,
                    reference_mesh_relpath=args.reference_mesh_relpath,
                    enable_discrete_axis_alignment=(alignment_mode == 'json_plus_xyz'),
                    axis_rotation_candidates=axis_rotation_candidates,
                    axis_alignment_max_points=args.axis_alignment_max_points,
                    prealign_root=args.render_prealign_root,
                    prealign_mesh_relpath=args.render_prealign_relpath,
                    prealign_yaw_candidates=prealign_yaw_candidates,
                    prealign_scale_min=args.prealign_scale_min,
                    prealign_scale_max=args.prealign_scale_max,
                    prealign_n_samples=args.prealign_n_samples,
                    prealign_use_chamfer=args.prealign_use_chamfer,
                    render_gt_root=args.render_gt_root,
                    render_gt_mesh_relpath=args.render_gt_mesh_relpath,
                    post_icp_allow_rescale=args.post_icp_allow_rescale,
                )
                print(f"✅ [{alignment_mode}] Rendered {len(saved_files)} views for {obj_name}")
                if len(saved_files) > 0 and 'wandb' in globals():
                    sample_image = Image.open(saved_files[0])
                    wandb.log({f'rendered_views_sample/{alignment_mode}/{obj_name}': wandb.Image(sample_image)}, step=0)
            except Exception as e:
                print(f"❌ [{alignment_mode}] Failed to render views for {obj_name}: {e}")

        if args.render_360_video:
            try:
                print(f"\n🎥 Rendering 360° video frames for {obj_name} with mode={alignment_mode}...")
                video_render_dir = os.path.join(mode_output_root, obj_name, "360_video")
                video_frames = render_video_360_from_first_view(
                    outputs=outputs,
                    image_path=current_image_path,
                    output_dir=video_render_dir,
                    apply_normalization=True,
                    alignment_params_dir=args.alignment_params_dir if hasattr(args, 'alignment_params_dir') else '',
                    alignment_suffix=args.alignment_suffix if hasattr(args, 'alignment_suffix') else '_converted_points',
                    num_frames=360,
                    obj_name=obj_name,
                    alignment_mode=alignment_mode,
                    reference_mesh_root=args.reference_mesh_root,
                    reference_mesh_relpath=args.reference_mesh_relpath,
                    enable_discrete_axis_alignment=(alignment_mode == 'json_plus_xyz'),
                    axis_rotation_candidates=axis_rotation_candidates,
                    axis_alignment_max_points=args.axis_alignment_max_points,
                    prealign_root=args.render_prealign_root,
                    prealign_mesh_relpath=args.render_prealign_relpath,
                    prealign_yaw_candidates=prealign_yaw_candidates,
                    prealign_scale_min=args.prealign_scale_min,
                    prealign_scale_max=args.prealign_scale_max,
                    prealign_n_samples=args.prealign_n_samples,
                    prealign_use_chamfer=args.prealign_use_chamfer,
                    render_gt_root=args.render_gt_root,
                    render_gt_mesh_relpath=args.render_gt_mesh_relpath,
                    post_icp_allow_rescale=args.post_icp_allow_rescale,
                )
                print(f"✅ [{alignment_mode}] Generated {len(video_frames)} video frames for {obj_name}")
                if len(video_frames) > 0:
                    first_frame = Image.open(video_frames[0])
                    wandb.log({f'360_video_sample/{alignment_mode}/{obj_name}': wandb.Image(first_frame)}, step=0)
            except Exception as e:
                print(f"❌ [{alignment_mode}] Failed to render 360° video for {obj_name}: {e}")

    loss_dict_list.append(loss_dict)
    loss_dict_progress_by_obj[obj_name] = ss_output['loss_dict']  # which should be a list
    error_dict_progress_by_obj[obj_name] = ss_output['error_dict']  # which should be a list

# loss_dict_overall = {k: sum(d[k] for d in loss_dict_list) / len(loss_dict_list) for k in loss_dict_list[0] if k != 'main_loss_name'}
# # Log overall loss
# for key in loss_dict_overall:
#     wandb.log({f'final_{key}/all_objects': loss_dict_overall[key]}, step=0)
# main_loss_name = loss_dict_list[0]['main_loss_name']
# wandb.log({f'final_loss_total/all_objects': loss_dict_overall[main_loss_name]}, step=0)

# # wandb.log({f'loss_overall/all_objects': loss_dict_overall['loss_overall']}, step=0)
# # wandb.log({f'loss_occ/all_objects': loss_dict_overall['loss_occ']}, step=0)
# # wandb.log({f'loss_lpips_best/all_objects': loss_dict_overall['loss_lpips_best']}, step=0)
# # wandb.log({f'loss_lpips_avg/all_objects': loss_dict_overall['loss_lpips_avg']}, step=0)

# n_step = len(ss_output['loss_dict'])
# keys = ss_output['loss_dict'][0].keys()

# for i in range(n_step):
#     for obj_name in loss_dict_progress_by_obj:
#         main_loss_name = loss_dict_progress_by_obj[obj_name][i]['main_loss_name']
#         wandb.log({f'loss_total/{obj_name}': loss_dict_progress_by_obj[obj_name][i][main_loss_name]}, step=i)
#         for key in keys:
#             if key == 'main_loss_name':
#                 continue
#             wandb.log({f'{key}/{obj_name}': loss_dict_progress_by_obj[obj_name][i][key]}, step=i)
#         for key in error_dict_progress_by_obj[obj_name][i]:
#             wandb.log({f'{key}/{obj_name}': error_dict_progress_by_obj[obj_name][i][key]}, step=i)

# Finish the run
wandb.finish()
