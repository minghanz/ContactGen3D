from inference import run_inference
from amodal3r.pipelines import Amodal3RImageTo3DPipeline
import argparse
from PIL import Image
import os
import numpy as np
from amodal3r.utils import wandb_stub as wandb
import json
import csv
from amodal3r.utils.multi_step_schedule_utils import load_schedule_from_yaml, validate_schedule
from amodal3r.utils.main_utils import load_image_list, image_augment, load_image_list_from_json
from render_from_camera_frame import (
    render_inputview_all_and_save_from_path,
    render_video_360_from_first_view,
)
import torch
import amodal3r.models as models

os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # for deterministic results


def params_from_args(args):
    guidance_params = {
        'target_point': [[0.4, 0, 0], [-0.4, 0, 0]] if args.num_target_points == 2 else [[0.4, 0, 0]],
        # Example target points
        'guidance_strength': args.guidance_strength,  # Example guidance strength
        'grad_norm_ref': args.grad_norm_ref,
    }
    if args.use_dir:
        guidance_params['target_direction'] = [[-1, 0, 0], [1, 0, 0]] if args.num_target_points == 2 else [[-1, 0, 0]]

    vis_params = {
        'visualize_voxels': True,
        'voxel_vis_method': 'scatter',
        'collate': True,
        'render_glb': args.render_glb,
        'save_gs': args.save_gs,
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
        guidance_codename = guidance_codename + f"-p{args.num_target_points}"
        if args.use_dir:
            guidance_codename = guidance_codename + f'-dir'
        if args.w_pos != 1.0:
            guidance_codename = guidance_codename + f'p{args.w_pos}'
        if args.w_neg != 1.0:
            guidance_codename = guidance_codename + f'n{args.w_neg}'
        if args.w_empty != 0.0:
            guidance_codename = guidance_codename + f'e{args.w_empty}'
            if args.penalty_shrink_only:
                guidance_codename = guidance_codename + f'shrink'
        if args.loss_as_mean:
            guidance_codename = guidance_codename + f'-mean'
        guidance_codename = guidance_codename + f'-{args.guidance_schedule}'
        # guidance_codename = guidance_codename + f'-g{args.guidance_strength:.0f}'
        if args.guidance_strategy == 'drag':
            guidance_codename = guidance_codename + f'-nb{args.neighborhood_size}'
            if (
                getattr(args, 'guidance_mode', None) == 'voxel'
                and getattr(args, 'drag_voxel_ref_value_mode', 'final_unguided_x0') != 'final_unguided_x0'
            ):
                guidance_codename = guidance_codename + f"-ref{args.drag_voxel_ref_value_mode}"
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

    if args.log_postfix:
        log_params['cfg_codename'] += f'-{args.log_postfix}'
    log_params['no_intr'] = args.no_intr

    # Store the output root in log_params for inference.py.
    if getattr(args, "output_root", None):
        log_params["output_root"] = args.output_root

    return guidance_params, vis_params, log_params


def load_encoder_from_args(args):
    """Load 3D encoder (optional). Returns encoder or None.
    Follows dataset_toolkits/encode_ss_latent.py style.
    """
    # If user did not provide any encoder spec, skip
    if not hasattr(args, 'enc_pretrained') and not hasattr(args, 'enc_model'):
        return None
    try:
        if getattr(args, 'enc_model', None) in [None, 'None', '']:
            enc_pretrained = getattr(args, 'enc_pretrained', None)
            if enc_pretrained is None:
                return None
            encoder = models.from_pretrained(enc_pretrained).eval().cuda()
            for p in encoder.parameters():
                p.requires_grad = False
            print(f"[INFO] Loaded encoder: {enc_pretrained}")
            return encoder
        else:
            model_root = getattr(args, 'model_root', 'results')
            enc_model = args.enc_model
            ckpt = getattr(args, 'enc_ckpt', None)
            if ckpt is None:
                return None
            # Load from local config/ckpt
            import json
            from easydict import EasyDict as edict
            cfg = edict(json.load(open(os.path.join(model_root, enc_model, 'config.json'), 'r')))
            encoder = getattr(models, cfg.models.encoder.name)(**cfg.models.encoder.args).cuda()
            ckpt_path = os.path.join(model_root, enc_model, 'ckpts', f'encoder_{ckpt}.pt')
            encoder.load_state_dict(torch.load(ckpt_path), strict=False)
            encoder.eval()
            for p in encoder.parameters():
                p.requires_grad = False
            return encoder
    except Exception as e:
        print(f"[WARN] Encoder not loaded: {e}")
        return None


parser = argparse.ArgumentParser(
    description="Run Amodal3R inference on images.")
parser.add_argument('--image_list_file', type=str,
                    default='datasets/gso/obj_list_interesting2.csv',
                    help='Path to the input image list file.')
parser.add_argument('--input_dir', type=str,
                    default='datasets/gso/',
                    help='Path to the input image directory.')
parser.add_argument('--remote', action='store_true',
                    help='Use remote rendering.')
parser.add_argument('--guidance_strategy', '-gs', type=str,
                    default='nearest_line',
                    choices=['nearest_line', 'sampled_ray', \
                             'combined', 'none', 'drag'],
                    help='Guidance strategy to use for inference.')
parser.add_argument('--guidance_mode', '-gm', type=str,
                    default='none',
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
parser.add_argument('--use_new_guidance', action='store_true',
                    help='Use new guidance implementation.')
parser.add_argument('--seed', type=int, default=1,
                    help='Random seed for reproducibility.')
parser.add_argument('--num_target_points', type=int, default=2,
                    help='Number of target points for guidance.')
parser.add_argument(
    '--target_point_neighbors',
    type=int,
    default=0,
    choices=range(0, 65),
    help='Deduplicate close target points by threshold=target_point_neighbors/64 (0-64).',
)
parser.add_argument('--use_dir', action='store_true',
                    help='Use target direction for guidance.')
parser.add_argument('--w_pos', type=float, default=1.0,
                    help='Weight for position guidance.')
parser.add_argument('--w_neg', type=float, default=1.0,
                    help='Weight for negative position guidance.')
parser.add_argument('--w_empty', type=float, default=0.0,
                    help='Weight for source occupancy penalty.')
parser.add_argument('--penalty_shrink_only', action='store_true',
                    help='Only penalize shrinking in source occupancy penalty.')
parser.add_argument('--loss_as_mean', action='store_true',
                    help='Compute loss as sum instead of mean.')

parser.add_argument(
    '--alignment_params_dir',
    type=str,
    default=None,
    help='Directory containing per-object JSON files for target points/directions.'
)
parser.add_argument(
    '--alignment_suffix',
    type=str,
    default='_converted_points.json',
    help='JSON filename suffix. Actual filename is {obj_name}{alignment_suffix}.'
)
parser.add_argument(
    '--prefer_json_points',
    action='store_true',
    help='If set, prefer loading target points/directions from JSON in alignment_params_dir; fallback to CSV/default.'
)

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
parser.add_argument('--render_all_views', action='store_true',
                    help='Render and save all views defined in metadata.json for each object.')
parser.add_argument('--render_360_video', action='store_true',
                    help='Render and save 360-degree video frames for each object.')
parser.add_argument('--render_output_dir', type=str, default='outputs_rendered',
                    help='Output root directory for rendered all-view images and 360 video frames.')
parser.add_argument('--render_align_methods', type=str, default='json',
                    help='Comma-separated render alignment methods: json, json_xyz, json_local_opt, root_yaw_scale, all.')
parser.add_argument('--render_prealign_root', type=str, default='',
                    help='Optional root path for pre-render discrete XYZ alignment, e.g. datasets/none_half.')
parser.add_argument('--render_prealign_variant', type=str, default='none-p60deg-c_right_2',
                    help='Variant subdir under {render_prealign_root}/outputs/{obj}/, e.g. none-p60deg-c_right_2.')
parser.add_argument('--render_xyz_align_samples', type=int, default=1024,
                    help='Number of sampled points for json_xyz discrete XYZ alignment search.')
parser.add_argument('--render_root_align_samples', type=int, default=4096,
                    help='Number of sampled points for root_yaw_scale alignment.')
parser.add_argument('--render_root_align_scale_min', type=float, default=0.1,
                    help='Min scale bound for root_yaw_scale optimization.')
parser.add_argument('--render_root_align_scale_max', type=float, default=5.0,
                    help='Max scale bound for root_yaw_scale optimization.')
parser.add_argument('--render_root_align_use_chamfer', action='store_true',
                    help='Use Chamfer distance for root_yaw_scale; default is Hausdorff.')
parser.add_argument('--render_json_local_scale_ratio_min', type=float, default=0.8,
                    help='Min local scale ratio around JSON scale for json_local_opt.')
parser.add_argument('--render_json_local_scale_ratio_max', type=float, default=1.25,
                    help='Max local scale ratio around JSON scale for json_local_opt.')
parser.add_argument('--render_json_local_n_samples', type=int, default=4096,
                    help='Number of sampled points for json_local_opt local refinement.')
parser.add_argument('--render_json_local_use_chamfer', action='store_true',
                    help='Use Chamfer distance for json_local_opt; default is Hausdorff.')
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
parser.add_argument('--grad_norm_ref', type=str, default='x0',
                    choices=['x0', 'const', 'none'],
                    help='Gradient normalization mode.')
parser.add_argument('--feature_loss_type', type=str, default='l2',
                    choices=['l2', 'cosine'],
                    help='Loss type for feature space matching: l2 or cosine similarity.')
parser.add_argument('--feature_ref_source', type=str, default='encoder',
                    choices=['encoder', 'latent'],
                    help='Feature template reference source: encoder(ref_ss) or latent(final_unguided_x0).')
parser.add_argument('--disable_feature_translation', action='store_true',
                    help='Disable %%4 translation in feature template loss.')
# Optional encoder args
parser.add_argument('--enc_pretrained', type=str, default='microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16',
                    help='Pretrained 3D encoder name/path (optional).')
parser.add_argument('--model_root', type=str, default='results',
                    help='Local model root for custom encoder (optional).')
parser.add_argument('--enc_model', type=str, default=None,
                    help='Custom encoder model name (optional).')
parser.add_argument('--enc_ckpt', type=str, default=None,
                    help='Custom encoder checkpoint id (optional).')
parser.add_argument('--sweep_mode', action='store_true',
                    help='Enable sweep mode for hyperparameter tuning.')
parser.add_argument('--neighborhood_size', type=int, default=25,
                    help='Neighborhood size for drag guidance.')
parser.add_argument('--fix_to_pred', action='store_true',
                    help='the target points will be fixed to a distance to the pred mesh. ')
parser.add_argument('--offset_to_pred', type=float, default=0.0, help='Offset from the predicted mesh to target points')
parser.add_argument('--no_intr', action='store_true',
                    help='Disable LPIPS loss. Use this for images without known intrinsics.')
parser.add_argument('--log_postfix', type=str, default='', help='Postfix to add to the run name.')

parser.add_argument(
    '--output_root',
    type=str,
    default=None,
    help='Root directory for ALL outputs (default: ./outputs).'
)

# ---------------- Phase1: dynamic anchors (xt_direct + drag + voxel) ----------------
parser.add_argument(
    '--dynamic_anchors',
    action='store_true',
    help='Enable dynamic source anchors for xt_direct + drag + voxel (Phase1).'
)
parser.add_argument(
    '--anchor_warmup_steps',
    type=int,
    default=0,
    help='Do not update anchors in the first N denoising steps.'
)
parser.add_argument(
    '--anchor_update_every_k',
    type=int,
    default=1,
    help='Update anchors every K denoising steps.'
)
parser.add_argument(
    '--anchor_min_improve',
    type=float,
    default=0.0,
    help='Hysteresis threshold: update anchor only if old_dist - new_dist >= this value (voxel L2).'
)
parser.add_argument(
    '--anchor_verbose',
    action='store_true',
    default=True,
    help='Print anchor update logs.'
)
parser.add_argument(
    '--no_anchor_verbose',
    action='store_false',
    dest='anchor_verbose',
    help='Disable anchor update logs.'
)

# ---------------- drag(voxel)+xt_*: position/value separation (ref value source) ----------------
parser.add_argument(
    '--drag_voxel_ref_value_mode',
    type=str,
    default='final_unguided_x0',
    choices=[
        'final_unguided_x0',            # baseline: fixed ref values from final unguided x0 decode
        'per_step_unguided_current_xt', # new: ref values from CURRENT step unguided branch (no-grad decode)
    ],
    help='Voxel drag: where to get source-side reference occupancy values for edit loss.'
)
parser.add_argument(
    '--drag_voxel_ref_value_start_step',
    type=int,
    default=0,
    help='Enable per-step unguided ref values only after this denoising step_idx (0-based).'
)
parser.add_argument(
    '--drag_voxel_ref_value_start_t',
    type=float,
    default=None,
    help='Enable per-step unguided ref values only when t <= this threshold (e.g. 0.8). If set together with start_step, both conditions must pass.'
)
parser.add_argument(
    '--drag_voxel_ref_value_verbose',
    action='store_true',
    default=True,
    help='Print debug logs for per-step unguided ref values.'
)
parser.add_argument(
    '--no_drag_voxel_ref_value_verbose',
    action='store_false',
    dest='drag_voxel_ref_value_verbose',
    help='Disable debug logs for per-step unguided ref values.'
)

# ---------------- batching control for multi-image input ----------------
parser.add_argument(
    '--batch_size',
    type=int,
    default=0,
    help='If > 0, chunk multi-image inputs into batches of this size (helps VRAM and enables batch>1 runs).'
)

args = parser.parse_args()


def parse_render_align_methods(method_str):
    supported = ['json', 'json_xyz', 'json_local_opt', 'root_yaw_scale']
    tokens = [t.strip() for t in (method_str or '').split(',') if t.strip()]
    if not tokens:
        return ['json']
    if 'all' in tokens:
        return supported
    out = []
    for t in tokens:
        if t not in supported:
            print(f"[render] ignore unknown align method: {t}")
            continue
        if t not in out:
            out.append(t)
    return out if out else ['json']


render_align_methods = parse_render_align_methods(args.render_align_methods)
print(f"[render] selected alignment methods: {render_align_methods}")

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

    encoder = load_encoder_from_args(args)
    # Build guidance_kwargs conditionally
    guidance_kwargs = {
        'w_pos': args.w_pos,
        'w_neg': args.w_neg,
        'neighborhood_size': args.neighborhood_size,
        'w_empty': args.w_empty,
        'penalty_shrink_only': args.penalty_shrink_only,
        'loss_as_mean': args.loss_as_mean,
        'use_distance_weighting': True,  # effective when use_new_guidance=True
        'distance_mode': 'global_min',  # effective when use_new_guidance=True
        'grad_norm_ref': args.grad_norm_ref,  # effective when use_new_guidance=True
        'encoder': encoder,

        # -------- drag(voxel)+xt_*: position/value separation (ref value source) --------
        'drag_voxel_ref_value_mode': args.drag_voxel_ref_value_mode,
        'drag_voxel_ref_value_start_step': args.drag_voxel_ref_value_start_step,
        'drag_voxel_ref_value_start_t': args.drag_voxel_ref_value_start_t,
        'drag_voxel_ref_value_verbose': args.drag_voxel_ref_value_verbose,
    }
    # Only add feature_loss_type when using feature mode
    if args.guidance_mode == 'feature':
        guidance_kwargs['feature_loss_type'] = args.feature_loss_type
        guidance_kwargs['feature_ref_source'] = args.feature_ref_source
        guidance_kwargs['feature_use_translation'] = not args.disable_feature_translation

    new_config = {'sparse_structure_sampler': {'args': {
        'guidance_strategy': args.guidance_strategy,
        'guidance_mode': args.guidance_mode,
        'pre_denoising_mode': args.pre_denoising_mode,
        'guidance_kwargs': guidance_kwargs,
        'multi_step_schedule': multi_step_schedule,
        'xt_guidance_mode': args.xt_guidance_mode,
        'use_new_guidance': args.use_new_guidance,
        'guidance_strength': args.guidance_strength,  # effective when use_new_guidance=True
    }}}

    # Huggingface checkpoint
    pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")
    # local checkpoint
    # pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("amodal3r_model")
    pipeline, config = Amodal3RImageTo3DPipeline._reinit_ss_sampler(pipeline,
                                                                    new_args=new_config)
    pipeline.cuda()

    guidance_params, vis_params, log_params = params_from_args(args)

    # Add sweep run ID to output path to prevent collisions between sweep runs
    sweep_run_id = run.id
    log_params['cfg_codename'] = f"{log_params['cfg_codename']}_sweep_{sweep_run_id}"

    arg_config = {}
    config['guidance_params'] = guidance_params
    config['vis_params'] = vis_params
    config['log_params'] = log_params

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

    encoder = load_encoder_from_args(args)
    # Build guidance_kwargs conditionally
    guidance_kwargs = {
        'w_pos': args.w_pos,
        'w_neg': args.w_neg,
        'neighborhood_size': args.neighborhood_size,
        'w_empty': args.w_empty,
        'penalty_shrink_only': args.penalty_shrink_only,
        'loss_as_mean': args.loss_as_mean,
        'use_distance_weighting': True,
        'distance_mode': 'global_min',
        'grad_norm_ref': args.grad_norm_ref,
        'encoder': encoder,

        # -------- Phase1 dynamic anchors controls (scheme B) --------
        'dynamic_anchors': args.dynamic_anchors,
            'anchor_warmup_steps': args.anchor_warmup_steps,
            'anchor_update_every_k': args.anchor_update_every_k,
            'anchor_min_improve': args.anchor_min_improve,
            'anchor_verbose': args.anchor_verbose,

            # -------- drag(voxel)+xt_*: position/value separation (ref value source) --------
            'drag_voxel_ref_value_mode': args.drag_voxel_ref_value_mode,
            'drag_voxel_ref_value_start_step': args.drag_voxel_ref_value_start_step,
            'drag_voxel_ref_value_start_t': args.drag_voxel_ref_value_start_t,
            'drag_voxel_ref_value_verbose': args.drag_voxel_ref_value_verbose,
        }
    # Only add feature_loss_type when using feature mode
    if args.guidance_mode == 'feature':
        guidance_kwargs['feature_loss_type'] = args.feature_loss_type
        guidance_kwargs['feature_ref_source'] = args.feature_ref_source
        guidance_kwargs['feature_use_translation'] = not args.disable_feature_translation

    new_config = {'sparse_structure_sampler': {'args': {
        'guidance_strategy': args.guidance_strategy,
        'guidance_mode': args.guidance_mode,
        'pre_denoising_mode': args.pre_denoising_mode,
        'guidance_kwargs': guidance_kwargs,
        'multi_step_schedule': multi_step_schedule,
        'xt_guidance_mode': args.xt_guidance_mode,
        'use_new_guidance': args.use_new_guidance,
        'guidance_strength': args.guidance_strength,
    }}}

    # Huggingface checkpoint
    pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")
    # local checkpoint
    # pipeline, _ = Amodal3RImageTo3DPipeline.from_pretrained("amodal3r_model")
    pipeline, config = Amodal3RImageTo3DPipeline._reinit_ss_sampler(pipeline,
                                                                    new_args=new_config)
    pipeline.cuda()

    guidance_params, vis_params, log_params = params_from_args(args)

    config['guidance_params'] = guidance_params
    config['vis_params'] = vis_params
    config['log_params'] = log_params

    # Initialize Weights & Biases (one for all objects)
    run = wandb.init(project="Amodal3R",
                     name=log_params['cfg_codename'], config=config)

if args.prefer_json_points:
    if not args.alignment_params_dir:
        raise ValueError("--prefer_json_points requires --alignment_params_dir")
    images, masks, obj_names, \
        target_points_list, target_directions_list, \
        image_names_list, image_paths_list = load_image_list_from_json(
        args.image_list_file,
        args.input_dir,
        args.num_target_points,
        alignment_params_dir=args.alignment_params_dir,
        alignment_suffix=args.alignment_suffix,
        prefer_json=True,
        target_point_neighbors=args.target_point_neighbors,
    )
else:
    images, masks, obj_names, \
        target_points_list, target_directions_list, \
        image_names_list, image_paths_list = load_image_list(
        args.image_list_file, args.input_dir, args.num_target_points,
        target_point_neighbors=args.target_point_neighbors
    )

if args.crop_step > 0:
    images, masks = image_augment(images, masks,
                                  args.crop_step, args.crop_width, args.crop_mode, args.pad)

loss_dict_list = []
loss_dict_progress_by_obj = {}
error_dict_progress_by_obj = {}
# for i, (image, mask, output_name) in enumerate(zip(images, masks, output_names)):
for i, (image, mask, obj_name) in enumerate(zip(images, masks, obj_names)):
    print(f"Processing {obj_name}...")

    # Update guidance_params with target points and direction for this specific image
    current_guidance_params = guidance_params.copy()
    current_guidance_params['target_point'] = target_points_list[i]
    print(f"Using target points: {target_points_list[i]}")
    if args.use_dir:
        current_guidance_params['target_direction'] = target_directions_list[i]
        print(f"Using target directions: {target_directions_list[i]}")

    # Update log_params with current object name and config codename
    current_log_params = log_params.copy()
    cfg_codename = current_log_params['cfg_codename']
    output_name = os.path.join(obj_name, cfg_codename)
    current_log_params['output_name'] = output_name
    current_log_params['obj_name'] = obj_name

    # Handle both single image and image group cases
    if isinstance(image_names_list[i], list):
        # Multiple images - use the first image's info for logging
        current_log_params['image_name'] = image_names_list[i][0]
        current_log_params['image_path'] = image_paths_list[i][0]
    else:
        # Single image
        current_log_params['image_name'] = image_names_list[i]
        current_log_params['image_path'] = image_paths_list[i]

    # Create a copy of config with updated guidance params for this image
    current_config = config.copy()
    current_config['guidance_params'] = current_guidance_params
    current_config['log_params'] = current_log_params

    if isinstance(image, list):
        print(f"Batch processing {len(image)} images for {obj_name}...")

        # log concatenated input images (keep your existing logging)
        image_cat = np.concatenate([np.array(img) for img in image], axis=1)
        wandb.log({f'input/{obj_name}': wandb.Image(image_cat)}, step=0)

        if args.batch_size and args.batch_size > 0 and len(image) > args.batch_size:
            # Chunk into smaller batches
            for bi in range(0, len(image), args.batch_size):
                img_chunk = image[bi:bi + args.batch_size]
                msk_chunk = mask[bi:bi + args.batch_size]

                chunk_name = f"{output_name}/chunk_{bi:03d}"
                print(f"  -> chunk [{bi}:{bi + len(img_chunk)}], output={chunk_name}")

                outputs, loss_dict, ss_output = run_inference(
                    pipeline, img_chunk, msk_chunk,
                    output_name=chunk_name,
                    remote=args.remote, config=current_config, seed=args.seed, args=args
                )
        else:
            outputs, loss_dict, ss_output = run_inference(
                pipeline, image, mask,
                output_name=output_name,
                remote=args.remote, config=current_config, seed=args.seed, args=args
            )
    else:
        # Single image processing
        print(f"Processing single image for {obj_name}...")
        wandb.log({f'input/{obj_name}': wandb.Image(image)}, step=0)
        outputs, loss_dict, ss_output = run_inference(pipeline, [image], [mask], output_name=output_name,
                                                      remote=args.remote, config=current_config, seed=args.seed,
                                                      args=args)

    if args.render_all_views or args.render_360_video:
        current_image_path = image_paths_list[i][0] if isinstance(image_paths_list[i], list) else image_paths_list[i]

    if args.render_all_views:
        for align_method in render_align_methods:
            try:
                print(f"\nStarting to render all views for {obj_name} with method={align_method}...")
                object_render_dir = os.path.join(args.render_output_dir, align_method, obj_name, "all_views")

                saved_files = render_inputview_all_and_save_from_path(
                    outputs=outputs,
                    image_path=current_image_path,
                    output_dir=object_render_dir,
                    apply_normalization=True,
                    alignment_params_dir=args.alignment_params_dir or '',
                    alignment_suffix=args.alignment_suffix,
                    prealign_root=args.render_prealign_root or '',
                    prealign_variant=args.render_prealign_variant,
                    obj_name=obj_name,
                    render_align_mode=align_method,
                    discrete_align_points=args.render_xyz_align_samples,
                    root_align_samples=args.render_root_align_samples,
                    root_align_scale_min=args.render_root_align_scale_min,
                    root_align_scale_max=args.render_root_align_scale_max,
                    root_align_use_chamfer=args.render_root_align_use_chamfer,
                    json_local_scale_ratio_min=args.render_json_local_scale_ratio_min,
                    json_local_scale_ratio_max=args.render_json_local_scale_ratio_max,
                    json_local_n_samples=args.render_json_local_n_samples,
                    json_local_use_chamfer=args.render_json_local_use_chamfer,
                )
                print(f"Rendered {len(saved_files)} views for {obj_name} with method={align_method}")

                if len(saved_files) > 0:
                    sample_image = Image.open(saved_files[0])
                    wandb.log({f'rendered_views_sample/{align_method}/{obj_name}': wandb.Image(sample_image)}, step=0)
            except Exception as e:
                print(f"Failed to render views for {obj_name} with method={align_method}: {e}")

    if args.render_360_video:
        for align_method in render_align_methods:
            try:
                print(f"\nStarting to render 360-degree video frames for {obj_name} with method={align_method}...")
                video_render_dir = os.path.join(args.render_output_dir, align_method, obj_name, "360_video")

                video_frames = render_video_360_from_first_view(
                    outputs=outputs,
                    image_path=current_image_path,
                    output_dir=video_render_dir,
                    apply_normalization=True,
                    alignment_params_dir=args.alignment_params_dir or '',
                    alignment_suffix=args.alignment_suffix,
                    num_frames=360,
                    obj_name=obj_name,
                    prealign_root=args.render_prealign_root or '',
                    prealign_variant=args.render_prealign_variant,
                    render_align_mode=align_method,
                    discrete_align_points=args.render_xyz_align_samples,
                    root_align_samples=args.render_root_align_samples,
                    root_align_scale_min=args.render_root_align_scale_min,
                    root_align_scale_max=args.render_root_align_scale_max,
                    root_align_use_chamfer=args.render_root_align_use_chamfer,
                    json_local_scale_ratio_min=args.render_json_local_scale_ratio_min,
                    json_local_scale_ratio_max=args.render_json_local_scale_ratio_max,
                    json_local_n_samples=args.render_json_local_n_samples,
                    json_local_use_chamfer=args.render_json_local_use_chamfer,
                )
                print(f"Generated {len(video_frames)} video frames for {obj_name} with method={align_method}")

                if len(video_frames) > 0:
                    first_frame = Image.open(video_frames[0])
                    wandb.log({f'360_video_sample/{align_method}/{obj_name}': wandb.Image(first_frame)}, step=0)
            except Exception as e:
                print(f"Failed to render 360-degree video for {obj_name} with method={align_method}: {e}")

    loss_dict_list.append(loss_dict)
    loss_dict_progress_by_obj[obj_name] = ss_output['loss_dict']  # which should be a list
    error_dict_progress_by_obj[obj_name] = ss_output['error_dict']  # which should be a list

loss_dict_overall = {k: sum(d[k] for d in loss_dict_list) / len(loss_dict_list) for k in loss_dict_list[0] if
                     k != 'main_loss_name'}
# Log overall loss
for key in loss_dict_overall:
    wandb.log({f'final_{key}/all_objects': loss_dict_overall[key]}, step=0)
if 'main_loss_name' in loss_dict_list[0]:
    main_loss_name = loss_dict_list[0]['main_loss_name']
    wandb.log({f'final_loss_total/all_objects': loss_dict_overall[main_loss_name]}, step=0)

# wandb.log({f'loss_overall/all_objects': loss_dict_overall['loss_overall']}, step=0)
# wandb.log({f'loss_occ/all_objects': loss_dict_overall['loss_occ']}, step=0)
# wandb.log({f'loss_lpips_best/all_objects': loss_dict_overall['loss_lpips_best']}, step=0)
# wandb.log({f'loss_lpips_avg/all_objects': loss_dict_overall['loss_lpips_avg']}, step=0)

n_step = len(ss_output['loss_dict'])
keys = ss_output['loss_dict'][0].keys()

for i in range(n_step):
    for obj_name in loss_dict_progress_by_obj:
        if 'main_loss_name' in loss_dict_progress_by_obj[obj_name][i]:
            main_loss_name = loss_dict_progress_by_obj[obj_name][i]['main_loss_name']
            wandb.log({f'loss_total/{obj_name}': loss_dict_progress_by_obj[obj_name][i][main_loss_name]}, step=i)
        for key in keys:
            if key == 'main_loss_name':
                continue
            wandb.log({f'{key}/{obj_name}': loss_dict_progress_by_obj[obj_name][i][key]}, step=i)
        for key in error_dict_progress_by_obj[obj_name][i]:
            wandb.log({f'{key}/{obj_name}': error_dict_progress_by_obj[obj_name][i][key]}, step=i)

# Finish the run
wandb.finish()
