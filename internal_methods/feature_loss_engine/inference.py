import os

# os.environ['ATTN_BACKEND'] = 'xformers'   # Can be 'flash-attn' or 'xformers', default is 'flash-attn'
os.environ['SPCONV_ALGO'] = 'native'  # Can be 'native' or 'auto', default is 'auto'.
# 'auto' is faster but will do benchmarking at the beginning.
# Recommended to set to 'native' if run only once.

import numpy as np
import imageio
from PIL import Image
from amodal3r.pipelines import Amodal3RImageTo3DPipeline
from amodal3r.utils import render_utils, postprocessing_utils, main_utils
import cv2
import trimesh
from amodal3r.utils import wandb_stub as wandb
from lpips import LPIPS
import torch

from typing import *
from wis3d import Wis3D
import json
import subprocess
from contextlib import contextmanager


# Check if xvfb is available
def check_xvfb_available():
    """Check if xvfb-run is available on the system"""
    try:
        subprocess.run(['xvfb-run', '--help'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


XVFB_AVAILABLE = check_xvfb_available()


@contextmanager
def virtual_display_context(use_virtual=False):
    """Context manager for virtual display using xvfb. 
    Virtual display rendering is faster than x-forwarding when working remotely
    if interactive visualization is not needed."""
    if use_virtual and XVFB_AVAILABLE:
        # Store original DISPLAY
        original_display = os.environ.get('DISPLAY')

        # Start xvfb and get a display number
        import tempfile
        import time

        # Create a temporary display
        display_num = ':99'  # Use display :99 for virtual display

        # Start Xvfb
        xvfb_process = subprocess.Popen([
            'Xvfb', display_num,
            '-screen', '0', '1024x768x24',
            '-ac', '+extension', 'GLX', '+render', '-noreset'
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Wait a bit for Xvfb to start
        time.sleep(0.5)

        # Set DISPLAY to virtual display
        os.environ['DISPLAY'] = display_num

        # Set matplotlib to use Agg backend for virtual display
        import matplotlib
        original_backend = matplotlib.get_backend()
        matplotlib.use('Agg')

        try:
            yield xvfb_process
        finally:
            # Restore original settings
            if original_display:
                os.environ['DISPLAY'] = original_display
            elif 'DISPLAY' in os.environ:
                del os.environ['DISPLAY']

            # Restore matplotlib backend
            # matplotlib.use(original_backend)

            # Stop Xvfb
            xvfb_process.terminate()
            xvfb_process.wait()
    else:
        yield None


def extract_glb(gs, mesh, mesh_simplify=0.95, texture_size=1024, export_path="output.glb",
                wis3d: Optional[Wis3D] = None):
    """
    Extract a GLB file from the 3D model.

    Args:
        state (dict): The state of the generated 3D model.
        mesh_simplify (float): The mesh simplification factor.
        texture_size (int): The texture resolution.

    Returns:
        str: The path to the extracted GLB file.
    """

    glb, textured_mesh = postprocessing_utils.to_glb(gs, mesh, simplify=mesh_simplify, texture_size=texture_size,
                                                     verbose=False, return_vertex_colors=True)
    glb.export(export_path)
    if wis3d is not None:
        wis3d.add_mesh(textured_mesh, name="processed_mesh")
    return export_path


def save_mesh(mesh_result, filename):
    vertices = mesh_result.vertices.cpu().numpy() if hasattr(mesh_result.vertices, 'cpu') else mesh_result.vertices
    faces = mesh_result.faces.cpu().numpy() if hasattr(mesh_result.faces, 'cpu') else mesh_result.faces

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    if mesh_result.vertex_attrs is not None:
        attrs = mesh_result.vertex_attrs.cpu().numpy() if hasattr(mesh_result.vertex_attrs,
                                                                  'cpu') else mesh_result.vertex_attrs
        mesh.visual.vertex_colors = attrs

    mesh.export(filename)


def run_pipeline(pipeline: Amodal3RImageTo3DPipeline, images, masks, guidance_params, vis_params, log_params,
                 remote=False, seed=1):
    with virtual_display_context(remote):
        # Initialize the pipeline
        outputs, ss_output = pipeline.run_multi_image(
            images,
            masks,
            seed=seed,
            # Optional parameters
            sparse_structure_sampler_params={
                "steps": 12,
                "cfg_strength": 7.5,
            },
            slat_sampler_params={
                "steps": 12,
                "cfg_strength": 3,
            },
            # output_path=output_dir,
            guidance_params=guidance_params,
            vis_params=vis_params,
            log_params=log_params,
        )
    return outputs, ss_output


def save_outputs(outputs, output_dir,
                 pipeline: Optional[Amodal3RImageTo3DPipeline] = None,
                 render_glb=False,
                 save_gs=False,
                 obj_name=None):
    #     # save as gif
    #     video_gs = render_utils.render_video(outputs['gaussian'][0], bg_color=(1, 1, 1))['color']
    #     video_mesh = render_utils.render_video(outputs['mesh'][0], bg_color=(1, 1, 1))['normal']
    #     video = [np.concatenate([frame_gs, frame_mesh], axis=1) for frame_gs, frame_mesh in zip(video_gs, video_mesh)]
    #     gif_path = os.path.join(output_dir, "sample_multi.gif")
    #     imageio.mimsave(gif_path, video, fps=30, loop=0)    # duration argument creates less smooth gif

    #     wandb.log({f'gif/{obj_name}': wandb.Video(gif_path, format="gif")}, step=0)
    # # save multi-view gs and mesh
    # gaussian = outputs['gaussian'][0]
    # multi_view_gs,_,_ = render_utils.render_multiview(gaussian, nviews=8, bg_color=(1, 1, 1))
    # multi_view_gs = multi_view_gs['color']
    # for i in range(8):
    #     output = multi_view_gs[i]
    #     output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    #     cv2.imwrite(os.path.join(output_dir, f"{i:03d}_gs.png"), output)

    mesh = outputs['mesh'][0]
    # multi_view_mesh,_,_ = render_utils.render_multiview(mesh, nviews=8, bg_color=(1, 1, 1))
    # multi_view_mesh = multi_view_mesh['normal']
    # for i in range(8):
    #     output = multi_view_mesh[i]
    #     output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    #     cv2.imwrite(os.path.join(output_dir, f"{i:03d}_mesh.png"), output)

    # # save mesh
    save_mesh(mesh, os.path.join(output_dir, "mesh.ply"))

    if save_gs:
        outputs['gaussian'][0].save_ply(os.path.join(output_dir, "gaussian.ply"))
    if render_glb:
        # export glb if needed
        glb_path = os.path.join(output_dir, "mesh.glb")
        extract_glb(outputs['gaussian'][0], outputs['mesh'][0], 0.5, 1024, glb_path,
                    pipeline.wis3d if pipeline else None)


def render_inputview(outputs, log_params):
    """Save the input view to the output directory."""
    # save to the same view as the input image
    yaw, pitch, r, fov = main_utils.load_cam_info_from_image_name(log_params.get('image_name'),
                                                                  log_params.get('obj_name'))
    yaw = [yaw, yaw + np.pi / 2, yaw + np.pi, yaw + 3 * np.pi / 2]
    pitch = [pitch] * 4
    fov = [fov] * 4
    render_inputviews = render_utils.render_given_perspective(outputs['gaussian'][0],
                                                              yaw, pitch, [2] * 4, fov,
                                                              bg_color=(1, 1, 1))['color']
    return render_inputviews


def save_inputview(render_inputviews, log_params, output_dir, index_best_view=None):
    if index_best_view is not None:
        render_bestview = render_inputviews[index_best_view]
        render_bestview = cv2.rectangle(np.ascontiguousarray(render_bestview), (0, 0),
                                        (render_bestview.shape[1] - 1, render_bestview.shape[0] - 1),
                                        color=(255, 0, 0), thickness=5)
        render_inputviews[index_best_view] = render_bestview
    render_inputview = np.concatenate(render_inputviews, axis=1)

    wandb.log({f'render/{log_params["obj_name"]}': wandb.Image(render_inputview)}, step=0)
    if output_dir is not None:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        inputview_path = os.path.join(output_dir, "render_inputview.png")
        imageio.imwrite(inputview_path, render_inputview)
        print(f"Input view saved to {inputview_path}")
    return render_inputview


loss_fn_vgg = None


@torch.no_grad()
def eval_lpips(img1, img2, value_range=(0, 1)):
    global loss_fn_vgg
    if loss_fn_vgg is None:
        loss_fn_vgg = LPIPS(net='vgg').cuda().eval()

    img1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float().cuda()
    img2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float().cuda()
    # normalize to [-1, 1]
    img1 = (img1 - value_range[0]) / (value_range[1] - value_range[0]) * 2 - 1
    img2 = (img2 - value_range[0]) / (value_range[1] - value_range[0]) * 2 - 1
    loss = loss_fn_vgg(img1, img2)
    return loss.mean()


@torch.no_grad()
def eval_lpips_4hypothesis_views(img1_list, img2, value_range=(0, 1), log_params=None):
    global loss_fn_vgg
    if loss_fn_vgg is None:
        loss_fn_vgg = LPIPS(net='vgg').cuda().eval()

    img1_batch = torch.from_numpy(np.stack([img1 for img1 in img1_list], axis=0)).permute(0, 3, 1, 2).float().cuda()
    img2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float().cuda()
    # normalize to [-1, 1]
    img1_batch = (img1_batch - value_range[0]) / (value_range[1] - value_range[0]) * 2 - 1
    img2 = (img2 - value_range[0]) / (value_range[1] - value_range[0]) * 2 - 1
    loss = loss_fn_vgg(img1_batch, img2)
    loss = loss.mean(dim=(1, 2, 3))  # Average over dimensions other than batch
    loss_best_view, index_best_view = loss.min(dim=0)  # Find the best view
    obj_name = log_params.get('obj_name')
    wandb.log({f'loss_lpips_best/{obj_name}': loss_best_view.item()}, step=0)
    wandb.log({f'loss_lpips_avg/{obj_name}': loss.mean().item()}, step=0)
    return loss_best_view.item(), index_best_view.item(), loss.mean().item()


def _clean_for_json(obj):
    """Recursively clean config/args so that json.dump won't fail.
    - Replace non-serializable objects with string
    - Strip runtime handles like encoder
    """
    try:
        json.dumps(obj)
        return obj
    except Exception:
        pass
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == 'encoder':
                out[k] = '<encoder>'
            else:
                out[k] = _clean_for_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(x) for x in obj]
    # Fallback to string
    return str(obj)


def save_config(config, output_dir, args=None):
    """Save the configuration to a JSON file (cleaned)."""
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(_clean_for_json(config), f, indent=4)
    print(f"Configuration saved to {config_path}")
    if args is not None:
        args_path = os.path.join(output_dir, 'args.json')
        with open(args_path, 'w') as f:
            json.dump(_clean_for_json(vars(args)), f, indent=4)
        print(f"Arguments saved to {args_path}")


def run_inference(pipeline: Amodal3RImageTo3DPipeline, images, masks, output_name, remote=False, config=None, seed=1,
                  args=None):
    # Allow specifying the output root directory from args or config
    output_root = None
    if args is not None and hasattr(args, "output_root") and args.output_root:
        output_root = args.output_root
    elif isinstance(config, dict):
        output_root = (config.get("log_params", {}) or {}).get("output_root", None)

    if not output_root:
        output_root = "outputs"

    output_dir = os.path.join(output_root, output_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    vis_params = config.get('vis_params', {})
    guidance_params = config.get('guidance_params', {})
    log_params = config.get('log_params', {})
    if len(log_params.keys()) > 0:
        log_params['output_dir'] = output_dir

    # Each object has its own Wis3D instance
    pipeline.init_wis3d(enable_wis3d=vis_params.get('enable_wis3d'), output_name=output_name)
    if config is not None:
        save_config(config, output_dir, args=args)
    outputs, ss_output = run_pipeline(pipeline, images, masks, guidance_params, vis_params, log_params, remote, seed)
    save_outputs(outputs, output_dir, pipeline,
                 render_glb=vis_params.get('render_glb', False),
                 save_gs=vis_params.get('save_gs', False),
                 obj_name=log_params.get('obj_name'))

    final_loss_dict = ss_output['loss_dict'][-1].copy()
    final_loss_dict.update(ss_output['error_dict'][-1])

    no_intr = log_params.get('no_intr', False)
    if no_intr:
        # skip lpips evaluation because no intrinsics is provided
        lpips_avg = 0.0
    else:
        # save to the same view as the input image
        render_inputviews = render_inputview(outputs, log_params)
        input_path = log_params.get('image_path', None)
        input_original_path = input_path.replace('_occluded', '_masked_original')
        input_image = Image.open(input_original_path).convert("RGB")
        # lpips_score = eval_lpips(render_inputviews[0], np.array(input_image), value_range=(0, 255))
        lpips_score, best_view, lpips_avg = eval_lpips_4hypothesis_views(render_inputviews,
                                                                         np.array(input_image),
                                                                         value_range=(0, 255),
                                                                         log_params=log_params)
        # main_loss_name = ss_output['loss_dict'].get('main_loss_name')
        # loss_total = ss_output['loss_dict'].get(main_loss_name, 0)
        # # loss_occ = ss_output.get('loss_occ', 0)
        # obj_name = log_params.get('obj_name')
        # # wandb.log({f'loss_overall/{obj_name}': 0.1 * loss_occ + lpips_score}, step=0)
        save_inputview(render_inputviews, log_params, output_dir, index_best_view=best_view)
        # loss_dict = {
        #     'loss_occ': loss_occ,
        #     'loss_lpips_best': lpips_score,
        #     'loss_lpips_avg': lpips_avg,
        #     'loss_overall': 0.1 * loss_occ + lpips_score
        # }
        final_loss_dict.update({
            'error_lpips_best': lpips_score,
            'error_lpips_avg': lpips_avg,
        })
    error_overall = final_loss_dict.get('error_contact', 0) + 5 * lpips_avg
    if 'error_contact' not in final_loss_dict:
        print("Warning: error_contact not in final_loss_dict, setting to 0.")
    final_loss_dict['error_overall'] = error_overall
    for key in final_loss_dict:
        if key == 'main_loss_name':
            main_loss_name = final_loss_dict['main_loss_name']
            wandb.log({f'final_loss_total/{log_params["obj_name"]}': final_loss_dict[main_loss_name]}, step=0)
        wandb.log({f'final_{key}/{log_params["obj_name"]}': final_loss_dict[key]}, step=0)
    return outputs, final_loss_dict, ss_output


if __name__ == "__main__":
    # Load a pipeline from a model folder or a Hugging Face model hub.
    pipeline = Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")
    pipeline.cuda()

    output_dir = './output/1/'
    os.makedirs(output_dir, exist_ok=True)

    # can be single image or multiple images
    images = [
        Image.open(f"./example/1/000000.png"),
    ]

    masks = [
        Image.open(f"./example/1/000000_mask.png").convert("L"),
    ]

    run_inference(pipeline, images, masks, output_name="example_1")
