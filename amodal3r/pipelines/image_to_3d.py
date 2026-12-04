from typing import *
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from easydict import EasyDict as edict
from torchvision import transforms
from PIL import Image
import rembg
from .base import Pipeline
from . import samplers
from ..modules import sparse as sp
from ..representations import Gaussian, Strivec, MeshExtractResult
import cv2
# import utils3d
from safetensors.torch import load_file, save_file
from wis3d import Wis3D
import random
import torch.backends.cudnn as cudnn

def requires_wis3d(func):
    """Decorator that skips function execution if wis3d is disabled."""
    def wrapper(self, *args, **kwargs):
        if not getattr(self, 'enable_wis3d', True) or not hasattr(self, 'wis3d'):
            return
        return func(self, *args, **kwargs)
    return wrapper


class mask_patcher(nn.Module):
    def __init__(self):
        super(mask_patcher, self).__init__()

    def forward(self, mask, patch_size=14):
        mask = F.interpolate(mask.float(), size=(518, 518), mode='nearest')  # [B, 1, 518, 518]
        
        patches = mask.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
            
        patch_ratio = patches.mean(dim=(-1, -2))  # [B, 1, 37, 37]
        
        patch_ratio = patch_ratio.squeeze(1)  # [B, 37, 37]
        
        return patch_ratio


class Amodal3RImageTo3DPipeline(Pipeline):
    """
    Pipeline for inferring Amodal3R image-to-3D models.

    Args:
        models (dict[str, nn.Module]): The models to use in the pipeline.
        sparse_structure_sampler (samplers.Sampler): The sampler for the sparse structure.
        slat_sampler (samplers.Sampler): The sampler for the structured latent.
        slat_normalization (dict): The normalization parameters for the structured latent.
        image_cond_model (str): The name of the image conditioning model.
    """
    def __init__(
        self,
        models: dict[str, nn.Module] = None,
        sparse_structure_sampler: samplers.Sampler = None,
        slat_sampler: samplers.Sampler = None,
        slat_normalization: dict = None,
        image_cond_model: str = None,
    ):
        if models is None:
            return
        super().__init__(models)
        self.sparse_structure_sampler = sparse_structure_sampler
        self.slat_sampler = slat_sampler
        self.sparse_structure_sampler_params = {}
        self.slat_sampler_params = {}
        self.slat_normalization = slat_normalization
        self.rembg_session = None
        self._init_image_cond_model(image_cond_model)

    def init_wis3d(self, enable_wis3d: bool, output_name: str = "example"):
        """
        Initialize the Wis3D viewer.
        
        Args:
            output_name (str): The directory to save the Wis3D viewer.
        """
        self.wis3d = None
        self.enable_wis3d = enable_wis3d
        if self.enable_wis3d:
            self.wis3d = Wis3D("wis3d_output", output_name)

    @staticmethod
    def from_pretrained(path: str, new_args: Optional[dict] = None) -> "Amodal3RImageTo3DPipeline":
        """
        Load a pretrained model.

        Args:
            path (str): The path to the model. Can be either local path or a Hugging Face repository.
        """
        pipeline = super(Amodal3RImageTo3DPipeline, Amodal3RImageTo3DPipeline).from_pretrained(path)
        new_pipeline = Amodal3RImageTo3DPipeline()
        new_pipeline.__dict__ = pipeline.__dict__
        args = pipeline._pretrained_args

        # # merge new args if provided
        # if new_args is not None:
        #     def deep_update(d, u):
        #         for k, v in u.items():
        #             if isinstance(v, dict):
        #                 d[k] = deep_update(d.get(k, {}), v)
        #             else:
        #                 d[k] = v
        #         return d
        #     args = deep_update(args, new_args)

        new_pipeline.sparse_structure_sampler = getattr(samplers, args['sparse_structure_sampler']['name'])(**args['sparse_structure_sampler']['args'])
        new_pipeline.sparse_structure_sampler_params = args['sparse_structure_sampler']['params']

        new_pipeline.slat_sampler = getattr(samplers, args['slat_sampler']['name'])(**args['slat_sampler']['args'])
        new_pipeline.slat_sampler_params = args['slat_sampler']['params']

        new_pipeline.slat_normalization = args['slat_normalization']

        new_pipeline._init_image_cond_model(args['image_cond_model'])

        new_pipeline.mask_patcher = mask_patcher()
        return new_pipeline, args

    @staticmethod
    def _reinit_ss_sampler(pipeline: "Amodal3RImageTo3DPipeline", new_args: Optional[dict]):
        args = pipeline._pretrained_args
        if new_args is not None:
            def deep_update(d, u):
                for k, v in u.items():
                    if isinstance(v, dict):
                        d[k] = deep_update(d.get(k, {}), v)
                    else:
                        d[k] = v
                return d
            args = deep_update(args, new_args)

        pipeline.sparse_structure_sampler = getattr(samplers, args['sparse_structure_sampler']['name'])(**args['sparse_structure_sampler']['args'])
        pipeline.sparse_structure_sampler_params = args['sparse_structure_sampler']['params']
        return pipeline, args

    def _init_image_cond_model(self, name: str):
        """
        Initialize the image conditioning model.
        """
        dinov2_model = torch.hub.load('facebookresearch/dinov2', name, pretrained=True)
        dinov2_model.eval()
        self.models['image_cond_model'] = dinov2_model
        transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.image_cond_model_transform = transform
    
    def preprocess_image_w_mask(self, input, mask, kernel_size=3):
        image = np.array(input).astype(np.float32) / 255
        mask_ori = np.array(mask).astype(np.float32)
        mask = (mask_ori < 127).astype(np.uint8)
        if kernel_size > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            mask_occlude = cv2.dilate(mask, kernel, iterations=1) 
        else:
            mask_occlude = mask
        mask_bg = (mask_ori>230).astype(np.uint8)
        mask = mask_occlude | mask_bg
        image = image * (1 - mask[:, :, None])
        image = Image.fromarray((image * 255).astype(np.uint8))
        image = image.resize((518, 518), Image.Resampling.LANCZOS)
        mask_occ = np.zeros(mask.shape)
        mask_occ[mask_occlude==1] = 1
        return image, mask, mask_occ
    
    @torch.no_grad()
    def encode_image(self, image: Union[torch.Tensor, list[Image.Image]]) -> torch.Tensor:
        """
        Encode the image.

        Args:
            image (Union[torch.Tensor, list[Image.Image]]): The image to encode

        Returns:
            torch.Tensor: The encoded features.
        """
        if isinstance(image, torch.Tensor):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image), "Image list should be list of PIL images"
            image = [i.resize((518, 518), Image.LANCZOS) for i in image]
            image = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in image]
            image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
            image = torch.stack(image).to(self.device)
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")
        
        image = self.image_cond_model_transform(image).to(self.device)
        features = self.models['image_cond_model'](image, is_training=True)['x_prenorm']
        patchtokens = F.layer_norm(features, features.shape[-1:])
        return patchtokens
        
    def get_cond_w_masks(self, image: Union[torch.Tensor, list[Image.Image]], mask: Union[torch.Tensor, list[Image.Image]], masks_occ: Union[torch.Tensor, list[Image.Image], None], mask_encode_type: Literal['dino', 'repeat'] = 'repeat', stage: Literal['ss', 'slat'] = 'ss') -> dict:
        """
        Get the conditioning information for the model.

        Args:
            image (Union[torch.Tensor, list[Image.Image]]): The image prompts.

        Returns:
            dict: The conditioning information
        """
        cond = self.encode_image(image)
        mask = [torch.from_numpy(mask).unsqueeze(0).float() for mask in mask]
        mask = torch.stack(mask).to(self.device)
        masks_occ = [torch.from_numpy(masks_occ).unsqueeze(0).float() for masks_occ in masks_occ]
        masks_occ = torch.stack(masks_occ).to(self.device)
        mask = self.mask_patcher(1-mask)
        masked_feat = mask.view(mask.shape[0], -1).unsqueeze(-1).repeat(1, 1, 1024)
        masks_occ = self.mask_patcher(masks_occ)
        masks_occ = masks_occ.view(masks_occ.shape[0], -1).unsqueeze(-1).repeat(1, 1, 1024)
        cond = torch.cat([cond, masked_feat], dim=1)
        cond = torch.cat([cond, masks_occ], dim=1)
        neg_cond = torch.zeros_like(cond)
        return {
            'cond': cond,
            'neg_cond': neg_cond,
        }
        
    def get_cond(self, image: Union[torch.Tensor, list[Image.Image]]) -> dict:
        """
        Get the conditioning information for the model.

        Args:
            image (Union[torch.Tensor, list[Image.Image]]): The image prompts.

        Returns:
            dict: The conditioning information
        """
        cond = self.encode_image(image)
        neg_cond = torch.zeros_like(cond)
        return {
            'cond': cond,
            'neg_cond': neg_cond,
        }

    @requires_wis3d
    def vis_sparse_structure(self, coords: torch.Tensor, reso: int, target_point: np.ndarray):
        coords_np = coords[:, 1:].detach().cpu().numpy()
        reso_coords = reso * 4
        coords_np_unitcube = (coords_np + 0.5) / reso_coords - 0.5
        self.wis3d.add_voxel(coords_np_unitcube, 1/reso_coords, 
                             colors=np.ones_like(coords_np_unitcube) * 100, name='sparse_structure')
        box_position = np.array([0, 0, 0])
        box_euler = np.array([0, 0, 0])
        box_scale = np.array([1, 1, 1])
        self.wis3d.add_boxes(box_position, box_euler, box_scale, name='unit_cube')
        colors = np.array([[0, 255, 0]] * len(target_point))  # Green color for target point
        self.wis3d.add_spheres(target_point, 0.01, colors=colors, name='target_point')
        return

    def sample_sparse_structure(
        self,
        cond: dict,
        num_samples: int = 1,
        sampler_params: dict = {},
        guidance_params: dict = {},
        vis_params: dict = {},
        log_params: dict = {},
    ) -> torch.Tensor:
        """
        Sample sparse structures with the given conditioning.
        
        Args:
            cond (dict): The conditioning information.
            num_samples (int): The number of samples to generate.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample occupancy latent
        flow_model = self.models['sparse_structure_flow_model']
        reso = flow_model.resolution
        noise = torch.randn(num_samples, flow_model.in_channels, reso, reso, reso).to(self.device)
        sampler_params = {**self.sparse_structure_sampler_params, **sampler_params}
        decoder = self.models['sparse_structure_decoder']
        encoder = self.models.get('sparse_structure_encoder', None)
        guidance_extras = {'decoder': decoder, 'wis3d': self.wis3d}
        if encoder is not None:
            guidance_extras['encoder'] = encoder
        ss_output = self.sparse_structure_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True,
            guidance_params=guidance_params,
            vis_params=vis_params,
            log_params=log_params,
            guidance_extras=guidance_extras,
        )
        z_s = ss_output['samples']
        ss = decoder(z_s)   # z_s: [B, 8, 16, 16, 16], ss: [B, 1, 64, 64, 64]
        coords = torch.argwhere(ss>0)[:, [0, 2, 3, 4]].int()    # [N, 4] (B, X, Y, Z)
        target_point = guidance_params['target_point']
        self.vis_sparse_structure(coords, reso, target_point)
        return coords, ss_output

    def decode_slat(
        self,
        slat: sp.SparseTensor,
        formats: List[str] = ['mesh', 'gaussian'],
    ) -> dict:
        """
        Decode the structured latent.

        Args:
            slat (sp.SparseTensor): The structured latent.
            formats (List[str]): The formats to decode the structured latent to.

        Returns:
            dict: The decoded structured latent.
        """
        ret = {}
        if 'mesh' in formats:
            ret['mesh'] = self.models['slat_decoder_mesh'](slat)
            if self.enable_wis3d and hasattr(self, 'wis3d'):
                mesh_trimesh = ret['mesh'][0].to_trimesh()
                self.wis3d.add_mesh(mesh_trimesh, name='decoded_mesh')
        if 'gaussian' in formats:
            ret['gaussian'] = self.models['slat_decoder_gs'](slat)
        return ret
    
    def sample_slat(
        self,
        cond: dict,
        coords: torch.Tensor,
        sampler_params: dict = {},
    ) -> sp.SparseTensor:
        """
        Sample structured latent with the given conditioning.
        
        Args:
            cond (dict): The conditioning information.
            coords (torch.Tensor): The coordinates of the sparse structure.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample structured latent
        flow_model = self.models['slat_flow_model']
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.slat_sampler_params, **sampler_params}
        slat = self.slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True
        )['samples']

        std = torch.tensor(self.slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.slat_normalization['mean'])[None].to(slat.device)
        
        slat = slat * std + mean
        
        return slat

    @torch.no_grad()
    def run(
        self,
        image: Image.Image,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: List[str] = ['mesh', 'gaussian'],
        preprocess_image: bool = True,
    ) -> dict:
        """
        Run the pipeline.

        Args:
            image (Image.Image): The image prompt.
            num_samples (int): The number of samples to generate.
            sparse_structure_sampler_params (dict): Additional parameters for the sparse structure sampler.
            slat_sampler_params (dict): Additional parameters for the structured latent sampler.
            preprocess_image (bool): Whether to preprocess the image.
        """
        if preprocess_image:
            image = self.preprocess_image(image)
        cond = self.get_cond([image])
        torch.manual_seed(seed)
        coords, ss_output = self.sample_sparse_structure(cond, num_samples, sparse_structure_sampler_params)
        slat = self.sample_slat(cond, coords, slat_sampler_params)
        return self.decode_slat(slat, formats), ss_output

    @contextmanager
    def inject_sampler_multi_image(
        self,
        sampler_name: str,
        num_images: int,
        num_steps: int,
        mode: Literal['stochastic', 'multidiffusion'] = 'stochastic',
    ):
        """
        Inject a sampler with multiple images as condition.
        
        Args:
            sampler_name (str): The name of the sampler to inject.
            num_images (int): The number of images to condition on.
            num_steps (int): The number of steps to run the sampler for.
        """
        sampler = getattr(self, sampler_name)
        setattr(sampler, f'_old_inference_model', sampler._inference_model)

        if mode == 'stochastic':
            if num_images > num_steps:
                print(f"\033[93mWarning: number of conditioning images is greater than number of steps for {sampler_name}. "
                    "This may lead to performance degradation.\033[0m")

            cond_indices = (np.arange(num_steps) % num_images).tolist()
            current_step = [0]  # Use list to make it mutable in nested function
            
            def _new_inference_model(self, model, x_t, t, cond, **kwargs):
                # Check if this is a new sampling step by tracking time values
                # In pre-denoising mode, the same t value will be used twice
                if not hasattr(self, '_last_t') or abs(self._last_t - t) > 1e-6:
                    # New time step, advance the condition index
                    if current_step[0] < len(cond_indices):
                        self._current_cond_idx = cond_indices[current_step[0]]
                        current_step[0] += 1
                    self._last_t = t
                
                # Use the current condition index (same for both calls in pre-denoising mode)
                cond_idx = getattr(self, '_current_cond_idx', 0)
                cond_i = cond[cond_idx:cond_idx+1]
                return self._old_inference_model(model, x_t, t, cond=cond_i, **kwargs)
        
        elif mode =='multidiffusion':
            from .samplers import FlowEulerSampler
            def _new_inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kwargs):
                if cfg_interval[0] <= t <= cfg_interval[1]:
                    preds = []
                    for i in range(len(cond)):
                        preds.append(FlowEulerSampler._inference_model(self, model, x_t, t, cond[i:i+1], **kwargs))
                    pred = sum(preds) / len(preds)
                    neg_pred = FlowEulerSampler._inference_model(self, model, x_t, t, neg_cond, **kwargs)
                    return (1 + cfg_strength) * pred - cfg_strength * neg_pred
                else:
                    preds = []
                    for i in range(len(cond)):
                        preds.append(FlowEulerSampler._inference_model(self, model, x_t, t, cond[i:i+1], **kwargs))
                    pred = sum(preds) / len(preds)
                    return pred
            
        else:
            raise ValueError(f"Unsupported mode: {mode}")
            
        sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))

        yield

        sampler._inference_model = sampler._old_inference_model
        delattr(sampler, f'_old_inference_model')
        # Clean up temporary attributes used for condition tracking
        if hasattr(sampler, '_last_t'):
            delattr(sampler, '_last_t')
        if hasattr(sampler, '_current_cond_idx'):
            delattr(sampler, '_current_cond_idx')

    @torch.no_grad()
    def run_multi_image(
        self,
        images: List[Image.Image],
        masks: List[Image.Image],
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        formats: List[str] = ['mesh', 'gaussian'],
        mode: Literal['stochastic', 'multidiffusion'] = 'multidiffusion',
        erode_kernel_size: int = 3,
        # output_path: str = None,
        guidance_params: dict = {},
        vis_params: dict = {},
        log_params: dict = {},
        # guidance_params: {'target_point': [0.4, 0, 0], 'guidance_strength': 1000}
        # vis_params:{'visualize_voxels': True, voxel_vis_method: 'scatter', collate: True}
    ) -> dict:
        """
        Run the pipeline with multiple images as condition

        Args:
            images (List[Image.Image]): The multi-view images of the assets
            num_samples (int): The number of samples to generate.
            sparse_structure_sampler_params (dict): Additional parameters for the sparse structure sampler.
            slat_sampler_params (dict): Additional parameters for the structured latent sampler.
            preprocess_image (bool): Whether to preprocess the image.
        """
        images, masks, masks_occ = zip(*[self.preprocess_image_w_mask(image, mask, erode_kernel_size) for image, mask in zip(images, masks)])
        images = list(images)
        masks = list(masks)
        masks_occ = list(masks_occ)
        cond_stage_1 = self.get_cond_w_masks(images, masks, masks_occ=masks_occ, mask_encode_type="patcher", stage = "ss")
        cond_stage_2 = self.get_cond_w_masks(images, masks, masks_occ=masks_occ, mask_encode_type="patcher", stage = "slat")
        cond_stage_1['neg_cond'] = cond_stage_1['neg_cond'][:1]
        cond_stage_2['neg_cond'] = cond_stage_2['neg_cond'][:1]
        torch.manual_seed(seed)
        # set numpy seed as well
        np.random.seed(seed)
        random.seed(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        torch.use_deterministic_algorithms(True) 
        # use_deterministic_algorithms() necessary for xt_guidance to be deterministic 
        # (also need to set env var CUBLAS_WORKSPACE_CONFIG=:4096:8)
        ss_steps = {**self.sparse_structure_sampler_params, **sparse_structure_sampler_params}.get('steps')
        with self.inject_sampler_multi_image('sparse_structure_sampler', len(images), ss_steps, mode=mode):
            coords, ss_output = self.sample_sparse_structure(cond_stage_1, num_samples, sparse_structure_sampler_params, 
                                                  guidance_params, vis_params, log_params)
        slat_steps = {**self.slat_sampler_params, **slat_sampler_params}.get('steps')
        with self.inject_sampler_multi_image('slat_sampler', len(images), slat_steps, mode=mode):
            slat = self.sample_slat(cond_stage_2, coords, slat_sampler_params)
        return self.decode_slat(slat, formats), ss_output
