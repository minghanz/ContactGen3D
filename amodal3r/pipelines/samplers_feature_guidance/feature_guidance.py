from typing import Dict, List, Tuple, Optional, Any
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def resolve_feature_modules(model: torch.nn.Module, layer_aliases: List[str]) -> Dict[str, torch.nn.Module]:
    """
    Map stable aliases to concrete modules.
    v0: uses mid + late from model.blocks if available.
    """
    if not hasattr(model, "blocks"):
        raise ValueError("Model has no attribute 'blocks'; cannot resolve feature layers.")

    num_blocks = len(model.blocks)
    alias_map = {
        "mid": model.blocks[num_blocks // 2],
        "late": model.blocks[-1],
    }

    resolved = {}
    for alias in layer_aliases:
        if alias not in alias_map:
            raise ValueError(f"Unknown feature alias: {alias}. Available: {list(alias_map.keys())}")
        resolved[alias] = alias_map[alias]
    return resolved


class FeatureTapper:
    def __init__(self, module_map: Dict[str, torch.nn.Module]):
        self.module_map = module_map
        self.handles = []
        self.features: Dict[str, torch.Tensor] = {}

    def __enter__(self):
        for name, module in self.module_map.items():
            handle = module.register_forward_hook(self._make_hook(name))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self.features[name] = out
        return hook


def _coerce_mask(mask_img: Any, target_hw: Tuple[int, int], device: torch.device) -> torch.Tensor:
    if isinstance(mask_img, Image.Image):
        mask_img = np.array(mask_img)
    if isinstance(mask_img, np.ndarray):
        mask_img = torch.from_numpy(mask_img)
    if not torch.is_tensor(mask_img):
        raise ValueError("mask_img must be PIL/np/torch")

    if mask_img.ndim == 2:
        mask = mask_img.unsqueeze(0).unsqueeze(0)
    elif mask_img.ndim == 3:
        # [B,H,W] or [H,W,C]
        if mask_img.shape[-1] in (1, 3):
            mask = mask_img[..., 0].unsqueeze(0).unsqueeze(0)
        else:
            mask = mask_img.unsqueeze(1)
    elif mask_img.ndim == 4:
        mask = mask_img
    else:
        raise ValueError(f"Unsupported mask shape: {mask_img.shape}")

    mask = mask.float().to(device)
    mask = F.interpolate(mask, size=target_hw, mode="nearest")
    mask = (mask > 0.5).float()
    return mask


def _coerce_feature(feat: torch.Tensor, model: Optional[torch.nn.Module] = None) -> torch.Tensor:
    """
    Accepts:
      - [B,N,C] tokens -> reshape to [B,C,D,H,W]
      - [B,C,H,W] -> add D=1 -> [B,C,1,H,W]
      - [B,C,D,H,W] -> keep
    """
    if feat.ndim == 3:
        B, N, C = feat.shape
        cube = round(N ** (1 / 3))
        if cube ** 3 != N:
            raise ValueError(f"Token count {N} is not a perfect cube.")
        feat = feat.permute(0, 2, 1).contiguous()
        feat = feat.view(B, C, cube, cube, cube)
    elif feat.ndim == 4:
        feat = feat.unsqueeze(2)
    elif feat.ndim == 5:
        pass
    else:
        raise ValueError(f"Unsupported feature shape: {feat.shape}")
    return feat


def compute_feature_guidance_loss(
    feats: Dict[str, torch.Tensor],
    target_feats: Dict[str, torch.Tensor],
    mask_img: Any,
    layer_weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = 0.0
    loss_dict: Dict[str, float] = {}
    for alias, feat in feats.items():
        if alias not in target_feats:
            continue
        f = _coerce_feature(feat)
        t = _coerce_feature(target_feats[alias])

        _, _, D, H, W = f.shape
        mask = _coerce_mask(mask_img, (H, W), f.device)
        mask = mask.unsqueeze(2).expand(-1, -1, D, -1, -1)  # [B,1,D,H,W]

        denom = mask.sum(dim=(2, 3, 4)).clamp_min(1.0)
        f_mean = (f * mask).sum(dim=(2, 3, 4)) / denom
        t_mean = (t * mask).sum(dim=(2, 3, 4)) / denom

        f_mean = F.normalize(f_mean, dim=1)
        t_mean = F.normalize(t_mean, dim=1)

        cos = (f_mean * t_mean).sum(dim=1)
        loss = (1.0 - cos).mean()

        w = 1.0 if layer_weights is None else layer_weights.get(alias, 1.0)
        total = total + w * loss
        loss_dict[f"loss_feat_{alias}"] = loss.item()

    loss_dict["loss_feat_total"] = total.item() if torch.is_tensor(total) else float(total)
    return total, loss_dict


def apply_feature_guidance_step(
    x_t: torch.Tensor,
    loss: torch.Tensor,
    step_size: float,
    grad_eps: float = 1e-6
) -> Tuple[torch.Tensor, float]:
    grad = torch.autograd.grad(loss, x_t, retain_graph=False)[0]
    grad_norm = torch.norm(grad)
    x_t_guided = x_t - step_size * grad / (grad_norm + grad_eps)
    return x_t_guided, grad_norm.item()


def run_model_with_feature_taps(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    t: float,
    cond: torch.Tensor,
    layer_aliases: List[str],
    **model_kwargs
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    t_tensor = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
    module_map = resolve_feature_modules(model, layer_aliases)
    with FeatureTapper(module_map) as tapper:
        pred = model(x_t, t_tensor, cond, **model_kwargs)
        feats = tapper.features
    return pred, feats


@torch.no_grad()
def compute_target_features(
    model: torch.nn.Module,
    x_t_ref: torch.Tensor,
    t_ref: float,
    cond: torch.Tensor,
    layer_aliases: List[str],
    **model_kwargs
) -> Dict[str, torch.Tensor]:
    pred, feats = run_model_with_feature_taps(
        model, x_t_ref, t_ref, cond, layer_aliases, **model_kwargs
    )
    return {k: v.detach() for k, v in feats.items()}


def map_voxel_coords_to_feature_grid(
    coords_voxel: np.ndarray,
    voxel_res: int,
    feat_res: int
) -> np.ndarray:
    if coords_voxel.size == 0:
        return coords_voxel
    scale = float(voxel_res) / float(feat_res)
    coords_feat = np.floor(coords_voxel / scale).astype(int)
    coords_feat = np.clip(coords_feat, 0, feat_res - 1)
    return coords_feat


def _common_neighborhood_coords(
    center_t: np.ndarray,
    center_s: np.ndarray,
    resolution: int,
    neighborhood_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    half = neighborhood_size // 2
    # compute relative bounds for target
    t_xmin = max(-half, -center_t[0])
    t_xmax = min(half + 1, resolution - center_t[0])
    t_ymin = max(-half, -center_t[1])
    t_ymax = min(half + 1, resolution - center_t[1])
    t_zmin = max(-half, -center_t[2])
    t_zmax = min(half + 1, resolution - center_t[2])

    # compute relative bounds for source
    s_xmin = max(-half, -center_s[0])
    s_xmax = min(half + 1, resolution - center_s[0])
    s_ymin = max(-half, -center_s[1])
    s_ymax = min(half + 1, resolution - center_s[1])
    s_zmin = max(-half, -center_s[2])
    s_zmax = min(half + 1, resolution - center_s[2])

    # intersection
    cxmin = max(t_xmin, s_xmin)
    cxmax = min(t_xmax, s_xmax)
    cymin = max(t_ymin, s_ymin)
    cymax = min(t_ymax, s_ymax)
    czmin = max(t_zmin, s_zmin)
    czmax = min(t_zmax, s_zmax)

    if cxmax <= cxmin or cymax <= cymin or czmax <= czmin:
        return np.zeros((0, 3), dtype=int), np.zeros((0, 3), dtype=int)

    xs = np.arange(cxmin, cxmax, dtype=int)
    ys = np.arange(cymin, cymax, dtype=int)
    zs = np.arange(czmin, czmax, dtype=int)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    coords_t = grid + center_t[None, :]
    coords_s = grid + center_s[None, :]
    return coords_t, coords_s


def _center_from_coords(coords: List[List[int]]) -> Optional[np.ndarray]:
    if not coords:
        return None
    arr = np.array(coords, dtype=np.float32)
    if arr.size == 0:
        return None
    center = np.round(arr.mean(axis=0)).astype(int)
    return center


def _infer_voxel_resolution(drag_guidance_info: Dict) -> Optional[int]:
    all_coords = []
    for key in ("edit_target_voxels_coord", "edit_source_voxels_coord", "content_voxels_coord"):
        coords = drag_guidance_info.get(key, [])
        if isinstance(coords, list):
            if key == "content_voxels_coord":
                all_coords.extend(coords)
            else:
                for sub in coords:
                    all_coords.extend(sub)
    if not all_coords:
        return None
    arr = np.array(all_coords, dtype=int)
    if arr.size == 0:
        return None
    return int(arr.max() + 1)


def _gather_feat_at_coords(
    feat: torch.Tensor,
    coords: np.ndarray
) -> torch.Tensor:
    if coords.size == 0:
        return feat.new_zeros((feat.shape[1], 0))
    idx = torch.as_tensor(coords, device=feat.device, dtype=torch.long)
    return feat[0, :, idx[:, 0], idx[:, 1], idx[:, 2]]


def compute_contact_feature_guidance_loss(
    guided_feats: Dict[str, torch.Tensor],
    ref_feats: Dict[str, torch.Tensor],
    drag_guidance_info: Dict,
    neighborhood_size: int,
    layer_weights: Optional[Dict[str, float]] = None,
    w_contact: float = 1.0,
    w_content: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = torch.tensor(0.0, device=next(iter(guided_feats.values())).device)
    loss_dict: Dict[str, float] = {}

    voxel_res = _infer_voxel_resolution(drag_guidance_info)
    if voxel_res is None:
        loss_dict["loss_contact_total"] = 0.0
        return total, loss_dict

    edit_targets = drag_guidance_info.get("edit_target_voxels_coord", [])
    edit_sources = drag_guidance_info.get("edit_source_voxels_coord", [])
    content_coords = drag_guidance_info.get("content_voxels_coord", [])

    for alias, feat in guided_feats.items():
        if alias not in ref_feats:
            continue
        guided_grid = _coerce_feature(feat)
        ref_grid = _coerce_feature(ref_feats[alias]).detach()

        _, _, D, H, W = guided_grid.shape
        feat_res = D  # cube

        layer_contact = torch.tensor(0.0, device=guided_grid.device)
        valid_pairs = 0

        for tgt_coords, src_coords in zip(edit_targets, edit_sources):
            tgt_center = _center_from_coords(tgt_coords)
            src_center = _center_from_coords(src_coords)
            if tgt_center is None or src_center is None:
                continue

            tgt_center_feat = map_voxel_coords_to_feature_grid(
                np.array(tgt_center), voxel_res, feat_res
            )
            src_center_feat = map_voxel_coords_to_feature_grid(
                np.array(src_center), voxel_res, feat_res
            )

            coords_t, coords_s = _common_neighborhood_coords(
                tgt_center_feat, src_center_feat, feat_res, neighborhood_size
            )
            if coords_t.size == 0 or coords_s.size == 0:
                continue

            guided_vals = _gather_feat_at_coords(guided_grid, coords_t)
            ref_vals = _gather_feat_at_coords(ref_grid, coords_s)

            cos = F.cosine_similarity(guided_vals, ref_vals, dim=0)
            loss_pair = (1.0 / (0.5 * cos + 0.5)).mean()
            layer_contact = layer_contact + loss_pair
            valid_pairs += 1

        if valid_pairs > 0:
            layer_contact = layer_contact / valid_pairs

        layer_content = torch.tensor(0.0, device=guided_grid.device)
        if w_content > 0.0 and content_coords:
            content_np = np.array(content_coords, dtype=int)
            content_feat = map_voxel_coords_to_feature_grid(content_np, voxel_res, feat_res)
            if content_feat.size > 0:
                content_feat = np.unique(content_feat, axis=0)
                guided_content = _gather_feat_at_coords(guided_grid, content_feat)
                ref_content = _gather_feat_at_coords(ref_grid, content_feat)
                cos = F.cosine_similarity(guided_content, ref_content, dim=0)
                layer_content = (1.0 / (0.5 * cos + 0.5)).mean()

        w = 1.0 if layer_weights is None else layer_weights.get(alias, 1.0)
        layer_loss = w_contact * layer_contact + w_content * layer_content
        total = total + w * layer_loss

        loss_dict[f"loss_contact_{alias}"] = layer_contact.item()
        if w_content > 0.0:
            loss_dict[f"loss_contact_content_{alias}"] = layer_content.item()

    loss_dict["loss_contact_total"] = total.item() if torch.is_tensor(total) else float(total)
    return total, loss_dict

def compute_contact_feature_similarity_stats(
    guided_feats: Dict[str, torch.Tensor],
    ref_feats: Dict[str, torch.Tensor],
    drag_guidance_info: Dict,
    neighborhood_size: int,
    layer_weights: Optional[Dict[str, float]] = None,
    w_contact: float = 1.0,
    w_content: float = 0.0,
) -> Dict[str, float]:
    """Compute mean cosine similarity stats for contact/content regions."""
    stats: Dict[str, float] = {}

    voxel_res = _infer_voxel_resolution(drag_guidance_info)
    if voxel_res is None:
        return stats

    edit_targets = drag_guidance_info.get("edit_target_voxels_coord", [])
    edit_sources = drag_guidance_info.get("edit_source_voxels_coord", [])
    content_coords = drag_guidance_info.get("content_voxels_coord", [])

    total_contact = 0.0
    total_content = 0.0
    total_w = 0.0

    for alias, feat in guided_feats.items():
        if alias not in ref_feats:
            continue
        guided_grid = _coerce_feature(feat)
        ref_grid = _coerce_feature(ref_feats[alias]).detach()

        _, _, D, H, W = guided_grid.shape
        feat_res = D  # cube

        layer_contact = []
        for tgt_coords, src_coords in zip(edit_targets, edit_sources):
            tgt_center = _center_from_coords(tgt_coords)
            src_center = _center_from_coords(src_coords)
            if tgt_center is None or src_center is None:
                continue

            tgt_center_feat = map_voxel_coords_to_feature_grid(
                np.array(tgt_center), voxel_res, feat_res
            )
            src_center_feat = map_voxel_coords_to_feature_grid(
                np.array(src_center), voxel_res, feat_res
            )

            coords_t, coords_s = _common_neighborhood_coords(
                tgt_center_feat, src_center_feat, feat_res, neighborhood_size
            )
            if coords_t.size == 0 or coords_s.size == 0:
                continue

            guided_vals = _gather_feat_at_coords(guided_grid, coords_t)
            ref_vals = _gather_feat_at_coords(ref_grid, coords_s)
            cos = F.cosine_similarity(guided_vals, ref_vals, dim=0)
            layer_contact.append(cos.mean().item())

        if len(layer_contact) > 0:
            mean_contact = float(np.mean(layer_contact))
            stats[f"cos_contact_{alias}"] = mean_contact
        else:
            mean_contact = 0.0
            stats[f"cos_contact_{alias}"] = 0.0

        mean_content = 0.0
        if w_content > 0.0 and content_coords:
            content_np = np.array(content_coords, dtype=int)
            content_feat = map_voxel_coords_to_feature_grid(content_np, voxel_res, feat_res)
            if content_feat.size > 0:
                content_feat = np.unique(content_feat, axis=0)
                guided_content = _gather_feat_at_coords(guided_grid, content_feat)
                ref_content = _gather_feat_at_coords(ref_grid, content_feat)
                cos = F.cosine_similarity(guided_content, ref_content, dim=0)
                mean_content = cos.mean().item()
                stats[f"cos_content_{alias}"] = mean_content

        w = 1.0 if layer_weights is None else layer_weights.get(alias, 1.0)
        total_contact += w * mean_contact
        total_content += w * mean_content
        total_w += w

    if total_w > 0:
        stats["cos_contact_total"] = total_contact / total_w
        if w_content > 0.0:
            stats["cos_content_total"] = total_content / total_w

    return stats