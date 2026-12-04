#!/usr/bin/env python3
"""
half_mask_50 data augmentation script (translate + scale)

Core rules:
1) Auto-detect each object's primary view prefix (e.g. elev62_azim165) from *_masked_no_background.png
2) All augmented images use the same set of geometric transform parameters (dx, dy, scale)
   - Supports manual (explicit values) and visible_center (auto-computed from the visible region)
3) RGBA no-background images (*_masked_no_background.png, *_masked_original.png, *_no_background.png)
   are affine-transformed directly, with out-of-bounds pixels filled transparent
4) combined_mask and background-composited images:
   - When shifting left (dx < 0), fill the right out-of-bounds area black
   - When shifting right (dx > 0), fill the left out-of-bounds area white
   - Top/bottom out-of-bounds areas are filled per-column: occluded columns black, visible columns white
5) Automatically adjusts the translation to keep the "visible region (non-black)" of combined_mask
   from spilling outside the frame
6) Copies through matching files:
   - {object_name}_comprehensive_metadata.json
   - {object_name}_{view}_classification.png
   - {object_name}_{view}_data.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


MASK_BLACK = np.array([0, 0, 0], dtype=np.uint8)
MASK_GRAY = np.array([188, 188, 188], dtype=np.uint8)
MASK_WHITE = np.array([255, 255, 255], dtype=np.uint8)


@dataclass
class Transform:
    dx: float
    dy: float
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply translate+scale augmentation to half_mask_50 and fill mask/background images per the fill rules."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory (e.g. half_mask_50)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory (created automatically)",
    )
    parser.add_argument(
        "--dx", type=float, default=0.0, help="Horizontal shift in pixels, positive=right, negative=left (used in manual mode)"
    )
    parser.add_argument(
        "--dy", type=float, default=0.0, help="Vertical shift in pixels, positive=down, negative=up (used in manual mode)"
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="Scale factor, e.g. 0.9 / 1.1 (used in manual mode)"
    )
    parser.add_argument(
        "--transform-method",
        type=str,
        default="manual",
        choices=["manual", "visible_center"],
        help="Source of the geometric parameters: manual=use dx/dy/scale; visible_center=auto-center+auto-scale from the visible region",
    )
    parser.add_argument(
        "--visible-center-frame-divisor",
        type=float,
        default=1.4,
        help="In visible_center mode, target side length = frame_short_side/divisor, default 1.4",
    )
    parser.add_argument(
        "--visible-center-bias-x",
        type=float,
        default=0.0,
        help="In visible_center mode, horizontal offset of the target center (pixels), positive=right, negative=left",
    )
    parser.add_argument(
        "--visible-center-bias-y",
        type=float,
        default=0.0,
        help="In visible_center mode, vertical offset of the target center (pixels), positive=down, negative=up",
    )
    parser.add_argument(
        "--objects",
        type=str,
        default="",
        help="Comma-separated list of object names; leave empty to process all",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the output directory if they already exist",
    )
    parser.add_argument(
        "--keep-visible",
        action="store_true",
        help="When enabled, automatically clamps dx/dy so the foreground object (gray region) does not spill out of frame (legacy flag name)",
    )
    parser.add_argument(
        "--keep-object-in-frame",
        action="store_true",
        help="When enabled, automatically clamps dx/dy so the foreground object (gray region) does not spill out of frame",
    )
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_any(path: Path) -> Tuple[np.ndarray, str]:
    img = Image.open(path)
    mode = img.mode
    if mode not in ("RGB", "RGBA"):
        if "A" in mode:
            img = img.convert("RGBA")
            mode = "RGBA"
        else:
            img = img.convert("RGB")
            mode = "RGB"
    return np.array(img, dtype=np.uint8), mode


def save_array(arr: np.ndarray, mode: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path)


def is_black_rgb(arr_rgb: np.ndarray) -> np.ndarray:
    return np.all(arr_rgb == MASK_BLACK, axis=-1)


def is_non_black_rgb(arr_rgb: np.ndarray) -> np.ndarray:
    return np.any(arr_rgb != MASK_BLACK, axis=-1)


def nearest_sample(src: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    h, w = src.shape[:2]
    xi = np.rint(src_x).astype(np.int32)
    yi = np.rint(src_y).astype(np.int32)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)

    if src.ndim == 2:
        out = np.zeros(src_x.shape, dtype=src.dtype)
        out[inside] = src[yi[inside], xi[inside]]
        return out

    c = src.shape[2]
    out = np.zeros(src_x.shape + (c,), dtype=src.dtype)
    out[inside] = src[yi[inside], xi[inside]]
    return out


def bilinear_sample(src: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    h, w = src.shape[:2]
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    inside = (src_x >= 0) & (src_x <= (w - 1)) & (src_y >= 0) & (src_y <= (h - 1))
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    wx = src_x - x0
    wy = src_y - y0
    wa = (1 - wx) * (1 - wy)
    wb = wx * (1 - wy)
    wc = (1 - wx) * wy
    wd = wx * wy

    srcf = src.astype(np.float32)
    Ia = srcf[y0c, x0c]
    Ib = srcf[y0c, x1c]
    Ic = srcf[y1c, x0c]
    Id = srcf[y1c, x1c]

    if src.ndim == 2:
        out = Ia * wa + Ib * wb + Ic * wc + Id * wd
        out = np.where(inside, out, 0.0)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    out = (
        Ia * wa[..., None]
        + Ib * wb[..., None]
        + Ic * wc[..., None]
        + Id * wd[..., None]
    )
    out[~inside] = 0.0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def compute_inverse_map(h: int, w: int, t: Transform) -> Tuple[np.ndarray, np.ndarray]:
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    yy, xx = np.indices((h, w), dtype=np.float32)
    src_x = (xx - cx - t.dx) / t.scale + cx
    src_y = (yy - cy - t.dy) / t.scale + cy
    return src_x, src_y


def compute_column_occlusion(mask_rgb: np.ndarray) -> np.ndarray:
    h, w = mask_rgb.shape[:2]
    center_row = h // 2
    row_black = is_black_rgb(mask_rgb[center_row:center_row + 1, :, :])[0]

    if np.any(~row_black):
        return row_black

    black_ratio = np.mean(is_black_rgb(mask_rgb), axis=0)
    return black_ratio >= 0.5


def classify_mask_rgb(mask_rgb: np.ndarray) -> np.ndarray:
    out = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
    black = np.all(mask_rgb == MASK_BLACK, axis=-1)
    gray = np.all(mask_rgb == MASK_GRAY, axis=-1)
    white = np.all(mask_rgb == MASK_WHITE, axis=-1)
    out[black] = 0
    out[gray] = 1
    out[white] = 2
    # Classify any interpolation residue by luminance: dark->black, mid->gray, bright->white
    unknown = ~(black | gray | white)
    if np.any(unknown):
        luminance = mask_rgb[..., 0].astype(np.int16)
        out[unknown & (luminance < 94)] = 0
        out[unknown & (luminance >= 94) & (luminance < 220)] = 1
        out[unknown & (luminance >= 220)] = 2
    return out


def extract_object_region(mask_rgb: np.ndarray) -> np.ndarray:
    labels = classify_mask_rgb(mask_rgb)  # 0:black 1:object(gray) 2:white
    obj = labels == 1
    if np.any(obj):
        return obj
    # Fallback: if there's no clear gray, approximate the object region as non-black & non-white
    not_black = ~np.all(mask_rgb == MASK_BLACK, axis=-1)
    not_white = ~np.all(mask_rgb == MASK_WHITE, axis=-1)
    return not_black & not_white


def adjust_transform_to_keep_object(mask_rgb: np.ndarray, t: Transform) -> Transform:
    h, w = mask_rgb.shape[:2]
    obj = extract_object_region(mask_rgb)
    ys, xs = np.where(obj)
    if xs.size == 0:
        return t

    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    base_min_x = (min_x - cx) * t.scale + cx
    base_max_x = (max_x - cx) * t.scale + cx
    base_min_y = (min_y - cy) * t.scale + cy
    base_max_y = (max_y - cy) * t.scale + cy

    low_dx = -base_min_x
    high_dx = (w - 1) - base_max_x
    low_dy = -base_min_y
    high_dy = (h - 1) - base_max_y

    def clamp_or_mid(v: float, low: float, high: float) -> float:
        if low <= high:
            return min(max(v, low), high)
        return (low + high) / 2.0

    return Transform(
        dx=clamp_or_mid(t.dx, low_dx, high_dx),
        dy=clamp_or_mid(t.dy, low_dy, high_dy),
        scale=t.scale,
    )


def compute_visible_center_transform(
    mask_rgb: np.ndarray,
    frame_divisor: float,
    bias_x: float = 0.0,
    bias_y: float = 0.0,
) -> Transform:
    """
    Build a transform from the visible region (gray):
    1) The largest axis-aligned bounding square of the visible region's bbox
    2) Scale that square to frame_short_side / frame_divisor
    3) Move that square's center to the image center
    """
    if frame_divisor <= 0:
        raise ValueError("--visible-center-frame-divisor must be > 0")

    h, w = mask_rgb.shape[:2]
    obj = extract_object_region(mask_rgb)
    ys, xs = np.where(obj)
    if xs.size == 0:
        return Transform(dx=0.0, dy=0.0, scale=1.0)

    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    bbox_w = max_x - min_x + 1.0
    bbox_h = max_y - min_y + 1.0
    square_side = max(bbox_w, bbox_h)
    if square_side <= 0:
        return Transform(dx=0.0, dy=0.0, scale=1.0)

    frame_short_side = float(min(h, w))
    target_side = frame_short_side / frame_divisor
    scale = target_side / square_side

    square_cx = (min_x + max_x) / 2.0
    square_cy = (min_y + max_y) / 2.0
    frame_cx = (w - 1) / 2.0 + float(bias_x)
    frame_cy = (h - 1) / 2.0 + float(bias_y)

    # dest = (src - c) * s + c + d; aligns the square center with the frame center
    dx = -((square_cx - frame_cx) * scale)
    dy = -((square_cy - frame_cy) * scale)
    return Transform(dx=dx, dy=dy, scale=scale)


def transform_rgba_direct(src: np.ndarray, t: Transform) -> np.ndarray:
    h, w = src.shape[:2]
    src_x, src_y = compute_inverse_map(h, w, t)
    return bilinear_sample(src, src_x, src_y)


def transform_combined_mask(src_mask_rgb: np.ndarray, t: Transform) -> np.ndarray:
    h, w = src_mask_rgb.shape[:2]
    src_x, src_y = compute_inverse_map(h, w, t)
    inside = (src_x >= 0) & (src_x <= (w - 1)) & (src_y >= 0) & (src_y <= (h - 1))
    sampled = nearest_sample(src_mask_rgb, src_x, src_y)

    column_occ = compute_column_occlusion(src_mask_rgb)
    x_round = np.rint(src_x).astype(np.int32)
    x_clamped = np.clip(x_round, 0, w - 1)

    fill_black = (src_x > (w - 1)) | (((src_y < 0) | (src_y > (h - 1))) & column_occ[x_clamped])
    fill_white = (src_x < 0) | (((src_y < 0) | (src_y > (h - 1))) & (~column_occ[x_clamped]))

    out = sampled.copy()
    out[~inside & fill_black] = MASK_BLACK
    out[~inside & fill_white] = MASK_WHITE
    # fill_black/fill_white should cover all out-of-bounds pixels; fall back to white for any boundary rounding error
    out[~inside & ~(fill_black | fill_white)] = MASK_WHITE
    return out


def transform_bg_image_with_mask_fill(
    src_img: np.ndarray,
    t: Transform,
    transformed_mask_rgb: np.ndarray,
    white_fill_value: int = 255,
) -> np.ndarray:
    h, w = src_img.shape[:2]
    src_x, src_y = compute_inverse_map(h, w, t)
    inside = (src_x >= 0) & (src_x <= (w - 1)) & (src_y >= 0) & (src_y <= (h - 1))
    sampled = bilinear_sample(src_img, src_x, src_y)

    labels = classify_mask_rgb(transformed_mask_rgb)  # 0:black 1:gray 2:white
    fill_black = labels == 0
    fill_white = labels != 0

    out = sampled
    if src_img.ndim == 3 and src_img.shape[2] == 4:
        black_px = np.array([0, 0, 0, 255], dtype=np.uint8)
        white_px = np.array([white_fill_value, white_fill_value, white_fill_value, 255], dtype=np.uint8)
    elif src_img.ndim == 3:
        black_px = np.array([0, 0, 0], dtype=np.uint8)
        white_px = np.array([white_fill_value, white_fill_value, white_fill_value], dtype=np.uint8)
    else:
        black_px = np.uint8(0)
        white_px = np.uint8(white_fill_value)

    out[~inside & fill_black] = black_px
    out[~inside & fill_white] = white_px
    return out


def detect_view_prefix(obj_dir: Path) -> Optional[str]:
    candidates = sorted(obj_dir.glob("*_masked_no_background.png"))
    if not candidates:
        return None
    name = candidates[0].name
    return name[: -len("_masked_no_background.png")]


def parse_objects(input_dir: Path, objects_arg: str) -> List[str]:
    all_objects = sorted([p.name for p in input_dir.iterdir() if p.is_dir()])
    if not objects_arg.strip():
        return all_objects
    wanted = [x.strip() for x in objects_arg.split(",") if x.strip()]
    wanted_set = set(wanted)
    missing = [x for x in wanted if x not in all_objects]
    if missing:
        print(f"[WARN] The following objects are not in the input directory and were skipped: {missing}")
    return [x for x in all_objects if x in wanted_set]


def should_transform_rgba(filename: str) -> bool:
    return (
        filename.endswith("_masked_no_background.png")
        or filename.endswith("_masked_original.png")
        or filename.endswith("_no_background.png")
    )


def should_transform_mask(filename: str) -> bool:
    return filename.endswith("_combined_mask.png")


def is_target_view_image(filename: str, view: str) -> bool:
    targets = {
        f"{view}_combined_mask.png",
        f"{view}_masked_no_background.png",
        f"{view}_masked_original.png",
        f"{view}_no_background.png",
        f"{view}_occluded.png",
        f"original_{view}.png",
    }
    return filename in targets


def is_original_view_image(filename: str, view: str) -> bool:
    return filename == f"original_{view}.png"


def is_occluded_view_image(filename: str, view: str) -> bool:
    return filename == f"{view}_occluded.png"


def is_metadata_or_json_copy(filename: str, object_name: str, view: str) -> bool:
    targets = {
        f"{object_name}_comprehensive_metadata.json",
        f"{object_name}_{view}_classification.png",
        f"{object_name}_{view}_data.json",
    }
    return filename in targets


def copy_if_needed(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists() and not overwrite:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def process_object(
    obj_dir: Path,
    out_obj_dir: Path,
    t: Transform,
    transform_method: str,
    visible_center_frame_divisor: float,
    visible_center_bias_x: float,
    visible_center_bias_y: float,
    overwrite: bool,
    keep_visible: bool,
) -> dict:
    view = detect_view_prefix(obj_dir)
    if view is None:
        return {"success": False, "reason": "missing *_masked_no_background.png"}

    mask_path = obj_dir / f"{view}_combined_mask.png"
    if not mask_path.exists():
        return {"success": False, "reason": f"missing mask: {mask_path.name}"}

    src_mask = load_rgb(mask_path)
    if transform_method == "visible_center":
        t_base = compute_visible_center_transform(
            src_mask,
            frame_divisor=visible_center_frame_divisor,
            bias_x=visible_center_bias_x,
            bias_y=visible_center_bias_y,
        )
    else:
        t_base = t
    t_adj = adjust_transform_to_keep_object(src_mask, t_base) if keep_visible else t_base
    transformed_mask = transform_combined_mask(src_mask, t_adj)

    out_obj_dir.mkdir(parents=True, exist_ok=True)
    save_array(transformed_mask, "RGB", out_obj_dir / mask_path.name)

    transformed_count = 1
    copied_count = 0

    for src in sorted(obj_dir.iterdir()):
        if not src.is_file():
            continue
        name = src.name
        dst = out_obj_dir / name

        if name == mask_path.name:
            continue

        if is_metadata_or_json_copy(name, obj_dir.name, view):
            copy_if_needed(src, dst, overwrite=overwrite)
            copied_count += 1
            continue

        lower = name.lower()
        if not (lower.endswith(".png") or lower.endswith(".jpg") or lower.endswith(".jpeg")):
            if lower.endswith(".json"):
                # Only the specifically targeted json files are copied; other json files are skipped
                continue
            # Copy any other file type through unchanged
            copy_if_needed(src, dst, overwrite=overwrite)
            copied_count += 1
            continue

        # Only transform the current view's core images; everything else (random_growth_visualization / classification, etc.) is copied through unchanged
        if not is_target_view_image(name, view):
            copy_if_needed(src, dst, overwrite=overwrite)
            copied_count += 1
            continue

        if is_original_view_image(name, view):
            copy_if_needed(src, dst, overwrite=overwrite)
            copied_count += 1
            continue

        arr, mode = load_any(src)
        if is_occluded_view_image(name, view):
            out = transform_bg_image_with_mask_fill(
                arr,
                t_adj,
                transformed_mask,
                white_fill_value=206,
            )
        elif should_transform_rgba(name):
            if arr.ndim != 3 or arr.shape[2] != 4:
                # Named like an RGBA file but isn't actually one; fall back to the background-fill path
                out = transform_bg_image_with_mask_fill(arr, t_adj, transformed_mask)
            else:
                out = transform_rgba_direct(arr, t_adj)
        elif should_transform_mask(name):
            # Any other *_combined_mask.png besides the primary one is also transformed with the mask rules
            rgb = arr[..., :3] if arr.ndim == 3 else np.stack([arr, arr, arr], axis=-1)
            out = transform_combined_mask(rgb, t_adj)
            mode = "RGB"
        else:
            out = transform_bg_image_with_mask_fill(arr, t_adj, transformed_mask)

        save_array(out, mode, dst)
        transformed_count += 1

    # Also copy any data/classification files that don't match the detected view, to avoid missing files
    for extra in sorted(obj_dir.glob(f"{obj_dir.name}_*_classification.png")):
        copy_if_needed(extra, out_obj_dir / extra.name, overwrite=overwrite)
    for extra in sorted(obj_dir.glob(f"{obj_dir.name}_*_data.json")):
        copy_if_needed(extra, out_obj_dir / extra.name, overwrite=overwrite)
    meta = obj_dir / f"{obj_dir.name}_comprehensive_metadata.json"
    if meta.exists():
        copy_if_needed(meta, out_obj_dir / meta.name, overwrite=overwrite)

    return {
        "success": True,
        "view": view,
        "transform_method": transform_method,
        "dx_used": t_adj.dx,
        "dy_used": t_adj.dy,
        "scale": t_adj.scale,
        "transformed_count": transformed_count,
        "copied_count": copied_count,
    }


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"input-dir does not exist or is not a directory: {input_dir}")
    if args.scale <= 0:
        raise ValueError("--scale must be > 0")
    if args.visible_center_frame_divisor <= 0:
        raise ValueError("--visible-center-frame-divisor must be > 0")

    objects = parse_objects(input_dir, args.objects)
    if not objects:
        print("[INFO] no objects to process")
        return

    t = Transform(dx=float(args.dx), dy=float(args.dy), scale=float(args.scale))
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "transform_method": args.transform_method,
        "visible_center_frame_divisor": args.visible_center_frame_divisor,
        "visible_center_bias": {
            "x": args.visible_center_bias_x,
            "y": args.visible_center_bias_y,
        },
        "requested_transform": {"dx": t.dx, "dy": t.dy, "scale": t.scale},
        "objects": {},
    }

    ok = 0
    fail = 0
    for obj in objects:
        obj_dir = input_dir / obj
        out_obj_dir = output_dir / obj
        result = process_object(
            obj_dir,
            out_obj_dir,
            t,
            transform_method=args.transform_method,
            visible_center_frame_divisor=float(args.visible_center_frame_divisor),
            visible_center_bias_x=float(args.visible_center_bias_x),
            visible_center_bias_y=float(args.visible_center_bias_y),
            overwrite=args.overwrite,
            keep_visible=(args.keep_visible or args.keep_object_in_frame),
        )
        summary["objects"][obj] = result
        if result.get("success"):
            ok += 1
            print(
                f"[OK] {obj}: view={result['view']}, "
                f"dx={result['dx_used']:.2f}, dy={result['dy_used']:.2f}, scale={result['scale']:.4f}"
            )
        else:
            fail += 1
            print(f"[FAIL] {obj}: {result.get('reason')}")

    summary["success"] = ok
    summary["failed"] = fail
    summary_path = output_dir / "augmentation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] success={ok}, failed={fail}, summary={summary_path}")


if __name__ == "__main__":
    main()
