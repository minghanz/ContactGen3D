
import json
import csv
import os
from PIL import Image
import numpy as np

def _filter_close_target_points(points, directions, target_point_neighbors):
    """Remove near-duplicate target points while preserving original order."""
    if points is None:
        return points, directions

    if target_point_neighbors is None:
        return points, directions

    neighbors = max(0.0, min(64.0, float(target_point_neighbors)))
    threshold = neighbors / 64.0
    if threshold <= 0.0:
        return points, directions

    kept_points = []
    kept_dirs = []
    kept_points_np = []

    dirs = directions if directions is not None else []

    for idx, p in enumerate(points):
        p_np = np.asarray(p, dtype=np.float32).reshape(-1)
        # Keep malformed points as-is instead of silently dropping them.
        if p_np.shape[0] != 3:
            kept_points.append(p)
            if idx < len(dirs):
                kept_dirs.append(dirs[idx])
            continue

        too_close = any(np.linalg.norm(p_np - kp_np) < threshold for kp_np in kept_points_np)
        if too_close:
            continue

        kept_points.append(p)
        kept_points_np.append(p_np)
        if idx < len(dirs):
            kept_dirs.append(dirs[idx])

    if len(kept_points) == 0 and len(points) > 0:
        kept_points = [points[0]]
        if len(dirs) > 0:
            kept_dirs = [dirs[0]]

    return kept_points, kept_dirs

def load_cam_info_from_image_name(image_name, obj_name):
    root_renderings = os.environ.get(
        'CONTACTGEN3D_GSO_RENDER_ROOT',
        os.path.abspath(os.path.join(os.getcwd(), '../../demo/gso/rendered4_random_mask_50_test')),
    )
    path_intrinsics = os.path.join(root_renderings, obj_name, 'intrinsics.json')
    path_extrinsics = os.path.join(root_renderings, obj_name, 'metadata.json')

    with open(path_intrinsics, 'r') as f:
        intrinsics = json.load(f)

    fx = intrinsics['fx']
    cx = intrinsics['cx']
    fov = np.arctan2(cx, fx) * 2
    fov = np.rad2deg(fov)

    with open(path_extrinsics, 'r') as f:
        extrinsics = json.load(f)

    elev_azim = '_'.join(image_name.split('_')[:2])
    fpath = elev_azim + '.png'

    for view in extrinsics['views']:
        if view['file_path'] == fpath:
            yaw = 90 - view['azimuth']
            pitch = 90 - view['elevation']
            yaw = np.deg2rad(yaw)
            pitch = np.deg2rad(pitch)
            r = view['distance']
            return yaw, pitch, r, fov

    raise ValueError("Camera info not found")

def image_augment(original_images, original_masks, crop_step, crop_width, crop_mode, pad=False):
    # Multi-step cropping with different modes
    images = []
    masks = []

    for i, (img_data, mask_data) in enumerate(zip(original_images, original_masks)):
        # Check if we have a group of images (list) or a single image
        if isinstance(img_data, list):
            # Multiple images in a group - apply augmentation to each image in the group
            group_images_aug = []
            group_masks_aug = []
            
            for img, mask in zip(img_data, mask_data):
                images_aug = []
                masks_aug = []
                # Add original image (step 0 - no cropping)
                images_aug.append(img)
                masks_aug.append(mask)

                # Generate cropped versions for this image
                for step_num in range(1, crop_step + 1):
                    crop_pixels = step_num * crop_width

                    if crop_mode == 'left' or crop_mode == 'both':
                        # Crop from left
                        cropped_img = img.crop((crop_pixels, 0, img.width, img.height))
                        cropped_mask = mask.crop((crop_pixels, 0, mask.width, mask.height))

                        if pad:
                            padded_img = Image.new('RGB', (img.width, img.height), (0, 0, 0))
                            padded_mask = Image.new('L', (mask.width, mask.height), 0)
                            padded_img.paste(cropped_img, (0, 0))
                            padded_mask.paste(cropped_mask, (0, 0))
                            cropped_img, cropped_mask = padded_img, padded_mask

                        images_aug.append(cropped_img)
                        masks_aug.append(cropped_mask)

                    if crop_mode == 'right' or crop_mode == 'both':
                        # Crop from right
                        cropped_img = img.crop((0, 0, img.width - crop_pixels, img.height))
                        cropped_mask = mask.crop((0, 0, mask.width - crop_pixels, img.height))

                        if pad:
                            padded_img = Image.new('RGB', (img.width, img.height), (255, 255, 255))
                            padded_mask = Image.new('L', (mask.width, mask.height), 255)
                            padded_img.paste(cropped_img, (crop_pixels, 0))
                            padded_mask.paste(cropped_mask, (crop_pixels, 0))
                            cropped_img, cropped_mask = padded_img, padded_mask

                        images_aug.append(cropped_img)
                        masks_aug.append(cropped_mask)

                # Extend the group lists with all augmented images for this single image
                group_images_aug.extend(images_aug)
                group_masks_aug.extend(masks_aug)
            
            images.append(group_images_aug)
            masks.append(group_masks_aug)
        else:
            # Single image - original behavior
            img, mask = img_data, mask_data
            images_aug = []
            masks_aug = []
            # Add original image (step 0 - no cropping)
            images_aug.append(img)
            masks_aug.append(mask)

            # Generate cropped versions
            for step_num in range(1, crop_step + 1):
                crop_pixels = step_num * crop_width

                if crop_mode == 'left' or crop_mode == 'both':
                    # Crop from left
                    cropped_img = img.crop((crop_pixels, 0, img.width, img.height))
                    cropped_mask = mask.crop((crop_pixels, 0, mask.width, mask.height))

                    if pad:
                        padded_img = Image.new('RGB', (img.width, img.height), (0, 0, 0))
                        padded_mask = Image.new('L', (mask.width, mask.height), 0)
                        padded_img.paste(cropped_img, (0, 0))
                        padded_mask.paste(cropped_mask, (0, 0))
                        cropped_img, cropped_mask = padded_img, padded_mask

                    images_aug.append(cropped_img)
                    masks_aug.append(cropped_mask)

                if crop_mode == 'right' or crop_mode == 'both':
                    # Crop from right
                    cropped_img = img.crop((0, 0, img.width - crop_pixels, img.height))
                    cropped_mask = mask.crop((0, 0, mask.width - crop_pixels, img.height))

                    if pad:
                        padded_img = Image.new('RGB', (img.width, img.height), (255, 255, 255))
                        padded_mask = Image.new('L', (mask.width, mask.height), 255)
                        padded_img.paste(cropped_img, (crop_pixels, 0))
                        padded_mask.paste(cropped_mask, (crop_pixels, 0))
                        cropped_img, cropped_mask = padded_img, padded_mask

                    images_aug.append(cropped_img)
                    masks_aug.append(cropped_mask)

            images.append(images_aug)
            masks.append(masks_aug)
    return images, masks

def load_image_list(
    image_list_file: str,
    input_dir: str,
    num_target_points: int,
    target_point_neighbors: int = 0,
) -> tuple:
    images = []
    masks = []
    obj_names = []
    target_points_list = []
    target_directions_list = []
    image_names_list = []
    image_paths_list = []

    with open(image_list_file, 'r') as f:
        # Try to parse as CSV first (new format), fallback to old format
        f.seek(0)  # Reset file pointer
        first_line = f.readline().strip()
        f.seek(0)  # Reset again
    
        if ',' in first_line and first_line.startswith('#'):
            # New CSV format with target points and directions
            csv_reader = csv.reader(f)
            for row in csv_reader:
                if len(row) == 0 or row[0].startswith('#'):
                    continue
                image_path = row[0].strip()
                # Parse target points (required)
                try:
                    target_points = json.loads(row[1])
                except (json.JSONDecodeError, IndexError):
                    print(f"Warning: Could not parse target points for {image_path}, using default")
                    target_points = [[0.4, 0, 0], [-0.4, 0, 0]]
                target_points = target_points[:num_target_points]  # Limit to num_target_points
                
                # Parse target directions (optional)
                try:
                    target_directions = json.loads(row[2])
                except (json.JSONDecodeError, IndexError):
                    print(f"Warning: Could not parse target directions for {image_path}, using default")
                    target_directions = [[-1, 0, 0], [1, 0, 0]]
                target_directions = target_directions[:num_target_points]  # Limit to num_target_points
                
                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    
                    # Check if image_path points to a directory containing multiple images
                    if os.path.isdir(image_full_path):
                        # Load all images from the directory
                        image_group = []
                        mask_group = []
                        image_names_group = []
                        image_paths_group = []
                        
                        # Get all image files in the directory (look for occluded.png files)
                        image_files = [f for f in os.listdir(image_full_path) if f.endswith('occluded.png')]
                        image_files.sort()  # Ensure consistent ordering
                        
                        if not image_files:
                            # Fallback: look for _cropped_original.png files (vysics format)
                            image_files = [f for f in os.listdir(image_full_path) if f.endswith('_cropped_original.png')]
                            image_files.sort()
                        
                        if not image_files:
                            raise ValueError(f"Error: No valid image files found in directory {image_full_path}")
                        
                        for img_file in image_files:
                            img_path = os.path.join(image_full_path, img_file)
                            image_group.append(Image.open(img_path).convert("RGB"))
                            image_names_group.append(img_file)
                            image_paths_group.append(img_path)
                            
                            # Determine mask path based on file format
                            if 'occluded.png' in img_file:
                                mask_path = img_path.replace('occluded.png', 'combined_mask.png')
                                file_mode = 'gso'
                            else:
                                mask_path = img_path.replace('_cropped_original.png', '_mask_cropped.png')
                                file_mode = 'vysics'
                            
                            mask_group.append(Image.open(mask_path).convert("L"))
                        
                        images.append(image_group)
                        masks.append(mask_group)
                        image_names_list.append(image_names_group)
                        image_paths_list.append(image_paths_group)
                        
                        if file_mode == 'gso':
                            output_name = os.path.basename(image_full_path)
                        else:
                            output_name = os.path.basename(image_full_path)
                        obj_names.append(output_name)
                        
                        print(f"Using {file_mode} data - loaded {len(image_group)} images from directory {output_name}")
                        
                    else:
                        # Single image file (original behavior)
                        if not os.path.exists(image_full_path):
                            raise ValueError(f"Error: Image path {image_full_path} does not exist.")
                        images.append(Image.open(image_full_path).convert("RGB"))
                        image_names_list.append(os.path.basename(image_full_path))
                        image_paths_list.append(image_full_path)
                        if 'occluded.png' in image_full_path:
                            mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                            # print(f"Using gso data")
                            file_mode = 'gso'
                        else:
                            assert '_cropped_original.png' in image_full_path, "Expect vysics data format"
                            mask_path = image_full_path.replace('_cropped_original.png', '_mask_cropped.png')
                            # print(f"Using vysics data")
                            file_mode = 'vysics'
                        masks.append(Image.open(mask_path).convert("L"))

                        if file_mode == 'gso':
                            output_name = os.path.dirname(image_full_path).split('/')[-1]
                        else:
                            assert file_mode == 'vysics', f"Unknown file mode {file_mode}"
                            output_name = os.path.basename(image_full_path).replace('_cropped_original.png', '')
                        obj_names.append(output_name)
                    
                    target_points, target_directions = _filter_close_target_points(
                        target_points, target_directions, target_point_neighbors
                    )
                    target_points_list.append(target_points)
                    target_directions_list.append(target_directions)
        else:
            # Old format - single image path per line
            for line in f:
                if line.startswith('#'):
                    continue
                image_path = line.strip()
                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    
                    # Check if image_path points to a directory containing multiple images
                    if os.path.isdir(image_full_path):
                        # Load all images from the directory
                        image_group = []
                        mask_group = []
                        image_names_group = []
                        image_paths_group = []
                        
                        # Get all image files in the directory (look for occluded.png files)
                        image_files = [f for f in os.listdir(image_full_path) if f.endswith('occluded.png')]
                        image_files.sort()  # Ensure consistent ordering
                        
                        if not image_files:
                            print(f"Warning: No valid image files found in directory {image_full_path}.")
                            continue
                        
                        for img_file in image_files:
                            img_path = os.path.join(image_full_path, img_file)
                            image_group.append(Image.open(img_path).convert("RGB"))
                            image_names_group.append(img_file)
                            image_paths_group.append(img_path)
                            mask_path = img_path.replace('occluded.png', 'combined_mask.png')
                            mask_group.append(Image.open(mask_path).convert("L"))
                        
                        images.append(image_group)
                        masks.append(mask_group)
                        image_names_list.append(image_names_group)
                        image_paths_list.append(image_paths_group)
                        output_name = os.path.basename(image_full_path)
                        obj_names.append(output_name)
                        
                        print(f"Loaded {len(image_group)} images from directory {output_name}")
                        
                    else:
                        # Single image file (original behavior)
                        if not os.path.exists(image_full_path):
                            print(f"Warning: Image path {image_full_path} does not exist.")
                            continue
                        images.append(Image.open(image_full_path).convert("RGB"))
                        image_names_list.append(os.path.basename(image_full_path))
                        image_paths_list.append(image_full_path)
                        mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                        masks.append(Image.open(mask_path).convert("L"))
                        output_name = os.path.dirname(image_full_path).split('/')[-1]
                        obj_names.append(output_name)
                    
                    # Use default target points and directions for old format
                    default_points = [[0.4, 0, 0], [-0.4, 0, 0]] if num_target_points == 2 else [[0.4, 0, 0]]
                    default_dirs = [[-1, 0, 0], [1, 0, 0]] if num_target_points == 2 else [[-1, 0, 0]]
                    default_points, default_dirs = _filter_close_target_points(
                        default_points, default_dirs, target_point_neighbors
                    )
                    target_points_list.append(default_points)
                    target_directions_list.append(default_dirs)

    return images, masks, obj_names, target_points_list, target_directions_list, image_names_list, image_paths_list


def load_image_list_from_json(
    image_list_file: str,
    input_dir: str,
    num_target_points: int,
    alignment_params_dir: str,
    alignment_suffix: str = "_converted_points.json",
    prefer_json: bool = True,
    target_point_neighbors: int = 0,
) -> tuple:
    """
    Load images/masks from image_list_file (csv/txt), but load target points/directions
    from per-object JSON files in alignment_params_dir if available.

    JSON filename: {obj_name}{alignment_suffix}
    JSON structure expected:
      data['converted_pred_points'] with keys like:
        - right_most_point_3d, right_most_point_normal
        - middle_point_3d, middle_point_normal
        - random_points: { points_3d, normals }
    """
    images = []
    masks = []
    obj_names = []
    target_points_list = []
    target_directions_list = []
    image_names_list = []
    image_paths_list = []

    def _default_points_dirs(n: int):
        if n == 2:
            return [[0.4, 0, 0], [-0.4, 0, 0]], [[-1, 0, 0], [1, 0, 0]]
        return [[0.4, 0, 0]], [[-1, 0, 0]]

    def _load_json_points(obj_name: str):
        if not alignment_params_dir:
            return None

        json_path = os.path.join(alignment_params_dir, f"{obj_name}{alignment_suffix}")
        if not os.path.exists(json_path):
            return None

        try:
            data = json.load(open(json_path, "r"))
            cp = data.get("converted_pred_points", {})

            right_p = cp.get("right_most_point_3d")
            right_n = cp.get("right_most_point_normal")
            mid_p = cp.get("middle_point_3d")
            mid_n = cp.get("middle_point_normal")

            rand = cp.get("random_points", {}) or {}
            rand_p = rand.get("points_3d")
            rand_n = rand.get("normals")

            if right_p is None or right_n is None:
                return None

            if num_target_points == 1:
                pts = [right_p]
                dirs = [[-x for x in right_n]]
                return pts, dirs

            if num_target_points == 2 and mid_p is not None and mid_n is not None:
                pts = [right_p, mid_p]
                dirs = [[-x for x in right_n], [-x for x in mid_n]]
                return pts, dirs

            if num_target_points > 2 and rand_p is not None and rand_n is not None:
                pts = rand_p[:num_target_points]
                dirs = [[-x for x in n] for n in rand_n[:num_target_points]]
                return pts, dirs

            # Fallback: repeat right-most
            pts = [right_p] * num_target_points
            dirs = [[-x for x in right_n]] * num_target_points
            return pts, dirs

        except Exception as e:
            print(f"Warning: failed to load JSON for {obj_name}: {e}")
            return None

    with open(image_list_file, "r") as f:
        f.seek(0)
        first_line = f.readline().strip()
        f.seek(0)

        is_csv = ("," in first_line and first_line.startswith("#"))

        def _handle_one_image_path(image_path: str, csv_row=None):
            image_full_path = os.path.join(input_dir, image_path)
            if not os.path.exists(image_full_path):
                print(f"Warning: Image path {image_full_path} does not exist.")
                return

            # obj_name is parent folder name for gso-style paths
            obj_name = os.path.dirname(image_full_path).split("/")[-1]

            # 1) JSON first (if prefer_json)
            pts_dirs = _load_json_points(obj_name) if prefer_json else None

            # 2) If JSON missing, optionally fallback to CSV-provided points/directions (if any)
            if pts_dirs is None and csv_row is not None:
                try:
                    pts = json.loads(csv_row[1])
                except Exception:
                    pts, _ = _default_points_dirs(num_target_points)
                try:
                    dirs = json.loads(csv_row[2])
                except Exception:
                    _, dirs = _default_points_dirs(num_target_points)
                pts_dirs = (pts, dirs)

            # 3) If still none, use defaults
            if pts_dirs is None:
                pts, dirs = _default_points_dirs(num_target_points)
            else:
                pts, dirs = pts_dirs

            pts = pts[:num_target_points]
            dirs = dirs[:num_target_points]
            pts, dirs = _filter_close_target_points(pts, dirs, target_point_neighbors)

            images.append(Image.open(image_full_path).convert("RGB"))
            image_names_list.append(os.path.basename(image_full_path))
            image_paths_list.append(image_full_path)

            if "occluded.png" in image_full_path:
                mask_path = image_full_path.replace("occluded.png", "combined_mask.png")
            else:
                mask_path = image_full_path.replace("_cropped_original.png", "_mask_cropped.png")
            masks.append(Image.open(mask_path).convert("L"))

            obj_names.append(obj_name)
            target_points_list.append(pts)
            target_directions_list.append(dirs)

        if is_csv:
            csv_reader = csv.reader(f)
            for row in csv_reader:
                if len(row) == 0 or row[0].startswith("#"):
                    continue
                image_path = row[0].strip()
                if image_path:
                    _handle_one_image_path(image_path, csv_row=row)
        else:
            for line in f:
                if line.startswith("#"):
                    continue
                image_path = line.strip()
                if image_path:
                    _handle_one_image_path(image_path, csv_row=None)

    return images, masks, obj_names, target_points_list, target_directions_list, image_names_list, image_paths_list
