
import json
import csv
import os
from PIL import Image
import numpy as np

def load_cam_info_from_image_name(image_name, obj_name):
    root_renderings = os.path.join('demo/gso/rendered4_random_mask_50_test')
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

    for i, (img, mask) in enumerate(zip(original_images, original_masks)):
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

def filter_close_points(points, directions, point_distance_threshold):
    """
    Keep the first point in order and drop later points that are too close
    to any previously kept point.
    """
    if point_distance_threshold <= 0.0 or len(points) <= 1:
        return points, directions, 0

    kept_points = []
    kept_directions = []
    removed_count = 0

    for idx, point in enumerate(points):
        point_arr = np.asarray(point, dtype=float)
        too_close = False
        for kept_point in kept_points:
            if np.linalg.norm(point_arr - np.asarray(kept_point, dtype=float)) < point_distance_threshold:
                too_close = True
                break
        if too_close:
            removed_count += 1
            continue

        kept_points.append(point)
        if idx < len(directions):
            kept_directions.append(directions[idx])
        else:
            kept_directions.append([0.0, 0.0, 0.0])

    return kept_points, kept_directions, removed_count

def load_image_list(image_list_file: str, input_dir: str, num_target_points: int,
                     target_point_neighbors: int = 0) -> tuple:
    images = []
    masks = []
    obj_names = []
    target_points_list = []
    target_directions_list = []
    image_names_list = []
    image_paths_list = []
    point_distance_threshold = float(target_point_neighbors) / 64.0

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

                # Parse target directions (optional)
                try:
                    target_directions = json.loads(row[2])
                except (json.JSONDecodeError, IndexError):
                    print(f"Warning: Could not parse target directions for {image_path}, using default")
                    target_directions = [[-1, 0, 0], [1, 0, 0]]

                target_points, target_directions, removed_count = filter_close_points(
                    target_points, target_directions, point_distance_threshold
                )
                if removed_count > 0:
                    print(
                        f"Removed {removed_count} close target points for {image_path} "
                        f"(threshold={point_distance_threshold:.4f})"
                    )
                target_points = target_points[:num_target_points]  # Limit to num_target_points
                target_directions = target_directions[:num_target_points]  # Limit to num_target_points

                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    if not os.path.exists(image_full_path):
                        raise ValueError(f"Error: Image path {image_full_path} does not exist.")
                    images.append(Image.open(image_full_path).convert("RGB"))
                    image_names_list.append(os.path.basename(image_full_path))
                    image_paths_list.append(image_full_path)
                    if 'occluded.png' in image_full_path:
                        mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                        print(f"Using gso data")
                        file_mode = 'gso'
                    else:
                        assert '_cropped_original.png' in image_full_path, "Expect vysics data format"
                        mask_path = image_full_path.replace('_cropped_original.png', '_mask_cropped.png')
                        print(f"Using vysics data")
                        file_mode = 'vysics'
                    masks.append(Image.open(mask_path).convert("L"))
                    target_points_list.append(target_points)
                    target_directions_list.append(target_directions)

                    if file_mode == 'gso':
                        output_name = os.path.dirname(image_full_path).split('/')[-1]
                    else:
                        assert file_mode == 'vysics', f"Unknown file mode {file_mode}"
                        output_name = os.path.basename(image_full_path).replace('_cropped_original.png', '')
                    obj_names.append(output_name)
        else:
            # Old format - single image path per line
            for line in f:
                if line.startswith('#'):
                    continue
                image_path = line.strip()
                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    if not os.path.exists(image_full_path):
                        print(f"Warning: Image path {image_full_path} does not exist.")
                        continue
                    images.append(Image.open(image_full_path).convert("RGB"))
                    image_names_list.append(os.path.basename(image_full_path))
                    image_paths_list.append(image_full_path)
                    mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                    masks.append(Image.open(mask_path).convert("L"))
                    # Use default target points and directions for old format
                    target_points_list.append([[0.4, 0, 0], [-0.4, 0, 0]] if num_target_points == 2 else [[0.4, 0, 0]])
                    target_directions_list.append([[-1, 0, 0], [1, 0, 0]] if num_target_points == 2 else [[-1, 0, 0]])

                    output_name = os.path.dirname(image_full_path).split('/')[-1]
                    obj_names.append(output_name)

    return images, masks, obj_names, target_points_list, target_directions_list, image_names_list, image_paths_list

def load_image_list_from_json(image_list_file: str, input_dir: str, num_target_points: int,
                              alignment_params_dir: str = None, alignment_suffix: str = '_converted_points',
                              target_point_neighbors: int = 0) -> tuple:
    """
    Load target point data from an image list and companion JSON files.

    Args:
        image_list_file: Image list file path.
        input_dir: Input image directory.
        num_target_points: Number of target points.
        alignment_params_dir: Directory containing point JSON files.
        alignment_suffix: JSON file suffix.
        target_point_neighbors: Distance threshold parameter in [0, 64].

    Returns:
        (images, masks, obj_names, target_points_list, target_directions_list, image_names_list, image_paths_list)
    """
    images = []
    masks = []
    obj_names = []
    target_points_list = []
    target_directions_list = []
    image_names_list = []
    image_paths_list = []
    point_distance_threshold = float(target_point_neighbors) / 64.0

    def load_json_points(object_name):
        """Load converted point data from a JSON file."""
        if not alignment_params_dir:
            return None

        json_filename = f"{object_name}{alignment_suffix}.json"
        json_path = os.path.join(alignment_params_dir, json_filename)

        if not os.path.exists(json_path):
            print(f"Warning: JSON file not found: {json_path}")
            return None

        try:
            with open(json_path, 'r') as f:
                data = json.load(f)

            converted_points = data.get('converted_pred_points', {})
            right_most_point = converted_points.get('right_most_point_3d')
            right_most_normal = converted_points.get('right_most_point_normal')
            middle_point = converted_points.get('middle_point_3d')
            middle_normal = converted_points.get('middle_point_normal')
            random_points_data = converted_points.get('random_points', {})
            random_points = random_points_data.get('points_3d')
            random_normals = random_points_data.get('normals')

            if right_most_point and right_most_normal:
                # Build target points and directions.
                if num_target_points == 1:
                    target_points = [right_most_point]
                    # Use the negative normal as the guidance direction.
                    target_directions = [[-x for x in right_most_normal]]
                elif num_target_points == 2 and middle_point and middle_normal:
                    target_points = [right_most_point, middle_point]
                    target_directions = [[-x for x in right_most_normal], [-x for x in middle_normal]]
                elif num_target_points > 2 and random_points and random_normals:
                    target_points = random_points[:num_target_points]
                    target_directions = [[-x for x in normal] for normal in random_normals[:num_target_points]]
                else:
                    # Fall back to duplicating the rightmost point.
                    target_points = [right_most_point, right_most_point]
                    target_directions = [[-x for x in right_most_normal], [-x for x in right_most_normal]]

                print(f"Loaded from JSON - {object_name}: points={len(target_points)}")
                return target_points, target_directions

        except Exception as e:
            print(f"Error loading JSON {json_path}: {e}")


        return None

    with open(image_list_file, 'r') as f:
        # Detect whether this is CSV-style input.
        f.seek(0)
        first_line = f.readline().strip()
        f.seek(0)

        if ',' in first_line and first_line.startswith('#'):
            # CSV input is supported, but JSON point files take priority.
            csv_reader = csv.reader(f)
            for row in csv_reader:
                if len(row) == 0 or row[0].startswith('#'):
                    continue
                image_path = row[0].strip()

                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    if not os.path.exists(image_full_path):
                        print(f"Warning: Image path {image_full_path} does not exist.")
                        continue

                    # Extract object name.
                    object_name = os.path.dirname(image_full_path).split('/')[-1]

                    # Try to load point data from JSON.
                    json_result = load_json_points(object_name)

                    if json_result:
                        # Use JSON data.
                        target_points, target_directions = json_result
                    else:
                        # Fall back to CSV data.
                        try:
                            target_points = json.loads(row[1])
                            target_directions = json.loads(row[2])
                        except (IndexError, json.JSONDecodeError):
                            # Use default values.
                            target_points = [[0.4, 0, 0], [-0.4, 0, 0]] if num_target_points == 2 else [[0.4, 0, 0]]
                            target_directions = [[-1, 0, 0], [1, 0, 0]] if num_target_points == 2 else [[-1, 0, 0]]

                        print(f"Using CSV data for {object_name}")

                    target_points, target_directions, removed_count = filter_close_points(
                        target_points, target_directions, point_distance_threshold
                    )
                    if removed_count > 0:
                        print(
                            f"Removed {removed_count} close target points for {object_name} "
                            f"(threshold={point_distance_threshold:.4f})"
                        )
                    # Limit the number of target points.
                    target_points = target_points[:num_target_points]
                    target_directions = target_directions[:num_target_points]

                    images.append(Image.open(image_full_path).convert("RGB"))
                    image_names_list.append(os.path.basename(image_full_path))
                    image_paths_list.append(image_full_path)
                    mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                    masks.append(Image.open(mask_path).convert("L"))
                    target_points_list.append(target_points)
                    target_directions_list.append(target_directions)
                    obj_names.append(object_name)
        else:
            # Legacy input format: one image path per line.
            for line in f:
                if line.startswith('#'):
                    continue
                image_path = line.strip()
                if image_path:
                    image_full_path = os.path.join(input_dir, image_path)
                    if not os.path.exists(image_full_path):
                        print(f"Warning: Image path {image_full_path} does not exist.")
                        continue

                    # Extract object name.
                    object_name = os.path.dirname(image_full_path).split('/')[-1]

                    # Try to load point data from JSON.
                    json_result = load_json_points(object_name)

                    if json_result:
                        target_points, target_directions = json_result
                    else:
                        # Use default values.
                        target_points = [[0.4, 0, 0], [-0.4, 0, 0]] if num_target_points == 2 else [[0.4, 0, 0]]
                        target_directions = [[-1, 0, 0], [1, 0, 0]] if num_target_points == 2 else [[-1, 0, 0]]
                        print(f"Using default values for {object_name}")

                    target_points, target_directions, removed_count = filter_close_points(
                        target_points, target_directions, point_distance_threshold
                    )
                    if removed_count > 0:
                        print(
                            f"Removed {removed_count} close target points for {object_name} "
                            f"(threshold={point_distance_threshold:.4f})"
                        )
                    target_points = target_points[:num_target_points]
                    target_directions = target_directions[:num_target_points]

                    images.append(Image.open(image_full_path).convert("RGB"))
                    image_names_list.append(os.path.basename(image_full_path))
                    image_paths_list.append(image_full_path)
                    mask_path = image_full_path.replace('occluded.png', 'combined_mask.png')
                    masks.append(Image.open(mask_path).convert("L"))
                    target_points_list.append(target_points)
                    target_directions_list.append(target_directions)
                    obj_names.append(object_name)

    return images, masks, obj_names, target_points_list, target_directions_list, image_names_list, image_paths_list
