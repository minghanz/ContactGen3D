import os
import imageio
import torch
import numpy as np
import copy
import json
import trimesh
from amodal3r.utils import render_utils, postprocessing_utils, main_utils


def _normalize_angle_deg(a):
    #  [0, 360)
    a = float(a) % 360.0
    return a if a >= 0.0 else a + 360.0


def _compute_elev_az_from_w2c(view):
    """
     w2c , elevation / azimuth(:)
    :
      elevation = asin(z/r) ∈ [-90, 90]
      azimuth   = atan2(y, x) ∈ [-180, 180] →  [0, 360)
    """
    import numpy as np
    w2c = np.array(view['w2c'], dtype=float)
    c2w = np.linalg.inv(w2c)
    cam = c2w[:3, 3]
    r = np.linalg.norm(cam) + 1e-12
    elev = np.degrees(np.arcsin(cam[2] / r))
    az = np.degrees(np.arctan2(cam[1], cam[0]))
    return float(elev), _normalize_angle_deg(az)


def _pick_first_by_min_elev_then_azimuth(views):
    """
     elevation ; azimuth   view.
     metadata  'elevation'/'azimuth' ;
     w2c .
    """
    scored = []
    for v in views:
        if ('elevation' in v) and ('azimuth' in v):
            elev = float(v['elevation'])
            az = _normalize_angle_deg(float(v['azimuth']))
        else:
            elev, az = _compute_elev_az_from_w2c(v)
        scored.append((elev, az, v))
    # :elevation , azimuth 
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2], scored[0][0], scored[0][1]  # view, elev, az


def normalize_gaussian_model(gaussian_model, target_scale=0.6):
    """"""
    normalized_gaussian = copy.deepcopy(gaussian_model)
    world_xyz = normalized_gaussian.get_xyz
    bbox_min = torch.min(world_xyz, dim=0)[0]
    bbox_max = torch.max(world_xyz, dim=0)[0]
    bbox_size = bbox_max - bbox_min
    bbox_mean = (bbox_max + bbox_min) / 2

    scale_factor = target_scale / torch.max(bbox_size)
    normalized_world_xyz = (world_xyz - bbox_mean) * scale_factor
    normalized_gaussian._xyz = (normalized_world_xyz - normalized_gaussian.aabb[None, :3]) / normalized_gaussian.aabb[
        None, 3:]

    if hasattr(normalized_gaussian, '_scaling') and normalized_gaussian._scaling is not None:
        normalized_gaussian._scaling = normalized_gaussian._scaling + torch.log(scale_factor)

    return normalized_gaussian


def _rotation_matrix_xyz_90(rx_deg, ry_deg, rz_deg):
    rx = np.deg2rad(float(rx_deg))
    ry = np.deg2rad(float(ry_deg))
    rz = np.deg2rad(float(rz_deg))

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, cx, -sx],
                   [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy],
                   [0.0, 1.0, 0.0],
                   [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0],
                   [sz, cz, 0.0],
                   [0.0, 0.0, 1.0]], dtype=np.float64)
    # Column-vector convention: p' = Rz * Ry * Rx * p
    return np.round(Rz @ Ry @ Rx, decimals=6)


def _generate_unique_90deg_rotations():
    candidates = []
    seen = set()
    for rx in (0, 90, 180, 270):
        for ry in (0, 90, 180, 270):
            for rz in (0, 90, 180, 270):
                R = _rotation_matrix_xyz_90(rx, ry, rz)
                key = tuple(int(v * 1_000_000) for v in R.reshape(-1))
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((rx, ry, rz, R))
    return candidates


def _normalize_points_for_rotation_match(points):
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0, keepdims=True)
    points = points - center
    bbox = points.max(axis=0) - points.min(axis=0)
    scale = float(np.max(bbox))
    if scale < 1e-9:
        return points
    return points / scale


def _symmetric_chamfer_distance(pts_a, pts_b):
    a = torch.from_numpy(pts_a).float()
    b = torch.from_numpy(pts_b).float()
    d = torch.cdist(a, b, p=2)
    return float(d.min(dim=1).values.mean() + d.min(dim=0).values.mean())


def _directed_min_distances_chunked(src_pts, dst_pts, chunk_size=2048):
    src_t = torch.from_numpy(np.asarray(src_pts, dtype=np.float32))
    dst_t = torch.from_numpy(np.asarray(dst_pts, dtype=np.float32))
    mins = []
    for i in range(0, src_t.shape[0], chunk_size):
        j = min(i + chunk_size, src_t.shape[0])
        d = torch.cdist(src_t[i:j], dst_t, p=2)
        mins.append(d.min(dim=1).values)
    return torch.cat(mins, dim=0)


def _compute_pointset_distance(src_pts, dst_pts, use_chamfer=False):
    mins_ab = _directed_min_distances_chunked(src_pts, dst_pts)
    mins_ba = _directed_min_distances_chunked(dst_pts, src_pts)
    if use_chamfer:
        return float(mins_ab.mean() + mins_ba.mean())
    return float(max(mins_ab.max().item(), mins_ba.max().item()))


def _mesh_result_to_trimesh(mesh_result):
    vertices = mesh_result.vertices
    faces = mesh_result.faces
    if hasattr(vertices, 'detach'):
        vertices = vertices.detach()
    if hasattr(vertices, 'cpu'):
        vertices = vertices.cpu()
    if hasattr(vertices, 'numpy'):
        vertices = vertices.numpy()
    if hasattr(faces, 'detach'):
        faces = faces.detach()
    if hasattr(faces, 'cpu'):
        faces = faces.cpu()
    if hasattr(faces, 'numpy'):
        faces = faces.numpy()
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _build_ref_mesh_path(prealign_root, object_name, prealign_variant):
    return os.path.join(prealign_root, 'outputs', object_name, prealign_variant, 'mesh.ply')


def _rotation_matrix_z(yaw_deg):
    a = np.deg2rad(float(yaw_deg))
    return np.array([[np.cos(a), -np.sin(a), 0.0],
                     [np.sin(a), np.cos(a), 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _find_best_discrete_rotation(outputs, object_name, prealign_root, prealign_variant='none-p60deg-c_right_2',
                                 n_points=1024):
    if not prealign_root or not object_name:
        return None

    ref_mesh_path = _build_ref_mesh_path(prealign_root, object_name, prealign_variant)
    if not os.path.exists(ref_mesh_path):
        print(f"[prealign] reference mesh not found: {ref_mesh_path}")
        return None

    try:
        pred_mesh = _mesh_result_to_trimesh(outputs['mesh'][0])
        ref_mesh = trimesh.load(ref_mesh_path, force='mesh', process=False)
    except Exception as e:
        print(f"[prealign] failed to load meshes for {object_name}: {e}")
        return None

    if len(pred_mesh.vertices) < 8 or len(ref_mesh.vertices) < 8:
        print(f"[prealign] mesh too small, skip for {object_name}")
        return None

    n_pred = min(int(n_points), len(pred_mesh.vertices))
    n_ref = min(int(n_points), len(ref_mesh.vertices))
    pred_pts = np.asarray(pred_mesh.sample(n_pred), dtype=np.float64)
    ref_pts = np.asarray(ref_mesh.sample(n_ref), dtype=np.float64)
    pred_center = pred_pts.mean(axis=0, keepdims=True)
    ref_norm = _normalize_points_for_rotation_match(ref_pts)

    best = None
    for rx, ry, rz, R in _generate_unique_90deg_rotations():
        rotated = (pred_pts - pred_center) @ R.T + pred_center
        rotated_norm = _normalize_points_for_rotation_match(rotated)
        dist = _symmetric_chamfer_distance(rotated_norm, ref_norm)
        if (best is None) or (dist < best['distance']):
            best = {'rx': rx, 'ry': ry, 'rz': rz, 'R': R, 'distance': dist}

    if best is not None:
        print(
            f"[prealign] {object_name}: best discrete rotation "
            f"(rx={best['rx']}, ry={best['ry']}, rz={best['rz']}), distance={best['distance']:.6f}"
        )
    return best


def refine_alignment_params_locally(pred_mesh, gt_mesh, init_yaw_degrees=0.0, init_scale_factor=0.6,
                                   yaw_candidates=(0, 90, 180, 270), scale_ratio_range=(0.8, 1.25),
                                   n_samples=4096, use_chamfer=False):
    if pred_mesh is None or gt_mesh is None:
        return None

    if len(pred_mesh.vertices) < 8 or len(gt_mesh.vertices) < 8:
        print("[json_local_opt] mesh too small, skip local refinement")
        return None

    n_pred = min(int(n_samples), len(pred_mesh.vertices))
    n_gt = min(int(n_samples), len(gt_mesh.vertices))
    pred_pts = np.asarray(pred_mesh.sample(n_pred), dtype=np.float64)
    gt_pts = np.asarray(gt_mesh.sample(n_gt), dtype=np.float64)

    pred_pts = pred_pts - pred_pts.mean(axis=0, keepdims=True)
    gt_pts = gt_pts - gt_pts.mean(axis=0, keepdims=True)

    init_scale = float(init_scale_factor)
    if init_scale <= 1e-8:
        print("[json_local_opt] invalid init scale, skip local refinement")
        return None

    base_rot = _rotation_matrix_z(init_yaw_degrees)
    pred_base = (pred_pts @ base_rot.T) * init_scale

    ratio_min, ratio_max = float(scale_ratio_range[0]), float(scale_ratio_range[1])
    if ratio_min <= 1e-8 or ratio_max <= 1e-8 or ratio_min > ratio_max:
        print(f"[json_local_opt] invalid scale ratio range: {scale_ratio_range}")
        return None

    best_distance = float('inf')
    best_yaw_delta = 0.0
    best_scale_ratio = 1.0

    print(f"[json_local_opt] local search: base_yaw={float(init_yaw_degrees):.3f}°, "
          f"base_scale={init_scale:.6f}, yaw_candidates={list(yaw_candidates)}, "
          f"scale_ratio_range={scale_ratio_range}, samples={n_samples}, "
          f"metric={'chamfer' if use_chamfer else 'hausdorff'}")

    for yaw_delta in yaw_candidates:
        delta_rot = _rotation_matrix_z(yaw_delta)
        pred_rot = pred_base @ delta_rot.T

        def scale_ratio_objective(scale_ratio):
            ratio = float(scale_ratio)
            if ratio <= 1e-8:
                return float('inf')
            return _compute_pointset_distance(pred_rot * ratio, gt_pts, use_chamfer=use_chamfer)

        try:
            from scipy.optimize import minimize_scalar
            result = minimize_scalar(scale_ratio_objective, bounds=(ratio_min, ratio_max), method='bounded')
            cur_ratio = float(result.x)
            cur_dist = float(result.fun)
        except Exception:
            grid = np.linspace(ratio_min, ratio_max, 40)
            values = np.array([scale_ratio_objective(r) for r in grid], dtype=np.float64)
            best_idx = int(np.argmin(values))
            cur_ratio = float(grid[best_idx])
            cur_dist = float(values[best_idx])

        cur_yaw = float(init_yaw_degrees) + float(yaw_delta)
        cur_scale = init_scale * cur_ratio
        print(f"[json_local_opt] delta_yaw={float(yaw_delta):.3f}°, yaw={cur_yaw:.3f}°, "
              f"scale_ratio={cur_ratio:.6f}, scale={cur_scale:.6f}, distance={cur_dist:.6f}")

        if cur_dist < best_distance:
            best_distance = cur_dist
            best_yaw_delta = float(yaw_delta)
            best_scale_ratio = cur_ratio

    return {
        'best_yaw_delta_degrees': best_yaw_delta,
        'best_yaw_degrees': float(init_yaw_degrees) + best_yaw_delta,
        'best_scale_ratio': best_scale_ratio,
        'best_scale_factor': init_scale * best_scale_ratio,
        'best_distance': best_distance,
    }


def _find_best_yaw_scale_alignment(outputs, object_name, prealign_root, prealign_variant='none-p60deg-c_right_2',
                                   yaw_candidates=(0, 90, 180, 270), scale_range=(0.1, 5.0),
                                   n_samples=4096, use_chamfer=False):
    if not prealign_root or not object_name:
        return None

    ref_mesh_path = _build_ref_mesh_path(prealign_root, object_name, prealign_variant)
    if not os.path.exists(ref_mesh_path):
        print(f"[root_yaw_scale] reference mesh not found: {ref_mesh_path}")
        return None

    try:
        pred_mesh = _mesh_result_to_trimesh(outputs['mesh'][0])
        ref_mesh = trimesh.load(ref_mesh_path, force='mesh', process=False)
    except Exception as e:
        print(f"[root_yaw_scale] failed to load meshes for {object_name}: {e}")
        return None

    if len(pred_mesh.vertices) < 8 or len(ref_mesh.vertices) < 8:
        print(f"[root_yaw_scale] mesh too small, skip for {object_name}")
        return None

    n_pred = min(int(n_samples), len(pred_mesh.vertices))
    n_ref = min(int(n_samples), len(ref_mesh.vertices))
    pred_pts = np.asarray(pred_mesh.sample(n_pred), dtype=np.float64)
    ref_pts = np.asarray(ref_mesh.sample(n_ref), dtype=np.float64)
    pred_pts = pred_pts - pred_pts.mean(axis=0, keepdims=True)
    ref_pts = ref_pts - ref_pts.mean(axis=0, keepdims=True)

    best_distance = float('inf')
    best_yaw = 0.0
    best_scale = 1.0

    print(f"[root_yaw_scale] searching {object_name}: yaw={list(yaw_candidates)}, scale_range={scale_range}, "
          f"samples={n_samples}, metric={'chamfer' if use_chamfer else 'hausdorff'}")

    for yaw in yaw_candidates:
        a = np.deg2rad(float(yaw))
        R = np.array([[np.cos(a), -np.sin(a), 0.0],
                      [np.sin(a), np.cos(a), 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        pred_rot = pred_pts @ R.T

        def scale_objective(scale):
            s = float(scale)
            if s <= 1e-8:
                return float('inf')
            return _compute_pointset_distance(pred_rot * s, ref_pts, use_chamfer=use_chamfer)

        scale_min, scale_max = float(scale_range[0]), float(scale_range[1])
        try:
            from scipy.optimize import minimize_scalar
            result = minimize_scalar(scale_objective, bounds=(scale_min, scale_max), method='bounded')
            cur_scale = float(result.x)
            cur_dist = float(result.fun)
        except Exception:
            # Fallback without scipy: coarse-to-fine grid search
            grid = np.linspace(scale_min, scale_max, 40)
            values = np.array([scale_objective(s) for s in grid], dtype=np.float64)
            best_idx = int(np.argmin(values))
            cur_scale = float(grid[best_idx])
            cur_dist = float(values[best_idx])

        print(f"[root_yaw_scale] yaw={yaw}°, scale={cur_scale:.4f}, distance={cur_dist:.6f}")
        if cur_dist < best_distance:
            best_distance = cur_dist
            best_yaw = float(yaw)
            best_scale = cur_scale

    print(f"[root_yaw_scale] best for {object_name}: yaw={best_yaw}°, scale={best_scale:.6f}, "
          f"distance={best_distance:.6f}")
    return {
        'best_yaw_degrees': best_yaw,
        'best_scale_factor': best_scale,
        'best_distance': best_distance,
    }


def apply_rotation_matrix_to_gaussian(gaussian_model, R):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz
    center = xyz_world.mean(dim=0, keepdim=True)
    R_torch = torch.tensor(R, dtype=xyz_world.dtype, device=xyz_world.device)
    xyz_rot = (xyz_world - center) @ R_torch.T + center
    g._xyz = (xyz_rot - g.aabb[None, :3]) / g.aabb[None, 3:]
    return g


def _resolve_alignment_for_render(
    outputs,
    object_name,
    render_align_mode='json',
    alignment_params_dir='',
    alignment_suffix='_converted_points',
    prealign_root='',
    prealign_variant='none-p60deg-c_right_2',
    discrete_align_points=1024,
    root_align_samples=4096,
    root_align_scale_range=(0.1, 5.0),
    root_align_use_chamfer=False,
    json_local_yaw_candidates=(0, 90, 180, 270),
    json_local_scale_ratio_range=(0.8, 1.25),
    json_local_n_samples=4096,
    json_local_use_chamfer=False,
):
    alignment_params = None
    prealign_rotation = None

    if render_align_mode == 'json':
        if alignment_params_dir and object_name:
            alignment_filename = _build_alignment_filename(object_name, alignment_suffix)
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)
    elif render_align_mode == 'json_xyz':
        if alignment_params_dir and object_name:
            alignment_filename = _build_alignment_filename(object_name, alignment_suffix)
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)
        prealign_rotation = _find_best_discrete_rotation(
            outputs=outputs,
            object_name=object_name,
            prealign_root=prealign_root,
            prealign_variant=prealign_variant,
            n_points=discrete_align_points
        )
    elif render_align_mode == 'root_yaw_scale':
        alignment_params = _find_best_yaw_scale_alignment(
            outputs=outputs,
            object_name=object_name,
            prealign_root=prealign_root,
            prealign_variant=prealign_variant,
            yaw_candidates=(0, 90, 180, 270),
            scale_range=root_align_scale_range,
            n_samples=root_align_samples,
            use_chamfer=root_align_use_chamfer,
        )
    elif render_align_mode == 'json_local_opt':
        if alignment_params_dir and object_name:
            alignment_filename = _build_alignment_filename(object_name, alignment_suffix)
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)

        if prealign_root and object_name and alignment_params is not None:
            ref_mesh_path = _build_ref_mesh_path(prealign_root, object_name, prealign_variant)
            if not os.path.exists(ref_mesh_path):
                print(f"[json_local_opt] reference mesh not found: {ref_mesh_path}")
            else:
                try:
                    pred_mesh = _mesh_result_to_trimesh(outputs['mesh'][0])
                    ref_mesh = trimesh.load(ref_mesh_path, force='mesh', process=False)
                    refined = refine_alignment_params_locally(
                        pred_mesh=pred_mesh,
                        gt_mesh=ref_mesh,
                        init_yaw_degrees=alignment_params.get('best_yaw_degrees', 0.0),
                        init_scale_factor=alignment_params.get('best_scale_factor', 0.6),
                        yaw_candidates=json_local_yaw_candidates,
                        scale_ratio_range=json_local_scale_ratio_range,
                        n_samples=json_local_n_samples,
                        use_chamfer=json_local_use_chamfer,
                    )
                    if refined is not None:
                        print(
                            f"[json_local_opt] refined: base_yaw={alignment_params.get('best_yaw_degrees', 0.0):.3f}°, "
                            f"delta_yaw={refined['best_yaw_delta_degrees']:.3f}°, "
                            f"yaw={refined['best_yaw_degrees']:.3f}°, "
                            f"base_scale={alignment_params.get('best_scale_factor', 0.6):.6f}, "
                            f"scale_ratio={refined['best_scale_ratio']:.6f}, "
                            f"scale={refined['best_scale_factor']:.6f}, "
                            f"distance={refined['best_distance']:.6f}"
                        )
                        alignment_params = {
                            'best_scale_factor': refined['best_scale_factor'],
                            'best_yaw_degrees': refined['best_yaw_degrees'],
                        }
                except Exception as e:
                    print(f"[json_local_opt] local refinement failed for {object_name}: {e}")
    else:
        print(f"[render] unknown render_align_mode={render_align_mode}, fallback to json")
        if alignment_params_dir and object_name:
            alignment_filename = _build_alignment_filename(object_name, alignment_suffix)
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)

    return alignment_params, prealign_rotation


def load_alignment_params(alignment_params_path):
    """alignment"""
    if not alignment_params_path or not os.path.exists(alignment_params_path):
        return None

    try:
        with open(alignment_params_path, 'r') as f:
            params = json.load(f)

        alignment_transform = params.get('alignment_transform', {})
        best_scale = alignment_transform.get('best_scale_factor', 1.0)
        best_yaw_degrees = alignment_transform.get('best_yaw_degrees', 0.0)

        print(f"✅ Loaded alignment params from {alignment_params_path}")
        print(f"   Best scale: {best_scale:.6f}")
        print(f"   Best yaw: {best_yaw_degrees}°")

        return {
            'best_scale_factor': best_scale,
            'best_yaw_degrees': best_yaw_degrees
        }
    except Exception as e:
        print(f"❌ Failed to load alignment params: {e}")
        return None


def _build_alignment_filename(object_name, alignment_suffix):
    suffix = alignment_suffix or ''
    if suffix.endswith('.json'):
        return f"{object_name}{suffix}"
    return f"{object_name}{suffix}.json"


def load_camera_data_from_path(image_path):
    """
    camera_data

    Args:
        image_path: , "gso_masked/3D_Dollhouse_Refrigerator/elev67_azim229_occluded.png"

    Returns:
        camera_data: 
    """
    # 
    # :gso_masked/3D_Dollhouse_Refrigerator/elev67_azim229_occluded.png -> gso_masked/3D_Dollhouse_Refrigerator
    object_dir = os.path.dirname(image_path)
    obj_name_for_dir = object_dir.split("/")[-1]
    render_root = os.environ.get(
        'CONTACTGEN3D_GSO_RENDER_ROOT',
        os.path.abspath(os.path.join(os.getcwd(), '../../demo/gso/rendered4_random_mask_50_test')),
    )
    object_dir = os.path.join(render_root, obj_name_for_dir)

    # json
    intrinsics_path = os.path.join(object_dir, 'intrinsics.json')
    metadata_path = os.path.join(object_dir, 'metadata.json')

    print(f"Loading camera data from:")
    print(f"  Intrinsics: {intrinsics_path}")
    print(f"  Metadata: {metadata_path}")

    # 
    if not os.path.exists(intrinsics_path):
        raise FileNotFoundError(f"Intrinsics file not found: {intrinsics_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    # intrinsics.json
    try:
        with open(intrinsics_path, 'r') as f:
            intrinsics_data = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading intrinsics.json: {e}")

    # metadata.json
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading metadata.json: {e}")

    # 
    camera_data = {
        'fx': intrinsics_data['fx'],
        'fy': intrinsics_data['fy'],
        'cx': intrinsics_data['cx'],
        'cy': intrinsics_data['cy'],
        'width': intrinsics_data['width'],
        'height': intrinsics_data['height'],
        'object_name': metadata['object_name'],
        'views': metadata['views']
    }

    print(f"✅ Loaded camera data for {camera_data['object_name']} with {len(camera_data['views'])} views")
    return camera_data


def camera_data_to_yaw_pitch_r_fov(camera_data, alignment_params=None):
    """camera_datayaw, pitch, r, fov,alignment"""
    results = []

    # alignment
    yaw_offset_degrees = 0.0
    if alignment_params:
        yaw_offset_degrees = alignment_params.get('best_yaw_degrees', 0.0)
        print(f"Applying yaw offset: {yaw_offset_degrees}°")

    # 
    yaw_offset_rad = np.deg2rad(yaw_offset_degrees)

    for view in camera_data['views']:
        # w2c
        w2c_matrix = np.array(view['w2c'])
        c2w_matrix = np.linalg.inv(w2c_matrix)
        camera_pos = c2w_matrix[:3, 3]

        # 
        r = np.linalg.norm(camera_pos)

        # yaw () - alignmentyaw
        yaw = np.arctan2(camera_pos[0], camera_pos[1]) - yaw_offset_rad

        # pitch ()
        pitch = np.arcsin(camera_pos[2] / r)

        # FOV
        fx = camera_data['fx']
        width = camera_data['width']
        fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi  # 

        results.append({
            'yaw': yaw,
            'pitch': pitch,
            'r': r,
            'fov': fov,
            'file_path': view['file_path']
        })

    return results


def render_and_save_all_views(outputs, camera_data, output_dir, apply_normalization=True, alignment_params=None,
                              prealign_rotation=None):
    """
     - render_inputview
    """
    # 
    os.makedirs(output_dir, exist_ok=True)

    # 
    gaussian_model = outputs['gaussian'][0]

    #  scale/yaw XYZ
    if prealign_rotation is not None:
        gaussian_model = apply_rotation_matrix_to_gaussian(gaussian_model, prealign_rotation['R'])

    # normalization,alignmentscale
    if apply_normalization:
        target_scale = 0.6  # 
        if alignment_params and 'best_scale_factor' in alignment_params:
            target_scale = alignment_params['best_scale_factor']
            print(f"Using alignment scale: {target_scale:.6f}")

        gaussian_model = normalize_gaussian_model(gaussian_model, target_scale=target_scale)
        print(f"Applied normalization to Gaussian model")

    # camera_datayaw, pitch, r, fov,alignment_params
    camera_params = camera_data_to_yaw_pitch_r_fov(camera_data, alignment_params)

    saved_files = []

    print(f"Starting to render {len(camera_params)} views...")

    # ,render_inputview
    for i, params in enumerate(camera_params):
        print(f"Rendering view {i + 1}/{len(camera_params)}: {params['file_path']}")

        # render_given_perspective - render_inputview!
        render_result = render_utils.render_given_perspective(
            gaussian_model,
            [params['yaw']],  # yaw
            [params['pitch']],  # pitch
            [params['r']],  # 
            [params['fov']],  # fov
            bg_color=(0.8, 0.8, 0.8)  # 
        )

        if 'color' not in render_result or len(render_result['color']) == 0:
            print(f"❌ No color result for view {i}")
            continue

        rendered_image = render_result['color'][0]  # 

        # 
        original_filename = params['file_path']
        if original_filename.endswith('.png'):
            base_name = original_filename[:-4]
        else:
            base_name = original_filename

        save_filename = f"{base_name}_rendered.png"
        save_path = os.path.join(output_dir, save_filename)

        # 
        imageio.imwrite(save_path, rendered_image)
        saved_files.append(save_path)

        print(f"✅ Saved: {save_filename}")

    print(f"All views rendered and saved to: {output_dir}")
    return saved_files


def render_inputview_all_and_save_from_path(outputs, image_path, output_dir, apply_normalization=True,
                                            alignment_params_dir='', alignment_suffix='_converted_points',
                                            prealign_root='', prealign_variant='none-p60deg-c_right_2',
                                            obj_name=None, render_align_mode='json',
                                            discrete_align_points=1024, root_align_samples=4096,
                                            root_align_scale_min=0.1, root_align_scale_max=5.0,
                                            root_align_use_chamfer=False,
                                            json_local_scale_ratio_min=0.8, json_local_scale_ratio_max=1.25,
                                            json_local_n_samples=4096, json_local_use_chamfer=False):
    """
    ,alignment

    Args:
        outputs: 
        image_path: , "gso_masked/3D_Dollhouse_Refrigerator/elev67_azim229_occluded.png"
        output_dir: 
        apply_normalization: 
        alignment_params_dir: alignment
        alignment_suffix: alignment

    Returns:
        
    """
    # 
    try:
        camera_data = load_camera_data_from_path(image_path)
    except Exception as e:
        print(f"❌ Failed to load camera data: {e}")
        return []

    object_name = obj_name or camera_data.get('object_name', '')
    alignment_params, prealign_rotation = _resolve_alignment_for_render(
        outputs=outputs,
        object_name=object_name,
        render_align_mode=render_align_mode,
        alignment_params_dir=alignment_params_dir,
        alignment_suffix=alignment_suffix,
        prealign_root=prealign_root,
        prealign_variant=prealign_variant,
        discrete_align_points=discrete_align_points,
        root_align_samples=root_align_samples,
        root_align_scale_range=(root_align_scale_min, root_align_scale_max),
        root_align_use_chamfer=root_align_use_chamfer,
        json_local_yaw_candidates=(0, 90, 180, 270),
        json_local_scale_ratio_range=(json_local_scale_ratio_min, json_local_scale_ratio_max),
        json_local_n_samples=json_local_n_samples,
        json_local_use_chamfer=json_local_use_chamfer,
    )

    # 
    return render_and_save_all_views(
        outputs=outputs,
        camera_data=camera_data,
        output_dir=output_dir,
        apply_normalization=apply_normalization,
        alignment_params=alignment_params,
        prealign_rotation=prealign_rotation
    )


def apply_yaw_to_gaussian(gaussian_model, yaw_deg):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz  # (N,3) world
    center = xyz_world.mean(dim=0, keepdim=True)

    a = np.deg2rad(float(yaw_deg))
    R = torch.tensor([[np.cos(a), -np.sin(a), 0.0],
                      [np.sin(a), np.cos(a), 0.0],
                      [0.0, 0.0, 1.0]], dtype=xyz_world.dtype, device=xyz_world.device)

    xyz_rot = (xyz_world - center) @ R.T + center  #  Z 
    # ( _xyz  aabb )
    g._xyz = (xyz_rot - g.aabb[None, :3]) / g.aabb[None, 3:]
    return g


def render_inputview_all_and_save(outputs, camera_data, output_dir, apply_normalization=True):
    """
    , ()
    """
    return render_and_save_all_views(
        outputs=outputs,
        camera_data=camera_data,
        output_dir=output_dir,
        apply_normalization=apply_normalization
    )


def render_video_360_from_first_view(outputs, image_path, output_dir, apply_normalization=True, alignment_params_dir='',
                                     alignment_suffix='_converted_points', num_frames=360, obj_name=None,
                                     prealign_root='', prealign_variant='none-p60deg-c_right_2',
                                     render_align_mode='json', discrete_align_points=1024,
                                     root_align_samples=4096, root_align_scale_min=0.1, root_align_scale_max=5.0,
                                     root_align_use_chamfer=False,
                                     json_local_scale_ratio_min=0.8, json_local_scale_ratio_max=1.25,
                                     json_local_n_samples=4096, json_local_use_chamfer=False):
    """
    JSON,360
    """
    # 
    os.makedirs(output_dir, exist_ok=True)

    # 
    try:
        camera_data = load_camera_data_from_path(image_path)
    except Exception as e:
        print(f"❌ Failed to load camera data: {e}")
        return []

    # ()
    views = camera_data['views']
    if not views:
        print("❌ No views found in camera data")
        return []

    first_view, ref_elev_deg, ref_az_deg = _pick_first_by_min_elev_then_azimuth(views)
    print(f"Using reference view (min elevation, then min azimuth): "
          f"elev={ref_elev_deg:.2f}°, az={ref_az_deg:.2f}°, file={first_view.get('file_path', '<unknown>')}")

    object_name = obj_name or camera_data.get('object_name', '')
    alignment_params, prealign_rotation = _resolve_alignment_for_render(
        outputs=outputs,
        object_name=object_name,
        render_align_mode=render_align_mode,
        alignment_params_dir=alignment_params_dir,
        alignment_suffix=alignment_suffix,
        prealign_root=prealign_root,
        prealign_variant=prealign_variant,
        discrete_align_points=discrete_align_points,
        root_align_samples=root_align_samples,
        root_align_scale_range=(root_align_scale_min, root_align_scale_max),
        root_align_use_chamfer=root_align_use_chamfer,
        json_local_yaw_candidates=(0, 90, 180, 270),
        json_local_scale_ratio_range=(json_local_scale_ratio_min, json_local_scale_ratio_max),
        json_local_n_samples=json_local_n_samples,
        json_local_use_chamfer=json_local_use_chamfer,
    )

    # 
    gaussian_model = outputs['gaussian'][0]

    #  scale/yaw XYZ
    if prealign_rotation is not None:
        gaussian_model = apply_rotation_matrix_to_gaussian(gaussian_model, prealign_rotation['R'])

    # normalization
    if apply_normalization:
        target_scale = 0.6
        if alignment_params and 'best_scale_factor' in alignment_params:
            target_scale = alignment_params['best_scale_factor']
            print(f"Using alignment scale: {target_scale:.6f}")

        gaussian_model = normalize_gaussian_model(gaussian_model, target_scale=target_scale)
        print(f"Applied normalization to Gaussian model")

    # 2) yaw: alignment  best_yaw_degrees ()
    if alignment_params and 'best_yaw_degrees' in alignment_params:
        gaussian_model = apply_yaw_to_gaussian(gaussian_model, alignment_params['best_yaw_degrees'])

    # 
    w2c_matrix = np.array(first_view['w2c'])
    c2w_matrix = np.linalg.inv(w2c_matrix)
    camera_pos = c2w_matrix[:3, 3]

    # 
    r = np.linalg.norm(camera_pos)
    fx = camera_data['fx']
    width = camera_data['width']
    fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi

    # yawpitch
    yaw_offset_rad = 0.0
    if alignment_params:
        yaw_offset_degrees = alignment_params.get('best_yaw_degrees', 0.0)
        yaw_offset_rad = np.deg2rad(yaw_offset_degrees)
        print(f"Applying yaw offset: {yaw_offset_degrees}°")

    # (alignment)
    first_yaw = np.arctan2(camera_pos[0], camera_pos[1])
    first_pitch = np.arcsin(camera_pos[2] / r)

    print(f"First view actual parameters - yaw: {first_yaw:.3f}, pitch: {first_pitch:.3f}, r: {r:.3f}, fov: {fov:.1f}°")

    # 360,
    import torch

    # 🔥 :yaw()
    yaw_range = torch.linspace(0, 2 * 3.1415, num_frames)
    # yaws = first_yaw + yaw_range  # ,

    if obj_name == "Digital_Camo_Double_Decker_Lunch_Bag":
        first_yaw = first_yaw + 3.1415 / 2
    if obj_name == "Reebok_ALLYLYNN":
        first_yaw = first_yaw - 3.1415 / 2
    if obj_name == "INTERNATIONAL_PAPER_Willamette_4_Brown_Bag_500Count":
        first_yaw = first_yaw + 3.1415 / 2

    # ,:
    yaws = first_yaw - yaw_range  # 

    # pitch,
    pitch_variation = 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    pitch = first_pitch + pitch_variation

    # 
    yaws = yaws.tolist()
    pitch = pitch.tolist()

    saved_files = []

    print(f"Starting to render {num_frames} frames for 360° video...")
    print(f"Frame 0 should match first view: yaw={yaws[0]:.3f}, pitch={pitch[0]:.3f}")

    # 
    for i in range(num_frames):
        if i % 50 == 0:
            print(f"Rendering frame {i + 1}/{num_frames}...")

        render_result = render_utils.render_given_perspective(
            gaussian_model,
            [yaws[i]],
            [pitch[i]],
            [r],
            [fov],
            bg_color=(0.8, 0.8, 0.8)
        )

        if 'color' not in render_result or len(render_result['color']) == 0:
            print(f"❌ No color result for frame {i}")
            continue

        rendered_image = render_result['color'][0]

        save_filename = f"frame_{i:03d}.png"
        save_path = os.path.join(output_dir, save_filename)

        imageio.imwrite(save_path, rendered_image)
        saved_files.append(save_path)

    print(f"✅ All {len(saved_files)} frames rendered and saved to: {output_dir}")
    return saved_files
