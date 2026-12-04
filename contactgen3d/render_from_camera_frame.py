import os
import imageio
import torch
import numpy as np
import copy
import json
import itertools
from amodal3r.utils import render_utils, postprocessing_utils, main_utils
import trimesh

try:
    from scipy.optimize import minimize_scalar
    from scipy.spatial import cKDTree
    _SCIPY_AVAILABLE = True
except Exception:
    minimize_scalar = None
    cKDTree = None
    _SCIPY_AVAILABLE = False


def _normalize_angle_deg(a):
    # Normalize angle to [0, 360).
    a = float(a) % 360.0
    return a if a >= 0.0 else a + 360.0


def _compute_elev_az_from_w2c(view):
    """
    Recover camera position from w2c, then compute elevation and azimuth in degrees.
    Convention:
      elevation = asin(z/r) ∈ [-90, 90]
      azimuth   = atan2(y, x) ∈ [-180, 180], normalized to [0, 360)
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
    Pick the view with the smallest elevation, then smallest azimuth.
    Prefer metadata elevation/azimuth fields and fall back to w2c when needed.
    """
    scored = []
    for v in views:
        if ('elevation' in v) and ('azimuth' in v):
            elev = float(v['elevation'])
            az = _normalize_angle_deg(float(v['azimuth']))
        else:
            elev, az = _compute_elev_az_from_w2c(v)
        scored.append((elev, az, v))
    # Sort by elevation, then azimuth.
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2], scored[0][0], scored[0][1]  # view, elev, az


def _sort_views_by_elev_then_azimuth(views):
    scored = []
    for v in views:
        if ('elevation' in v) and ('azimuth' in v):
            elev = float(v['elevation'])
            az = _normalize_angle_deg(float(v['azimuth']))
        else:
            elev, az = _compute_elev_az_from_w2c(v)
        scored.append((elev, az, v))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored]


def normalize_gaussian_model(gaussian_model, target_scale=0.6):
    """Apply normalized scaling to a Gaussian model."""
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


def _rotation_matrix_xyz_degrees(rx_deg, ry_deg, rz_deg):
    rx = np.deg2rad(float(rx_deg))
    ry = np.deg2rad(float(ry_deg))
    rz = np.deg2rad(float(rz_deg))

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0],
                     [0.0, cx, -sx],
                     [0.0, sx, cx]], dtype=np.float32)
    ry_m = np.array([[cy, 0.0, sy],
                     [0.0, 1.0, 0.0],
                     [-sy, 0.0, cy]], dtype=np.float32)
    rz_m = np.array([[cz, -sz, 0.0],
                     [sz, cz, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz_m @ ry_m @ rx_m


def apply_euler_xyz_to_gaussian(gaussian_model, rx_deg=0.0, ry_deg=0.0, rz_deg=0.0):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz
    center = xyz_world.mean(dim=0, keepdim=True)

    rot = _rotation_matrix_xyz_degrees(rx_deg, ry_deg, rz_deg)
    rot_t = torch.tensor(rot, dtype=xyz_world.dtype, device=xyz_world.device)

    xyz_rot = (xyz_world - center) @ rot_t.T + center
    g._xyz = (xyz_rot - g.aabb[None, :3]) / g.aabb[None, 3:]
    return g


def scale_gaussian_model(gaussian_model, scale_factor=1.0):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz
    center = xyz_world.mean(dim=0, keepdim=True)
    scaled_world = (xyz_world - center) * float(scale_factor) + center
    g._xyz = (scaled_world - g.aabb[None, :3]) / g.aabb[None, 3:]

    if hasattr(g, '_scaling') and g._scaling is not None:
        g._scaling = g._scaling + np.log(max(float(scale_factor), 1e-8))
    return g


def _sample_and_normalize_vertices(vertices, max_points=1500):
    if vertices is None or len(vertices) == 0:
        return None
    verts = np.asarray(vertices, dtype=np.float32)
    center = verts.mean(axis=0, keepdims=True)
    verts = verts - center
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    scale = float(np.max(bbox_max - bbox_min))
    scale = max(scale, 1e-8)
    verts = verts / scale

    n = verts.shape[0]
    if n > max_points:
        idx = np.random.choice(n, size=max_points, replace=False)
        verts = verts[idx]
    return verts


def _extract_vertices_from_pred_mesh(pred_mesh):
    if pred_mesh is None or not hasattr(pred_mesh, 'vertices'):
        return None
    vertices = pred_mesh.vertices
    if hasattr(vertices, 'detach'):
        vertices = vertices.detach().cpu().numpy()
    elif hasattr(vertices, 'cpu'):
        vertices = vertices.cpu().numpy()
    return np.asarray(vertices, dtype=np.float32)


def _resolve_reference_mesh_path(camera_data, reference_mesh_root, reference_mesh_relpath):
    if not reference_mesh_root:
        return None
    object_name = camera_data.get('object_name', '')
    if not object_name:
        return None

    candidates = [
        os.path.join(reference_mesh_root, "outputs", object_name, reference_mesh_relpath),
        os.path.join(reference_mesh_root, object_name, reference_mesh_relpath),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    print(f"⚠️ Reference mesh not found for {object_name}. Tried: {candidates}")
    return None


def _find_best_discrete_axis_rotation(pred_points, ref_points, axis_rotation_candidates):
    if pred_points is None or ref_points is None:
        return None

    pred_t = torch.from_numpy(pred_points).float()
    ref_t = torch.from_numpy(ref_points).float()
    best = None

    for rx_deg, ry_deg, rz_deg in itertools.product(axis_rotation_candidates, repeat=3):
        rot = torch.tensor(
            _rotation_matrix_xyz_degrees(rx_deg, ry_deg, rz_deg),
            dtype=pred_t.dtype
        )
        pred_rot = pred_t @ rot.T
        dmat = torch.cdist(pred_rot[None, ...], ref_t[None, ...]).squeeze(0)
        d1 = dmat.min(dim=1).values.mean()
        d2 = dmat.min(dim=0).values.mean()
        score = float((d1 + d2) * 0.5)

        if best is None or score < best['score']:
            best = {'rx': rx_deg, 'ry': ry_deg, 'rz': rz_deg, 'score': score}
    return best


def apply_discrete_axis_alignment(
    gaussian_model,
    pred_mesh,
    camera_data,
    reference_mesh_root='',
    reference_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
    axis_rotation_candidates=(0, 90, 180, 270),
    axis_alignment_max_points=1500,
):
    ref_mesh_path = _resolve_reference_mesh_path(camera_data, reference_mesh_root, reference_mesh_relpath)
    if not ref_mesh_path:
        return gaussian_model, None

    try:
        ref_mesh = trimesh.load(ref_mesh_path, force='mesh', process=False)
    except Exception as e:
        print(f"⚠️ Failed to load reference mesh: {ref_mesh_path}, error: {e}")
        return gaussian_model, None

    pred_vertices = _extract_vertices_from_pred_mesh(pred_mesh)
    ref_vertices = np.asarray(ref_mesh.vertices, dtype=np.float32) if hasattr(ref_mesh, 'vertices') else None
    pred_points = _sample_and_normalize_vertices(pred_vertices, max_points=axis_alignment_max_points)
    ref_points = _sample_and_normalize_vertices(ref_vertices, max_points=axis_alignment_max_points)

    best = _find_best_discrete_axis_rotation(pred_points, ref_points, axis_rotation_candidates)
    if best is None:
        return gaussian_model, None

    print(
        f"✅ Discrete axis alignment: rx={best['rx']}°, ry={best['ry']}°, rz={best['rz']}°, "
        f"score={best['score']:.6f}"
    )
    aligned_gaussian = apply_euler_xyz_to_gaussian(
        gaussian_model, rx_deg=best['rx'], ry_deg=best['ry'], rz_deg=best['rz']
    )
    return aligned_gaussian, best


def _mesh_result_to_trimesh(mesh_result):
    if mesh_result is None:
        return None
    if isinstance(mesh_result, trimesh.Trimesh):
        return mesh_result.copy()
    if not hasattr(mesh_result, 'vertices') or not hasattr(mesh_result, 'faces'):
        return None

    vertices = mesh_result.vertices
    faces = mesh_result.faces
    if hasattr(vertices, 'detach'):
        vertices = vertices.detach().cpu().numpy()
    elif hasattr(vertices, 'cpu'):
        vertices = vertices.cpu().numpy()
    if hasattr(faces, 'detach'):
        faces = faces.detach().cpu().numpy()
    elif hasattr(faces, 'cpu'):
        faces = faces.cpu().numpy()
    return trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)


def discrete_yaw_rotation_matrix(yaw_degrees):
    yaw = np.deg2rad(float(yaw_degrees))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)


def apply_transform(mesh, rotation=None, scale=1.0):
    if rotation is None:
        rotation = np.eye(3, dtype=np.float32)
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float32)
    center = verts.mean(axis=0, keepdims=True)
    verts = (verts - center) @ rotation.T
    verts = verts * float(scale) + center
    out.vertices = verts
    return out


def normalize_mesh_to_target_scale(mesh, target_scale=0.6):
    if mesh is None:
        return None
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float32)
    if len(verts) == 0:
        return out

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_size = bbox_max - bbox_min
    bbox_mean = (bbox_max + bbox_min) * 0.5
    scale_factor = float(target_scale) / max(float(np.max(bbox_size)), 1e-8)
    out.vertices = (verts - bbox_mean[None, :]) * scale_factor
    return out


def _sample_mesh_points(mesh, n_samples=5000):
    n_samples = int(max(128, n_samples))
    if mesh is None:
        return None

    try:
        pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
        return np.asarray(pts, dtype=np.float32)
    except Exception:
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) == 0:
            return None
        idx = np.random.choice(len(verts), size=min(n_samples, len(verts)), replace=False)
        return verts[idx]


def compute_mesh_distance(mesh_a, mesh_b, n_samples=5000, use_chamfer=False):
    pts_a = _sample_mesh_points(mesh_a, n_samples=n_samples)
    pts_b = _sample_mesh_points(mesh_b, n_samples=n_samples)
    if pts_a is None or pts_b is None:
        return float('inf')

    if _SCIPY_AVAILABLE:
        tree_a = cKDTree(pts_a)
        tree_b = cKDTree(pts_b)
        d_ab, _ = tree_b.query(pts_a, k=1)
        d_ba, _ = tree_a.query(pts_b, k=1)
    else:
        a_t = torch.from_numpy(pts_a).float()
        b_t = torch.from_numpy(pts_b).float()
        dmat = torch.cdist(a_t[None, ...], b_t[None, ...]).squeeze(0)
        d_ab = dmat.min(dim=1).values.cpu().numpy()
        d_ba = dmat.min(dim=0).values.cpu().numpy()

    if use_chamfer:
        return float(0.5 * (d_ab.mean() + d_ba.mean()))
    return float(max(d_ab.max(), d_ba.max()))


def find_optimal_alignment(pred_mesh, gt_mesh, yaw_candidates=(0, 90, 180, 270),
                           scale_range=(0.1, 5.0), n_samples=5000, use_chamfer=False):
    best_distance = float('inf')
    best_yaw = 0.0
    best_scale = 1.0
    best_aligned_mesh = None

    for yaw in yaw_candidates:
        rotation_matrix = discrete_yaw_rotation_matrix(yaw)
        rotated_mesh = apply_transform(pred_mesh, rotation=rotation_matrix, scale=1.0)

        def scale_objective(scale):
            scaled_mesh = apply_transform(rotated_mesh, rotation=None, scale=scale)
            return compute_mesh_distance(scaled_mesh, gt_mesh, n_samples=n_samples, use_chamfer=use_chamfer)

        if _SCIPY_AVAILABLE and minimize_scalar is not None:
            result = minimize_scalar(scale_objective, bounds=scale_range, method='bounded')
            optimal_scale = float(result.x)
            optimal_distance = float(result.fun)
        else:
            scales = np.linspace(float(scale_range[0]), float(scale_range[1]), 30)
            vals = [scale_objective(s) for s in scales]
            best_idx = int(np.argmin(vals))
            optimal_scale = float(scales[best_idx])
            optimal_distance = float(vals[best_idx])

        if optimal_distance < best_distance:
            best_distance = optimal_distance
            best_yaw = float(yaw)
            best_scale = optimal_scale
            best_aligned_mesh = apply_transform(rotated_mesh, rotation=None, scale=optimal_scale)

    return {
        'best_yaw': best_yaw,
        'best_scale': best_scale,
        'best_distance': best_distance,
        'aligned_mesh': best_aligned_mesh,
    }


def refine_alignment_params_locally(pred_mesh, gt_mesh, init_yaw_degrees=0.0, init_scale_factor=0.6,
                                    yaw_candidates=(0.0, 90.0, 180.0, 270.0),
                                    scale_ratio_range=(0.85, 1.15), n_samples=5000,
                                    use_chamfer=False):
    if pred_mesh is None or gt_mesh is None:
        return None

    init_yaw = float(init_yaw_degrees)
    init_scale = max(float(init_scale_factor), 1e-8)
    ratio_min = max(float(scale_ratio_range[0]), 1e-8)
    ratio_max = max(float(scale_ratio_range[1]), ratio_min + 1e-8)

    yaw_candidates = [float(yaw) for yaw in yaw_candidates]
    if not yaw_candidates:
        yaw_candidates = [0.0]

    base_mesh = normalize_mesh_to_target_scale(pred_mesh, target_scale=init_scale)
    base_mesh = apply_transform(base_mesh, rotation=discrete_yaw_rotation_matrix(init_yaw), scale=1.0)

    best = None

    for yaw_delta in yaw_candidates:
        rotation_matrix = discrete_yaw_rotation_matrix(float(yaw_delta))
        rotated_mesh = apply_transform(base_mesh, rotation=rotation_matrix, scale=1.0)

        def scale_objective(scale_ratio):
            scaled_mesh = apply_transform(rotated_mesh, rotation=None, scale=float(scale_ratio))
            return compute_mesh_distance(scaled_mesh, gt_mesh, n_samples=n_samples, use_chamfer=use_chamfer)

        if _SCIPY_AVAILABLE and minimize_scalar is not None:
            result = minimize_scalar(scale_objective, bounds=(ratio_min, ratio_max), method='bounded')
            best_ratio = float(result.x)
            best_distance = float(result.fun)
        else:
            scale_grid = np.linspace(ratio_min, ratio_max, 30)
            distances = [scale_objective(s) for s in scale_grid]
            best_idx = int(np.argmin(distances))
            best_ratio = float(scale_grid[best_idx])
            best_distance = float(distances[best_idx])

        if best is None or best_distance < best['best_distance']:
            final_scale = init_scale * best_ratio
            final_yaw = _normalize_angle_deg(init_yaw + yaw_delta)
            aligned_mesh = apply_transform(rotated_mesh, rotation=None, scale=best_ratio)
            best = {
                'best_yaw_degrees': final_yaw,
                'best_scale_factor': final_scale,
                'best_scale_ratio': best_ratio,
                'best_yaw_delta_degrees': float(yaw_delta),
                'best_distance': best_distance,
                'aligned_mesh': aligned_mesh,
            }

    return best


def _resolve_prealign_mesh_path(camera_data, prealign_root, prealign_relpath):
    if not prealign_root:
        return None
    object_name = camera_data.get('object_name', '')
    if not object_name:
        return None
    candidates = [
        os.path.join(prealign_root, "outputs", object_name, prealign_relpath),
        os.path.join(prealign_root, object_name, prealign_relpath),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    print(f"⚠️ Prealign mesh not found for {object_name}. Tried: {candidates}")
    return None


def load_alignment_params(alignment_params_path):
    """Load alignment parameters from a JSON file."""
    if not alignment_params_path or not os.path.exists(alignment_params_path):
        return None

    try:
        with open(alignment_params_path, 'r') as f:
            params = json.load(f)

        best_scale = None
        best_yaw_degrees = None

        if isinstance(params, dict):
            if 'best_scale_factor' in params:
                best_scale = params['best_scale_factor']
            if 'best_yaw_degrees' in params:
                best_yaw_degrees = params['best_yaw_degrees']

            if (best_scale is None or best_yaw_degrees is None) and 'alignment_transform' in params:
                alignment_transform = params.get('alignment_transform', {})
                if isinstance(alignment_transform, dict):
                    if best_scale is None:
                        best_scale = alignment_transform.get('best_scale_factor', best_scale)
                    if best_yaw_degrees is None:
                        best_yaw_degrees = alignment_transform.get('best_yaw_degrees', best_yaw_degrees)

        if best_scale is None:
            best_scale = 1.0
        if best_yaw_degrees is None:
            best_yaw_degrees = 0.0

        print(f"✅ Loaded alignment params from {alignment_params_path}")
        print(f"   Best scale: {best_scale:.6f}")
        print(f"   Best yaw: {best_yaw_degrees}°")

        return {
            'best_scale_factor': best_scale,
            'best_yaw_degrees': best_yaw_degrees,
            '_raw': params,
        }
    except Exception as e:
        print(f"❌ Failed to load alignment params: {e}")
        return None


def load_mesh_any(path):
    if not path or not os.path.exists(path):
        return None
    try:
        mesh = trimesh.load(path, force='mesh', process=False)
        if isinstance(mesh, trimesh.Scene):
            if len(mesh.geometry) == 0:
                return None
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        return mesh
    except Exception as e:
        print(f"❌ Failed to load mesh: {path}, error: {e}")
        return None


def apply_origin_transform_to_gaussian(gaussian_model, rotation=None, scale=1.0, translation=None):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz

    if rotation is None:
        rotation = np.eye(3, dtype=np.float32)
    rot_t = torch.tensor(rotation, dtype=xyz_world.dtype, device=xyz_world.device)

    xyz_transformed = xyz_world @ rot_t.T
    xyz_transformed = xyz_transformed * float(scale)

    if translation is not None:
        trans_t = torch.tensor(translation, dtype=xyz_world.dtype, device=xyz_world.device)
        xyz_transformed = xyz_transformed + trans_t[None, :]

    g._xyz = (xyz_transformed - g.aabb[None, :3]) / g.aabb[None, 3:]

    if hasattr(g, '_scaling') and g._scaling is not None:
        g._scaling = g._scaling + np.log(max(float(scale), 1e-8))
    return g


def apply_eval_json_alignment_to_mesh(mesh, alignment_params):
    if mesh is None:
        return None
    yaw_deg = float(alignment_params.get('best_yaw_degrees', 0.0))
    scale_factor = float(alignment_params.get('best_scale_factor', 1.0))
    rotation = discrete_yaw_rotation_matrix(yaw_deg)
    out = mesh.copy()
    out.vertices = out.vertices @ rotation.T
    out.vertices = out.vertices * scale_factor
    return out


def apply_eval_json_alignment_to_gaussian(gaussian_model, alignment_params):
    yaw_deg = float(alignment_params.get('best_yaw_degrees', 0.0))
    scale_factor = float(alignment_params.get('best_scale_factor', 1.0))
    rotation = discrete_yaw_rotation_matrix(yaw_deg)
    return apply_origin_transform_to_gaussian(
        gaussian_model,
        rotation=rotation,
        scale=scale_factor,
        translation=None,
    )


def _resolve_render_gt_mesh_path(camera_data, render_gt_root, render_gt_mesh_relpath):
    if not render_gt_root:
        return None
    object_name = camera_data.get('object_name', '')
    if not object_name:
        return None
    relpath = render_gt_mesh_relpath or 'meshes/model.obj'
    candidates = [
        os.path.join(render_gt_root, object_name, relpath),
        os.path.join(render_gt_root, "outputs", object_name, relpath),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    print(f"⚠️ GT mesh not found for {object_name}. Tried: {candidates}")
    return None


def _load_normalized_render_gt_mesh(camera_data, render_gt_root, render_gt_mesh_relpath):
    gt_mesh_path = _resolve_render_gt_mesh_path(camera_data, render_gt_root, render_gt_mesh_relpath)
    if not gt_mesh_path:
        return None
    gt_mesh = load_mesh_any(gt_mesh_path)
    if gt_mesh is None:
        return None
    return normalize_mesh_to_target_scale(gt_mesh, target_scale=0.6)


def _sample_eval_alignment_points(mesh, num_points=50000):
    if mesh is None:
        return None
    try:
        if hasattr(mesh, 'faces') and mesh.faces is not None and len(mesh.faces) > 0:
            points, _ = trimesh.sample.sample_surface(mesh, int(num_points))
            return np.asarray(points, dtype=np.float32)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        if len(vertices) > int(num_points):
            idx = np.random.choice(len(vertices), int(num_points), replace=False)
            return vertices[idx]
        return vertices
    except Exception:
        try:
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            if len(vertices) > int(num_points):
                idx = np.random.choice(len(vertices), int(num_points), replace=False)
                return vertices[idx]
            return vertices
        except Exception:
            return None


def _compute_chamfer_distance_fast(points1, points2, n_samples=50000):
    if points1 is None or points2 is None:
        return float('inf')

    sample1 = points1
    sample2 = points2
    if len(sample1) > n_samples:
        idx = np.random.choice(len(sample1), int(n_samples), replace=False)
        sample1 = sample1[idx]
    if len(sample2) > n_samples:
        idx = np.random.choice(len(sample2), int(n_samples), replace=False)
        sample2 = sample2[idx]

    if _SCIPY_AVAILABLE and cKDTree is not None:
        tree1 = cKDTree(sample1)
        tree2 = cKDTree(sample2)
        d12 = tree2.query(sample1, k=1)[0]
        d21 = tree1.query(sample2, k=1)[0]
        return float((d12.mean() + d21.mean()) * 0.5)

    a_t = torch.from_numpy(sample1).float()
    b_t = torch.from_numpy(sample2).float()
    dmat = torch.cdist(a_t[None, ...], b_t[None, ...]).squeeze(0)
    d12 = dmat.min(dim=1).values.mean()
    d21 = dmat.min(dim=0).values.mean()
    return float((d12 + d21) * 0.5)


def compute_eval_post_icp_alignment(pred_mesh, gt_mesh, allow_rescale=True, use_icp=True):
    gt_points = _sample_eval_alignment_points(gt_mesh, num_points=10000)
    pred_points = _sample_eval_alignment_points(pred_mesh, num_points=10000)
    if gt_points is None or pred_points is None:
        return None

    def icp_refinement(source_points, target_points, max_iterations=20, tolerance=1e-6):
        current_points = source_points.copy()
        total_rotation = np.eye(3, dtype=np.float32)
        total_translation = np.zeros(3, dtype=np.float32)
        prev_distance = None

        for _ in range(max_iterations):
            if _SCIPY_AVAILABLE and cKDTree is not None:
                tree = cKDTree(target_points)
                distances, indices = tree.query(current_points, k=1)
                matched_target = target_points[indices]
                mean_distance = float(np.mean(distances))
            else:
                src_t = torch.from_numpy(current_points).float()
                tgt_t = torch.from_numpy(target_points).float()
                dmat = torch.cdist(src_t[None, ...], tgt_t[None, ...]).squeeze(0)
                indices = dmat.argmin(dim=1).cpu().numpy()
                matched_target = target_points[indices]
                mean_distance = float(dmat.min(dim=1).values.mean().item())

            source_centroid = np.mean(current_points, axis=0)
            target_centroid = np.mean(matched_target, axis=0)
            source_centered = current_points - source_centroid
            target_centered = matched_target - target_centroid

            h_mat = source_centered.T @ target_centered
            u_mat, _, vt_mat = np.linalg.svd(h_mat)
            rot = vt_mat.T @ u_mat.T
            if np.linalg.det(rot) < 0:
                vt_mat[-1, :] *= -1
                rot = vt_mat.T @ u_mat.T

            trans = target_centroid - (rot @ source_centroid)
            current_points = (rot @ current_points.T).T + trans

            total_rotation = rot @ total_rotation
            total_translation = rot @ total_translation + trans

            if prev_distance is not None and abs(prev_distance - mean_distance) < tolerance:
                break
            prev_distance = mean_distance

        return current_points, total_rotation, total_translation, mean_distance

    best_distance = float('inf')
    best_yaw = 0.0
    best_scale = 1.0
    best_transformed_pred = pred_points.copy()
    yaw_candidates = [0, 90, 180, 270]

    for yaw in yaw_candidates:
        rotation_matrix = discrete_yaw_rotation_matrix(yaw)
        rotated_pred = pred_points @ rotation_matrix.T

        if allow_rescale:
            def scale_objective(scale):
                return _compute_chamfer_distance_fast(gt_points, rotated_pred * float(scale))

            if _SCIPY_AVAILABLE and minimize_scalar is not None:
                result = minimize_scalar(scale_objective, bounds=(0.3, 3.0), method='bounded')
                optimal_scale = float(result.x)
                optimal_distance = float(result.fun)
            else:
                scale_grid = np.linspace(0.3, 3.0, 30)
                distances = [scale_objective(s) for s in scale_grid]
                best_idx = int(np.argmin(distances))
                optimal_scale = float(scale_grid[best_idx])
                optimal_distance = float(distances[best_idx])
        else:
            optimal_scale = 1.0
            optimal_distance = _compute_chamfer_distance_fast(gt_points, rotated_pred)

        if optimal_distance < best_distance:
            best_distance = optimal_distance
            best_yaw = float(yaw)
            best_scale = optimal_scale
            best_transformed_pred = rotated_pred * optimal_scale

    icp_rotation = np.eye(3, dtype=np.float32)
    icp_translation = np.zeros(3, dtype=np.float32)
    final_distance = best_distance

    if use_icp:
        try:
            _, icp_rotation, icp_translation, final_distance = icp_refinement(best_transformed_pred, gt_points)
        except Exception as e:
            print(f"⚠️ Post-ICP refinement failed, using coarse alignment only: {e}")
            use_icp = False

    return {
        'alignment_params': {
            'best_yaw_degrees': float(best_yaw),
            'best_scale_factor': float(best_scale),
            'alignment_distance': float(final_distance),
            'coarse_alignment_distance': float(best_distance),
            'allow_rescale': bool(allow_rescale),
            'used_icp': bool(use_icp),
            'icp_rotation_matrix': icp_rotation.tolist() if use_icp else None,
            'icp_translation': icp_translation.tolist() if use_icp else None,
        }
    }


def _generate_24_right_handed_rotations():
    rots = []
    for perm in itertools.permutations(range(3)):
        perm_mat = np.zeros((3, 3), dtype=np.float32)
        for i, j in enumerate(perm):
            perm_mat[j, i] = 1.0
        for signs in itertools.product([-1, 1], repeat=3):
            rot = perm_mat @ np.diag(signs)
            if round(np.linalg.det(rot)) == 1:
                if not any(np.allclose(rot, existing) for existing in rots):
                    rots.append(rot.astype(np.float32))
    return rots


def _compute_small_chamfer(points_a, points_b, n_samples=4000):
    if points_a is None or points_b is None:
        return float('inf')
    sample_a = points_a
    sample_b = points_b
    if len(sample_a) > n_samples:
        idx = np.random.choice(len(sample_a), int(n_samples), replace=False)
        sample_a = sample_a[idx]
    if len(sample_b) > n_samples:
        idx = np.random.choice(len(sample_b), int(n_samples), replace=False)
        sample_b = sample_b[idx]
    return _compute_chamfer_distance_fast(sample_a, sample_b, n_samples=n_samples)


def compute_eval_discrete_24_alignment(pred_mesh, gt_mesh):
    if pred_mesh is None or gt_mesh is None:
        return None

    pred_scaled = normalize_mesh_to_target_scale(pred_mesh, target_scale=0.6)
    pred_points = _sample_eval_alignment_points(pred_scaled, num_points=15000)
    gt_points = _sample_eval_alignment_points(gt_mesh, num_points=15000)
    if pred_points is None or gt_points is None:
        return None

    pred_c = pred_points.mean(axis=0)
    gt_c = gt_points.mean(axis=0)
    pred_init = pred_points - pred_c + gt_c
    best_distance = _compute_small_chamfer(pred_init, gt_points)
    best_rot = np.eye(3, dtype=np.float32)
    best_trans = gt_c - pred_c

    for rot in _generate_24_right_handed_rotations():
        rot_pred = (rot @ pred_points.T).T
        trans = gt_c - rot_pred.mean(axis=0)
        cand = rot_pred + trans
        dist = _compute_small_chamfer(cand, gt_points)
        if dist < best_distance:
            best_distance = dist
            best_rot = rot
            best_trans = trans

    return {
        'alignment_params': {
            'rotation_matrix': best_rot.tolist(),
            'translation_vector': best_trans.tolist(),
            'scale_factor': 1.0,
            'alignment_distance': float(best_distance),
            'method': 'discrete_24_rotations_centroid_t_with_prescale',
        }
    }


def prepare_gaussian_with_eval_alignment(
    gaussian_model,
    pred_mesh,
    camera_data,
    alignment_mode='json',
    alignment_params=None,
    render_gt_root='',
    render_gt_mesh_relpath='meshes/model.obj',
    post_icp_allow_rescale=True,
):
    pred_trimesh = _mesh_result_to_trimesh(pred_mesh) if pred_mesh is not None else None

    if alignment_mode == 'json':
        if alignment_params is None:
            print("⚠️ JSON alignment requested but alignment params are missing.")
            return gaussian_model
        return apply_eval_json_alignment_to_gaussian(gaussian_model, alignment_params)

    gt_mesh = _load_normalized_render_gt_mesh(camera_data, render_gt_root, render_gt_mesh_relpath)
    if gt_mesh is None:
        print(f"⚠️ {alignment_mode} alignment requested but GT mesh is missing.")
        return gaussian_model

    if alignment_mode == 'post_icp':
        if alignment_params is None:
            print("⚠️ post_icp alignment requested but alignment params are missing.")
            return gaussian_model
        gaussian_model = apply_eval_json_alignment_to_gaussian(gaussian_model, alignment_params)
        if pred_trimesh is None:
            return gaussian_model
        pred_after_json = apply_eval_json_alignment_to_mesh(pred_trimesh, alignment_params)
        icp_res = compute_eval_post_icp_alignment(
            pred_mesh=pred_after_json,
            gt_mesh=gt_mesh,
            allow_rescale=bool(post_icp_allow_rescale),
            use_icp=True,
        )
        if not icp_res:
            return gaussian_model
        icp_params = icp_res['alignment_params']
        gaussian_model = apply_origin_transform_to_gaussian(
            gaussian_model,
            rotation=discrete_yaw_rotation_matrix(icp_params.get('best_yaw_degrees', 0.0)),
            scale=icp_params.get('best_scale_factor', 1.0),
        )
        if icp_params.get('used_icp') and icp_params.get('icp_rotation_matrix') is not None:
            gaussian_model = apply_origin_transform_to_gaussian(
                gaussian_model,
                rotation=np.asarray(icp_params['icp_rotation_matrix'], dtype=np.float32),
                scale=1.0,
                translation=np.asarray(icp_params.get('icp_translation', [0.0, 0.0, 0.0]), dtype=np.float32),
            )
        return gaussian_model

    if alignment_mode == 'icp':
        gaussian_model = normalize_gaussian_model(gaussian_model, target_scale=0.6)
        if pred_trimesh is None:
            return gaussian_model
        icp_res = compute_eval_discrete_24_alignment(pred_trimesh, gt_mesh)
        if not icp_res:
            return gaussian_model
        icp_params = icp_res['alignment_params']
        return apply_origin_transform_to_gaussian(
            gaussian_model,
            rotation=np.asarray(icp_params['rotation_matrix'], dtype=np.float32),
            scale=1.0,
            translation=np.asarray(icp_params['translation_vector'], dtype=np.float32),
        )

    return gaussian_model


def load_camera_data_from_path(image_path):
    """
    Load camera data dynamically from an image path.

    Args:
        image_path: Image path, for example "gso_masked/3D_Dollhouse_Refrigerator/elev67_azim229_occluded.png".

    Returns:
        camera_data: Camera data dictionary.
    """
    # Resolve the object folder from the image path.
    object_dir = os.path.dirname(image_path)
    obj_name_for_dir = object_dir.split("/")[-1]
    object_dir = os.path.join("demo/gso/rendered4_random_mask_50_test", obj_name_for_dir)

    # Build JSON file paths.
    intrinsics_path = os.path.join(object_dir, 'intrinsics.json')
    metadata_path = os.path.join(object_dir, 'metadata.json')

    print(f"Loading camera data from:")
    print(f"  Intrinsics: {intrinsics_path}")
    print(f"  Metadata: {metadata_path}")

    # Check required files.
    if not os.path.exists(intrinsics_path):
        raise FileNotFoundError(f"Intrinsics file not found: {intrinsics_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    # Read intrinsics.json.
    try:
        with open(intrinsics_path, 'r') as f:
            intrinsics_data = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading intrinsics.json: {e}")

    # Read metadata.json.
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading metadata.json: {e}")

    # Merge camera data.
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

    print(f"Loaded camera data for {camera_data['object_name']} with {len(camera_data['views'])} views")
    return camera_data


def camera_data_to_yaw_pitch_r_fov(camera_data, alignment_params=None):
    """Convert camera data to yaw, pitch, radius, and fov parameters."""
    results = []

    # Extract alignment parameters.
    yaw_offset_degrees = 0.0
    if alignment_params:
        yaw_offset_degrees = alignment_params.get('best_yaw_degrees', 0.0)
        print(f"Applying yaw offset: {yaw_offset_degrees}°")

    # Convert to radians.
    yaw_offset_rad = np.deg2rad(yaw_offset_degrees)

    ordered_views = _sort_views_by_elev_then_azimuth(camera_data['views'])

    for view in ordered_views:
        # Compute camera position from the w2c matrix.
        w2c_matrix = np.array(view['w2c'])
        c2w_matrix = np.linalg.inv(w2c_matrix)
        camera_pos = c2w_matrix[:3, 3]

        # Compute spherical camera parameters.
        r = np.linalg.norm(camera_pos)

        # Apply the alignment yaw offset.
        yaw = np.arctan2(camera_pos[0], camera_pos[1]) - yaw_offset_rad

        # Pitch.
        pitch = np.arcsin(camera_pos[2] / r)

        # Compute FOV from intrinsics.
        fx = camera_data['fx']
        width = camera_data['width']
        fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi

        results.append({
            'yaw': yaw,
            'pitch': pitch,
            'r': r,
            'fov': fov,
            'file_path': view['file_path']
        })

    return results


def render_and_save_all_views(
    outputs,
    camera_data,
    output_dir,
    apply_normalization=True,
    alignment_params=None,
    alignment_mode='json',
    reference_mesh_root='',
    reference_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
    enable_discrete_axis_alignment=False,
    axis_rotation_candidates=(0, 90, 180, 270),
    axis_alignment_max_points=1500,
    prealign_root='',
    prealign_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
    prealign_yaw_candidates=(0, 90, 180, 270),
    prealign_scale_min=0.1,
    prealign_scale_max=5.0,
    prealign_n_samples=5000,
    prealign_use_chamfer=False,
    json_refine_yaw_candidates=(0, 90, 180, 270),
    json_refine_scale_ratio_min=0.85,
    json_refine_scale_ratio_max=1.15,
    render_gt_root='',
    render_gt_mesh_relpath='meshes/model.obj',
    post_icp_allow_rescale=True,
):
    """
    Render all camera views and save one image per view.
    """
    # Create the output directory.
    os.makedirs(output_dir, exist_ok=True)

    # Get and process the Gaussian model.
    gaussian_model = outputs['gaussian'][0]
    pred_mesh = outputs['mesh'][0] if ('mesh' in outputs and len(outputs['mesh']) > 0) else None

    if alignment_mode in ('json', 'post_icp', 'icp'):
        gaussian_model = prepare_gaussian_with_eval_alignment(
            gaussian_model=gaussian_model,
            pred_mesh=pred_mesh,
            camera_data=camera_data,
            alignment_mode=alignment_mode,
            alignment_params=alignment_params,
            render_gt_root=render_gt_root,
            render_gt_mesh_relpath=render_gt_mesh_relpath,
            post_icp_allow_rescale=post_icp_allow_rescale,
        )

    if alignment_mode == 'json_plus_xyz' or enable_discrete_axis_alignment:
        gaussian_model, _ = apply_discrete_axis_alignment(
            gaussian_model=gaussian_model,
            pred_mesh=pred_mesh,
            camera_data=camera_data,
            reference_mesh_root=reference_mesh_root,
            reference_mesh_relpath=reference_mesh_relpath,
            axis_rotation_candidates=axis_rotation_candidates,
            axis_alignment_max_points=axis_alignment_max_points,
        )

    if alignment_mode == 'prealign_opt':
        prealign_mesh_path = _resolve_prealign_mesh_path(camera_data, prealign_root, prealign_mesh_relpath)
        if prealign_mesh_path and pred_mesh is not None:
            gt_mesh = trimesh.load(prealign_mesh_path, force='mesh', process=False)
            pred_trimesh = _mesh_result_to_trimesh(pred_mesh)
            if pred_trimesh is not None:
                align_result = find_optimal_alignment(
                    pred_mesh=pred_trimesh,
                    gt_mesh=gt_mesh,
                    yaw_candidates=prealign_yaw_candidates,
                    scale_range=(float(prealign_scale_min), float(prealign_scale_max)),
                    n_samples=int(prealign_n_samples),
                    use_chamfer=bool(prealign_use_chamfer),
                )
                print(
                    f"Prealign optimal alignment: yaw={align_result['best_yaw']}°, "
                    f"scale={align_result['best_scale']:.6f}, distance={align_result['best_distance']:.6f}"
                )
                gaussian_model = apply_yaw_to_gaussian(gaussian_model, align_result['best_yaw'])
                gaussian_model = scale_gaussian_model(gaussian_model, align_result['best_scale'])

    if alignment_mode == 'json_local_opt':
        prealign_mesh_path = _resolve_prealign_mesh_path(camera_data, prealign_root, prealign_mesh_relpath)
        if prealign_mesh_path and pred_mesh is not None and alignment_params is not None:
            gt_mesh = trimesh.load(prealign_mesh_path, force='mesh', process=False)
            pred_trimesh = _mesh_result_to_trimesh(pred_mesh)
            if pred_trimesh is not None:
                refined = refine_alignment_params_locally(
                    pred_mesh=pred_trimesh,
                    gt_mesh=gt_mesh,
                    init_yaw_degrees=alignment_params.get('best_yaw_degrees', 0.0),
                    init_scale_factor=alignment_params.get('best_scale_factor', 0.6),
                    yaw_candidates=json_refine_yaw_candidates,
                    scale_ratio_range=(float(json_refine_scale_ratio_min), float(json_refine_scale_ratio_max)),
                    n_samples=int(prealign_n_samples),
                    use_chamfer=bool(prealign_use_chamfer),
                )
                if refined is not None:
                    print(
                        f"JSON local refinement: base_yaw={alignment_params.get('best_yaw_degrees', 0.0):.3f}°, "
                        f"delta_yaw={refined['best_yaw_delta_degrees']:.3f}°, "
                        f"yaw={refined['best_yaw_degrees']:.3f}°, "
                        f"base_scale={alignment_params.get('best_scale_factor', 0.6):.6f}, "
                        f"scale_ratio={refined['best_scale_ratio']:.6f}, "
                        f"scale={refined['best_scale_factor']:.6f}, distance={refined['best_distance']:.6f}"
                    )
                    alignment_params = {
                        'best_scale_factor': refined['best_scale_factor'],
                        'best_yaw_degrees': refined['best_yaw_degrees'],
                    }

    # Apply normalization with the alignment scale when available.
    if apply_normalization and alignment_mode not in ('json', 'post_icp', 'icp', 'prealign_opt'):
        target_scale = 0.6
        if alignment_params and 'best_scale_factor' in alignment_params:
            target_scale = alignment_params['best_scale_factor']
            print(f"Using alignment scale: {target_scale:.6f}")

        gaussian_model = normalize_gaussian_model(gaussian_model, target_scale=target_scale)
        print(f"Applied normalization to Gaussian model")

    # Convert camera data into render parameters.
    yaw_params = alignment_params if alignment_mode in ('json_plus_xyz', 'json_local_opt') else None
    camera_params = camera_data_to_yaw_pitch_r_fov(camera_data, yaw_params)

    saved_files = []

    print(f"Starting to render {len(camera_params)} views...")

    # Render each view.
    for i, params in enumerate(camera_params):
        print(f"Rendering view {i + 1}/{len(camera_params)}: {params['file_path']}")

        # Use the same perspective renderer as the input-view renderer.
        render_result = render_utils.render_given_perspective(
            gaussian_model,
            [params['yaw']],
            [params['pitch']],
            [params['r']],
            [params['fov']],
            bg_color=(0.8, 0.8, 0.8)
        )

        if 'color' not in render_result or len(render_result['color']) == 0:
            print(f"No color result for view {i}")
            continue

        rendered_image = render_result['color'][0]

        # Build the output filename.
        original_filename = params['file_path']
        if original_filename.endswith('.png'):
            base_name = original_filename[:-4]
        else:
            base_name = original_filename

        save_filename = f"{base_name}_rendered.png"
        save_path = os.path.join(output_dir, save_filename)

        # Save the rendered image.
        imageio.imwrite(save_path, rendered_image)
        saved_files.append(save_path)

        print(f"Saved: {save_filename}")

    print(f"All views rendered and saved to: {output_dir}")
    return saved_files


def render_inputview_all_and_save_from_path(outputs, image_path, output_dir, apply_normalization=True,
                                            alignment_params_dir='', alignment_suffix='_converted_points',
                                            alignment_mode='json',
                                            reference_mesh_root='',
                                            reference_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
                                            enable_discrete_axis_alignment=False,
                                            axis_rotation_candidates=(0, 90, 180, 270),
                                            axis_alignment_max_points=1500,
                                            prealign_root='',
                                            prealign_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
                                            prealign_yaw_candidates=(0, 90, 180, 270),
                                            prealign_scale_min=0.1,
                                            prealign_scale_max=5.0,
                                            prealign_n_samples=5000,
                                            prealign_use_chamfer=False,
                                            json_refine_yaw_candidates=(0, 90, 180, 270),
                                            json_refine_scale_ratio_min=0.85,
                                            json_refine_scale_ratio_max=1.15,
                                            render_gt_root='',
                                            render_gt_mesh_relpath='meshes/model.obj',
                                            post_icp_allow_rescale=True):
    """
    Load camera data from an image path, render all views, and save them.

    Args:
        outputs: Model outputs.
        image_path: Input image path, for example "gso_masked/3D_Dollhouse_Refrigerator/elev67_azim229_occluded.png".
        output_dir: Output directory.
        apply_normalization: Whether to apply normalization.
        alignment_params_dir: Directory containing alignment parameter files.
        alignment_suffix: Alignment file suffix.

    Returns:
        List of saved file paths.
    """
    # Load camera data dynamically.
    try:
        camera_data = load_camera_data_from_path(image_path)
    except Exception as e:
        print(f"Failed to load camera data: {e}")
        return []

    # Load alignment parameters when available.
    alignment_params = None
    if alignment_mode in ('json', 'post_icp', 'json_plus_xyz', 'json_local_opt') and alignment_params_dir:
        object_name = camera_data.get('object_name', '')
        if object_name:
            alignment_filename = f"{object_name}{alignment_suffix}.json"
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)

    # Render and save all views.
    return render_and_save_all_views(
        outputs=outputs,
        camera_data=camera_data,
        output_dir=output_dir,
        apply_normalization=apply_normalization,
        alignment_params=alignment_params,
        alignment_mode=alignment_mode,
        reference_mesh_root=reference_mesh_root,
        reference_mesh_relpath=reference_mesh_relpath,
        enable_discrete_axis_alignment=enable_discrete_axis_alignment,
        axis_rotation_candidates=axis_rotation_candidates,
        axis_alignment_max_points=axis_alignment_max_points,
        prealign_root=prealign_root,
        prealign_mesh_relpath=prealign_mesh_relpath,
        prealign_yaw_candidates=prealign_yaw_candidates,
        prealign_scale_min=prealign_scale_min,
        prealign_scale_max=prealign_scale_max,
        prealign_n_samples=prealign_n_samples,
        prealign_use_chamfer=prealign_use_chamfer,
        json_refine_yaw_candidates=json_refine_yaw_candidates,
        json_refine_scale_ratio_min=json_refine_scale_ratio_min,
        json_refine_scale_ratio_max=json_refine_scale_ratio_max,
        render_gt_root=render_gt_root,
        render_gt_mesh_relpath=render_gt_mesh_relpath,
        post_icp_allow_rescale=post_icp_allow_rescale,
    )


def apply_yaw_to_gaussian(gaussian_model, yaw_deg):
    g = copy.deepcopy(gaussian_model)
    xyz_world = g.get_xyz  # (N,3) world
    center = xyz_world.mean(dim=0, keepdim=True)

    a = np.deg2rad(float(yaw_deg))
    R = torch.tensor([[np.cos(a), -np.sin(a), 0.0],
                      [np.sin(a), np.cos(a), 0.0],
                      [0.0, 0.0, 1.0]], dtype=xyz_world.dtype, device=xyz_world.device)

    xyz_rot = (xyz_world - center) @ R.T + center
    # Convert back to the normalized model coordinate system.
    g._xyz = (xyz_rot - g.aabb[None, :3]) / g.aabb[None, 3:]
    return g


def render_inputview_all_and_save(outputs, camera_data, output_dir, apply_normalization=True):
    """
    Compatibility wrapper that renders all camera views and saves them.
    """
    return render_and_save_all_views(
        outputs=outputs,
        camera_data=camera_data,
        output_dir=output_dir,
        apply_normalization=apply_normalization
    )


def render_video_360_from_first_view(outputs, image_path, output_dir, apply_normalization=True, alignment_params_dir='',
                                     alignment_suffix='_converted_points', num_frames=360, obj_name=None,
                                     alignment_mode='json',
                                     reference_mesh_root='',
                                     reference_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
                                     enable_discrete_axis_alignment=False,
                                     axis_rotation_candidates=(0, 90, 180, 270),
                                     axis_alignment_max_points=1500,
                                     prealign_root='',
                                     prealign_mesh_relpath='none-p60deg-c_right_2/mesh.ply',
                                     prealign_yaw_candidates=(0, 90, 180, 270),
                                     prealign_scale_min=0.1,
                                     prealign_scale_max=5.0,
                                     prealign_n_samples=5000,
                                     prealign_use_chamfer=False,
                                     json_refine_yaw_candidates=(0, 90, 180, 270),
                                     json_refine_scale_ratio_min=0.85,
                                     json_refine_scale_ratio_max=1.15,
                                     render_gt_root='',
                                     render_gt_mesh_relpath='meshes/model.obj',
                                     post_icp_allow_rescale=True):
    """
    Generate 360-degree video frames from the first camera view parameters.
    """
    # Create the output directory.
    os.makedirs(output_dir, exist_ok=True)

    # Load camera data dynamically.
    try:
        camera_data = load_camera_data_from_path(image_path)
    except Exception as e:
        print(f"Failed to load camera data: {e}")
        return []

    # Pick the first view by elevation and azimuth.
    views = camera_data['views']
    if not views:
        print("No views found in camera data")
        return []

    first_view, ref_elev_deg, ref_az_deg = _pick_first_by_min_elev_then_azimuth(views)
    print(f"Using reference view (min elevation, then min azimuth): "
          f"elev={ref_elev_deg:.2f}°, az={ref_az_deg:.2f}°, file={first_view.get('file_path', '<unknown>')}")

    # Load alignment parameters.
    alignment_params = None
    if alignment_mode in ('json', 'post_icp', 'json_plus_xyz', 'json_local_opt') and alignment_params_dir:
        object_name = camera_data.get('object_name', '')
        if object_name:
            alignment_filename = f"{object_name}{alignment_suffix}.json"
            alignment_path = os.path.join(alignment_params_dir, alignment_filename)
            alignment_params = load_alignment_params(alignment_path)

    # Get and process the Gaussian model.
    gaussian_model = outputs['gaussian'][0]
    pred_mesh = outputs['mesh'][0] if ('mesh' in outputs and len(outputs['mesh']) > 0) else None

    if alignment_mode in ('json', 'post_icp', 'icp'):
        gaussian_model = prepare_gaussian_with_eval_alignment(
            gaussian_model=gaussian_model,
            pred_mesh=pred_mesh,
            camera_data=camera_data,
            alignment_mode=alignment_mode,
            alignment_params=alignment_params,
            render_gt_root=render_gt_root,
            render_gt_mesh_relpath=render_gt_mesh_relpath,
            post_icp_allow_rescale=post_icp_allow_rescale,
        )

    if alignment_mode == 'json_plus_xyz' or enable_discrete_axis_alignment:
        gaussian_model, _ = apply_discrete_axis_alignment(
            gaussian_model=gaussian_model,
            pred_mesh=pred_mesh,
            camera_data=camera_data,
            reference_mesh_root=reference_mesh_root,
            reference_mesh_relpath=reference_mesh_relpath,
            axis_rotation_candidates=axis_rotation_candidates,
            axis_alignment_max_points=axis_alignment_max_points,
        )

    if alignment_mode == 'prealign_opt':
        prealign_mesh_path = _resolve_prealign_mesh_path(camera_data, prealign_root, prealign_mesh_relpath)
        if prealign_mesh_path and pred_mesh is not None:
            gt_mesh = trimesh.load(prealign_mesh_path, force='mesh', process=False)
            pred_trimesh = _mesh_result_to_trimesh(pred_mesh)
            if pred_trimesh is not None:
                align_result = find_optimal_alignment(
                    pred_mesh=pred_trimesh,
                    gt_mesh=gt_mesh,
                    yaw_candidates=prealign_yaw_candidates,
                    scale_range=(float(prealign_scale_min), float(prealign_scale_max)),
                    n_samples=int(prealign_n_samples),
                    use_chamfer=bool(prealign_use_chamfer),
                )
                print(
                    f"Prealign optimal alignment: yaw={align_result['best_yaw']}°, "
                    f"scale={align_result['best_scale']:.6f}, distance={align_result['best_distance']:.6f}"
                )
                gaussian_model = apply_yaw_to_gaussian(gaussian_model, align_result['best_yaw'])
                gaussian_model = scale_gaussian_model(gaussian_model, align_result['best_scale'])

    if alignment_mode == 'json_local_opt':
        prealign_mesh_path = _resolve_prealign_mesh_path(camera_data, prealign_root, prealign_mesh_relpath)
        if prealign_mesh_path and pred_mesh is not None and alignment_params is not None:
            gt_mesh = trimesh.load(prealign_mesh_path, force='mesh', process=False)
            pred_trimesh = _mesh_result_to_trimesh(pred_mesh)
            if pred_trimesh is not None:
                refined = refine_alignment_params_locally(
                    pred_mesh=pred_trimesh,
                    gt_mesh=gt_mesh,
                    init_yaw_degrees=alignment_params.get('best_yaw_degrees', 0.0),
                    init_scale_factor=alignment_params.get('best_scale_factor', 0.6),
                    yaw_candidates=json_refine_yaw_candidates,
                    scale_ratio_range=(float(json_refine_scale_ratio_min), float(json_refine_scale_ratio_max)),
                    n_samples=int(prealign_n_samples),
                    use_chamfer=bool(prealign_use_chamfer),
                )
                if refined is not None:
                    print(
                        f"JSON local refinement: base_yaw={alignment_params.get('best_yaw_degrees', 0.0):.3f}°, "
                        f"delta_yaw={refined['best_yaw_delta_degrees']:.3f}°, "
                        f"yaw={refined['best_yaw_degrees']:.3f}°, "
                        f"base_scale={alignment_params.get('best_scale_factor', 0.6):.6f}, "
                        f"scale_ratio={refined['best_scale_ratio']:.6f}, "
                        f"scale={refined['best_scale_factor']:.6f}, distance={refined['best_distance']:.6f}"
                    )
                    alignment_params = {
                        'best_scale_factor': refined['best_scale_factor'],
                        'best_yaw_degrees': refined['best_yaw_degrees'],
                    }

    # Apply normalization.
    if apply_normalization and alignment_mode not in ('json', 'post_icp', 'icp', 'prealign_opt'):
        target_scale = 0.6
        if alignment_params and 'best_scale_factor' in alignment_params:
            target_scale = alignment_params['best_scale_factor']
            print(f"Using alignment scale: {target_scale:.6f}")

        gaussian_model = normalize_gaussian_model(gaussian_model, target_scale=target_scale)
        print(f"Applied normalization to Gaussian model")

    # Apply the alignment yaw to the model instead of the camera.
    if alignment_mode in ('json_plus_xyz', 'json_local_opt') and alignment_params and 'best_yaw_degrees' in alignment_params:
        gaussian_model = apply_yaw_to_gaussian(gaussian_model, alignment_params['best_yaw_degrees'])

    # Extract camera parameters from the first view.
    w2c_matrix = np.array(first_view['w2c'])
    c2w_matrix = np.linalg.inv(w2c_matrix)
    camera_pos = c2w_matrix[:3, 3]

    # Compute camera parameters.
    r = np.linalg.norm(camera_pos)
    fx = camera_data['fx']
    width = camera_data['width']
    fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi

    # Compute the first view yaw and pitch.
    yaw_offset_rad = 0.0
    if alignment_mode in ('json_plus_xyz', 'json_local_opt') and alignment_params:
        yaw_offset_degrees = alignment_params.get('best_yaw_degrees', 0.0)
        yaw_offset_rad = np.deg2rad(yaw_offset_degrees)
        print(f"Applying yaw offset: {yaw_offset_degrees}°")

    # First view parameters after alignment.
    first_yaw = np.arctan2(camera_pos[0], camera_pos[1])
    first_pitch = np.arcsin(camera_pos[2] / r)

    print(f"First view actual parameters - yaw: {first_yaw:.3f}, pitch: {first_pitch:.3f}, r: {r:.3f}, fov: {fov:.1f}°")

    # Generate a 360-degree orbit starting from the first view.
    import torch

    # Use the reverse orbit direction.
    yaw_range = torch.linspace(0, 2 * 3.1415, num_frames)
    # yaws = first_yaw + yaw_range

    yaws = first_yaw - yaw_range

    # Add a smooth pitch variation around the first view pitch.
    pitch_variation = 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    pitch = first_pitch + pitch_variation

    # Convert tensors to Python lists.
    yaws = yaws.tolist()
    pitch = pitch.tolist()

    saved_files = []

    print(f"Starting to render {num_frames} frames for 360° video...")
    print(f"Frame 0 should match first view: yaw={yaws[0]:.3f}, pitch={pitch[0]:.3f}")

    # Render frames.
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
