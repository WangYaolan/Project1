"""
utils/structure_loss.py

为 gaussian-splatting 提供单平面结构损失(structure loss)实现，按要求：
1) 遍历 GaussianModel 中所有高斯点(gaussians)，以一个参考平面为目标；
2) 根据模型尺度设定距离阈值，保留距离阈值以内的高斯点；
3) 用向量相似度(余弦相似度)将颜色与参考颜色 [255,255,255] 做比较，保留相似度 >= 0.9 的点；
4) 对这些点用 PCA(基于邻域点)估计法向量，判断点沿法向投影是否落入参考平面由四个角点围成的矩形内，保留能落入者；
5) 结构损失 = Σ( angle_w * [1 - |n_i · n_plane|]  + dist_w * |d_i| )，对所有被保留高斯求和。

用法示例：
    from utils.structure_loss import structure_loss_from_model, load_plane_from_yaml
    plane = load_plane_from_yaml("planes/backplane.yml")
    loss = structure_loss_from_model(gaussian_model, plane, params)

注意：
- 该实现为 CPU 上的邻域 PCA(使用 scipy.spatial.KDTree)，对非常大量点会较慢；
  可选地把法向估计替换为基于 GaussianModel 协方差(若存在)的更快方法。
- 返回值为 torch.Tensor 标量(device 与 gaussian_model.get_xyz 相同)。
"""

import yaml
import numpy as np
import torch
import math
try:
    from scipy.spatial import KDTree
    _HAS_KDTREE = True
except Exception:
    KDTree = None
    _HAS_KDTREE = False

# 载入平面信息
def load_plane_from_yaml(yaml_path):
    """
    读取单个参考平面文件(YAML)，返回字典：
      {
        'p0': np.array([3]),            # 平面上一点
        'n': np.array([3]),             # 单位法向量(未必单位化，内部会归一化)
        'corners': np.array([4,3])      # 4 个角点坐标，任意顺序(要求为矩形顶点)
      }
    兼容用户提供的backplane.yml格式(键名 'plane point','plane normal','plane vertex')。
    """
    # 提取平面法向与平面上一点
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
        # 初始化
        n = None
        p0 = None
        corners = []

    # 载入平面法向
    if 'plane normal' in data:
        v = data['plane normal'].get('value') if isinstance(data['plane normal'], dict) else data['plane normal']
        n = np.array(v, dtype=float)
    elif 'normal' in data:
        n = np.array(data['normal'], dtype=float)

    # 载入平面上一点
    if 'plane point' in data:
        # 某些文件提供索引和值对 处理字典或映射
        entry = data['plane point']
        if isinstance(entry, dict) and 'value' in entry:
            p0 = np.array(entry['value'], dtype=float)
        elif isinstance(entry, list) or isinstance(entry, tuple):
            p0 = np.array(entry, dtype=float)
    elif 'point' in data:
        p0 = np.array(data['point'], dtype=float)

    # 载入平面四个角点
    # plane vertex 节点可能包含多个 index/value entries -> 收集所有 value
    if 'plane vertex' in data:
        vdata = data['plane vertex']
        # vdata 可能映射重复的“索引”、“值”对；处理常见模式
        if isinstance(vdata, dict):
            # values may be lists or a single dict; try to find all 'value' occurrences
            # If vdata is like: {'index': 18429, 'value': [...], 'index': 15447, 'value': [...]} YAML loader may collapse; fallback to scanning text not done here.
            # Simpler: try each key that contains 'value' or keys that are ints
            # If vdata contains 'value' and that's not a list-of-values, use it.
            if 'value' in vdata and isinstance(vdata['value'][0], (list, tuple, float, int)):
                # If value is a flat list-of-numbers -> single corner
                if isinstance(vdata['value'][0], (float, int)):
                    corners.append(np.array(vdata['value'], dtype=float))
                else:
                    # value is likely a list of several vertices -> try flatten
                    for item in vdata['value']:
                        corners.append(np.array(item, dtype=float))
            else:
                # try to extract any list-like values from dict
                for v in vdata.values():
                    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
                        corners.append(np.array(v, dtype=float))
        elif isinstance(vdata, list):
            for item in vdata:
                if isinstance(item, dict) and 'value' in item:
                    corners.append(np.array(item['value'], dtype=float))
                elif isinstance(item, (list, tuple)) and len(item) == 3:
                    corners.append(np.array(item, dtype=float))
    # 如果没读到 4 个角点，尝试检测所有数值键
    if len(corners) == 0:
        # try alternative key patterns in file
        # (fallback) scan data for any list-of-3 floats and take up to 4
        def collect_lists(d):
            found = []
            if isinstance(d, dict):
                for v in d.values():
                    found += collect_lists(v)
            elif isinstance(d, list):
                if len(d) == 3 and all(isinstance(x, (int, float)) for x in d):
                    found.append(np.array(d, dtype=float))
                else:
                    for item in d:
                        found += collect_lists(item)
            return found
        candidates = collect_lists(data)
        for c in candidates:
            if len(corners) >= 4:
                break
            # avoid duplicates ~ p0 or n
            if p0 is not None and np.allclose(c, p0):
                continue
            if n is not None and np.allclose(c, n):
                continue
            corners.append(c)

    if n is None or p0 is None or len(corners) < 4:
        raise ValueError(f"无法解析平面文件 {yaml_path}，需要 plane normal, plane point, plane vertex(4 corners)。解析结果: n={n}, p0={p0}, corners_count={len(corners)}")

    corners = np.stack(corners[:4], axis=0)  # (4,3)
    n = n.astype(float)
    n = n / (np.linalg.norm(n) + 1e-12)
    p0 = np.array(p0, dtype=float)

    return {'p0': p0, 'n': n, 'corners': corners}

# 计算点到平面的 signed distance
def _point_plane_signed_distance_torch(points_t, p0_t, n_t):
    """
    points_t: (N,3) torch tensor
    p0_t: (3,) torch
    n_t: (3,) torch (assumed unit)
    返回 signed distance (N,) (投影正负由 n 决定)
    """
    # (points - p0) dot n
    return ((points_t - p0_t.view(1, 3)) * n_t.view(1, 3)).sum(dim=1)

#  点投影到平面
def _project_points_to_plane_torch(points_t, p0_t, n_t):
    d = _point_plane_signed_distance_torch(points_t, p0_t, n_t).unsqueeze(1)  # (N,1)
    return points_t - d * n_t.view(1, 3)  # (N,3)

# 计算高斯函数邻域 PCA 法向量估计
def estimate_normals_pca(points_np, query_indices, k=20):
    """
    对指定索引集合的点使用基于 PCA 的邻域法向估计(numpy 实现)。
    points_np: (M,3) numpy array(全部点)
    query_indices: list or 1D array of indices 要估计法向的点索引
    k: 最近邻数(包含点自身)
    返回 normals_np: (len(query_indices), 3)
    依赖 scipy.spatial.KDTree(存在时使用)，否则使用 O(N) 距离排序(慢)。
    """
    M = points_np.shape[0]
    if _HAS_KDTREE:
        tree = KDTree(points_np)
    else:
        tree = None

    normals = np.zeros((len(query_indices), 3), dtype=float)
    for i_idx, pt_idx in enumerate(query_indices):
        p = points_np[pt_idx]
        if tree is not None:
            _, ids = tree.query(p, k)
        else:
            # fallback: brute-force distances
            dists = np.sum((points_np - p[None, :]) ** 2, axis=1)
            ids = np.argsort(dists)[:k]
        neighbors = points_np[ids]
        # 协方差矩阵(按行是样本)
        cov = np.cov(neighbors.T)
        # 特征分解(对称矩阵)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # 最小特征值对应法向(PCA 最小方向)
        normal = eigvecs[:, np.argmin(eigvals)]
        # 归一化
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            normals[i_idx] = np.array([0.0, 0.0, 1.0])
        else:
            normals[i_idx] = normal / norm
    return normals


# 判断点是否在矩形内
def _in_rectangle_mask_numpy(proj_pts_np, corners_np):
    """
    判断 proj_pts_np (K,3) 在平面上投影是否位于由 corners_np (4,3) 给出的矩形内。
    假定 corners_np 为矩形的四个角，角点顺序任意，但形成矩形边。
    方法：
      - 选择一个 corner0, 猜测相邻两边向量 u,v 作为基向量(取与 corner0 距离最短的两个点)
      - 将 proj_pts 投影到 u,v 基底并判断坐标是否在 [0, |u|] x [0, |v|]
    返回 boolean mask (K,)
    """
    # corners_np (4,3)
    # 以 corners[0] 为基点，选取离它最近的两个点作为 u,v 方向
    c0 = corners_np[0]
    others = corners_np[1:]
    dists = np.linalg.norm(others - c0[None, :], axis=1)
    # 查找最近的两个角
    idxs = np.argsort(dists)[:2]
    u_vec = others[idxs[0]] - c0
    v_vec = others[idxs[1]] - c0
    u_len = np.linalg.norm(u_vec) + 1e-12
    v_len = np.linalg.norm(v_vec) + 1e-12
    u_dir = u_vec / u_len
    v_dir = v_vec / v_len

    local = proj_pts_np - c0[None, :]
    u_coord = local.dot(u_dir)
    v_coord = local.dot(v_dir)
    mask = np.logical_and(u_coord >= -1e-8, u_coord <= u_len + 1e-8)
    mask = np.logical_and(mask, np.logical_and(v_coord >= -1e-8, v_coord <= v_len + 1e-8))
    return mask

# 计算结构损失主函数
def structure_loss_from_model(gaussian_model, plane_dict, params=None):
    """
    计算并返回结构损失(torch scalar)。
    参数：
      - gaussian_model: GaussianModel 实例(预期包含 get_xyz, get_features_dc 等)
      - plane_dict: 由 load_plane_from_yaml 返回的字典(单平面)
      - params: 可选字典，参数：
          * distance_threshold: 距离阈值(默认：根据模型尺度自动设定，见下)
          * color_threshold_cos: 颜色相似度阈值(余弦)，默认 0.9
          * k_normals: 估计法线时邻域点数，默认 20
          * angle_w: 法向量项系数，默认 1.0
          * dist_w: 距离项系数，默认 1.0
    返回：
      - loss (torch.Tensor scalar) 在 gaussian_model.get_xyz 的 device 上
    说明：
      - 该函数先做距离筛选，再颜色筛选(参考颜色为 [255,255,255])，再对候选点估计法向并做矩形投影筛选，
        最后按给定公式累加损失。
    """

    #设定权重参数：法向角度权重angle_w、距离权重dist_w、颜色阈值color_cos_th、PCA邻域大小k_normals
    if params is None:
        params = {}
    angle_w = float(params.get('angle_w', 1.0))
    dist_w = float(params.get('dist_w', 1.0))
    color_cos_th = float(params.get('color_threshold_cos', 0.9))
    k_normals = int(params.get('k_normals', 20))
    
    # 如果用户没有给距离阈值distance_threshold，自动用模型尺度：取 xyz extent 的 0.02 倍(经验值)
    xyz_t = gaussian_model.get_xyz  # Parameter tensor
    device = xyz_t.device
    xyz = xyz_t.detach()
    N = xyz.shape[0]
    if N == 0:
        return torch.tensor(0.0, device=device)

    # 输入平面参数转为torch
    p0 = torch.from_numpy(plane_dict['p0'].astype(np.float32)).to(device)
    n_plane = torch.from_numpy(plane_dict['n'].astype(np.float32)).to(device)
    corners_np = plane_dict['corners'].astype(np.float64)

    # 基于场景尺寸自动确定距离阈值(用户可提供)
    if 'distance_threshold' in params:
        d_th = float(params['distance_threshold'])
    else:
        # scene extent approximate: max range of coords
        coords = xyz.detach().cpu().numpy()
        extent = np.max(np.ptp(coords, axis=0))
        d_th = max(1e-4, 0.02 * extent)  # 可调
    # 1) 计算 signed distance(torch)
    d_signed = _point_plane_signed_distance_torch(xyz, p0, n_plane)  # (N,)
    abs_d = torch.abs(d_signed)

    # 2) 距离阈值筛选
    mask_dist = (abs_d <= d_th).cpu().numpy()  # bool numpy for indexing later
    if mask_dist.sum() == 0:
        return torch.tensor(0.0, device=device)

    # 3) 颜色筛选：参考颜色为 [255,255,255]，用向量余弦相似度
    # 从 GaussianModel 获取颜色向量(尝试多种可能的字段布局)
    # 首先尝试 get_features_dc(通常是 shape (N,1,3))
    colors_t = None
    try:
        f_dc = gaussian_model.get_features_dc  # expected (N,1,3)
        if isinstance(f_dc, torch.nn.Parameter) or torch.is_tensor(f_dc):
            colors_t = f_dc.detach()
    except Exception:
        colors_t = None
    if colors_t is None:
        # 尝试 get_features -> concat of dc and rest then take first 3 channels
        try:
            f = gaussian_model.get_features
            colors_t = f.detach()[:, :3]  # may be (N,3) or (N, C)
        except Exception:
            raise RuntimeError("无法从 GaussianModel 获取颜色信息，请确保模型包含 get_features_dc 或 get_features。")

    # Normalize shapes to (N,3)
    if colors_t.dim() == 3:
        # (N,1,3) -> (N,3)
        colors = colors_t.squeeze(1).detach().cpu().numpy()
    elif colors_t.dim() == 2:
        colors = colors_t.detach().cpu().numpy()
    else:
        raise RuntimeError(f"颜色张量维度不支持：{colors_t.shape}")

    # 为鲁棒性：如果颜色范围为 [0,1]，[0,255] 都可处理，使用向量方向(单位向量)比较
    ref_color = np.array([255.0, 255.0, 255.0], dtype=float)
    # normalize
    def safe_normalize(v):
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n = np.maximum(n, 1e-9)
        return v / n

    colors_norm = safe_normalize(colors)
    ref_norm = ref_color / (np.linalg.norm(ref_color) + 1e-12)
    # 计算余弦相似度
    cos_sim = (colors_norm * ref_norm[None, :]).sum(axis=1)  # (N,)
    # mask color
    mask_color = cos_sim >= color_cos_th

    # combine distance + color mask
    candidate_mask = np.logical_and(mask_dist, mask_color)
    candidate_indices = np.nonzero(candidate_mask)[0]
    if candidate_indices.size == 0:
        return torch.tensor(0.0, device=device)

    # 4) 对候选点估计法向(PCA)，仅对候选索引执行 PCA(邻域从整个点集里取)
    points_np = xyz.detach().cpu().numpy()
    # k_normals 不超过点数
    k_for_pca = min(max(3, k_normals), points_np.shape[0])
    normals_est = estimate_normals_pca(points_np, candidate_indices, k=k_for_pca)  # (K,3) numpy

    # 5) 投影候选点到平面，判断是否在矩形内(numpy)
    proj_pts = points_np[candidate_indices] - (d_signed.detach().cpu().numpy()[candidate_indices][:, None] * plane_dict['n'][None, :])
    mask_inrect = _in_rectangle_mask_numpy(proj_pts, corners_np)
    # 最终保留索引(全局索引)
    kept_local_idx = np.nonzero(mask_inrect)[0]
    if kept_local_idx.size == 0:
        return torch.tensor(0.0, device=device)

    kept_indices = candidate_indices[kept_local_idx]  # 全局索引数组
    normals_kept = normals_est[kept_local_idx]  # (K2,3)
    # ensure normals_kept orientation: make them point roughly same hemisphere as plane normal (可选)
    plane_n_np = plane_dict['n']
    # Flip normals so that dot(norm, plane_n) >= 0
    dots = np.sum(normals_kept * plane_n_np[None, :], axis=1)
    flip_mask = dots < 0
    normals_kept[flip_mask] *= -1.0
    dots = np.sum(normals_kept * plane_n_np[None, :], axis=1)  # 更新 dot

    # 6) 计算每点的 angle term 和 distance term，累加并返回 torch scalar
    # 使用 abs(dot) as similarity measure => angle_term = 1 - |dot|
    angle_terms = 1.0 - np.abs(dots)  # (K2,)
    # distances
    d_vals = np.abs(d_signed.detach().cpu().numpy()[kept_indices])  # (K2,)

    # loss per point
    loss_per_point = angle_w * angle_terms + dist_w * d_vals
    total_loss_np = float(np.sum(loss_per_point))

    # 转回 torch.tensor，放回设备
    loss_t = torch.tensor(total_loss_np, dtype=torch.float32, device=device)
    return loss_t


# 提供一个便捷包装，用于直接提供 plane yaml 路径
def structure_loss_from_model_yaml(gaussian_model, plane_yaml_path, params=None):
    plane = load_plane_from_yaml(plane_yaml_path)
    return structure_loss_from_model(gaussian_model, plane, params)