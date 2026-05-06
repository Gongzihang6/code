# ==============================================================================
# 代码作用: 基于 RANSAC 地面拟合的猪体高自动测量与三维可视化。
#
# 测量逻辑:
#   1. PCA对齐并提取平滑背部骨架线，定位到距离 P2 最近的基准点 Q。
#   2. 提取点云中 Z 坐标值最大的前 5% 的点作为“地面候选点”。
#   3. 对候选点使用 RANSAC 算法拟合数学平面，并校验法向量与 Z 轴夹角不超过 10°。
#   4. 计算基准点 Q 向拟合地面的数学投影点 Q_proj。
#   5. Q 与 Q_proj 之间的垂直欧氏距离即为“绝对体高”。
# ==============================================================================

import open3d as o3d
import numpy as np
import copy
import os

# ================= 辅助函数：生成加粗的三维圆柱线段 =================
def create_thick_line(points, radius=2.0, color=[0.0, 0.6, 1.0]):
    mesh_line = o3d.geometry.TriangleMesh()
    for i in range(len(points) - 1):
        p0 = points[i]
        p1 = points[i+1]
        vec = p1 - p0
        height = np.linalg.norm(vec)
        if height < 1e-4: continue

        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)
        cyl.paint_uniform_color(color)

        vec = vec / height
        z_axis = np.array([0, 0, 1])
        v = np.cross(z_axis, vec)
        c = np.dot(z_axis, vec)
        s = np.linalg.norm(v)
        
        if s < 1e-6:
            if c < 0: 
                R = o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0])
                cyl.rotate(R, center=(0,0,0))
        else:
            skew_v = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + skew_v + np.dot(skew_v, skew_v) * ((1 - c) / (s ** 2))
            cyl.rotate(R, center=(0,0,0))

        cyl.translate((p0 + p1) / 2.0)
        mesh_line += cyl
    return mesh_line

def create_plane_mesh(plane_model, bounds_min, bounds_max, color=[0.2, 0.8, 0.2]):
    """生成用于可视化地面的半透明网格平面（已修复双面可见问题）"""
    A, B, C, D = plane_model
    # 根据点云的 X, Y 边界生成平面的四个角点
    padding = 150.0
    x_min, x_max = bounds_min[0] - padding, bounds_max[0] + padding
    y_min, y_max = bounds_min[1] - padding, bounds_max[1] + padding

    # 根据平面方程 Z = -(Ax + By + D) / C 计算四个角点的 Z 坐标
    p1 = [x_min, y_min, -(A * x_min + B * y_min + D) / C]
    p2 = [x_max, y_min, -(A * x_max + B * y_min + D) / C]
    p3 = [x_max, y_max, -(A * x_max + B * y_max + D) / C]
    p4 = [x_min, y_max, -(A * x_min + B * y_max + D) / C]

    vertices = o3d.utility.Vector3dVector([p1, p2, p3, p4])
    
    # 【核心修复】：同时构建正面和反面的三角形
    triangles = o3d.utility.Vector3iVector([
        [0, 1, 2], [0, 2, 3],  # 正面三角形 (顶点顺序: 0->1->2, 0->2->3)
        [0, 2, 1], [0, 3, 2]   # 反面三角形 (顶点顺序相反: 0->2->1, 0->3->2)
    ])
    
    mesh = o3d.geometry.TriangleMesh(vertices, triangles)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    
    return mesh

# ================= 核心逻辑区 =================
def load_keypoints_from_txt(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到关键点文件: {file_path}")
    return np.loadtxt(file_path, delimiter=',')

def align_pcd_and_keypoints(pcd, keypoints):
    pcd_aligned = copy.deepcopy(pcd)
    points = np.asarray(pcd_aligned.points)
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid

    cov_matrix = np.cov(centered_points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors_sorted = eigenvectors[:, sorted_indices]

    v1, v2 = eigenvectors_sorted[:, 0], eigenvectors_sorted[:, 1]
    R = np.vstack((v1, np.cross(v2, v1), v2))

    pcd_aligned.translate(-centroid)
    pcd_aligned.rotate(R, center=(0, 0, 0))
    keypoints_aligned = (R @ (keypoints - centroid).T).T
    return pcd_aligned, keypoints_aligned

def extract_smooth_backbone(pcd, keypoints, step=20.0, radius=35.0):
    """复用：提取平滑背部骨架线"""
    sampled_pts = []
    for i in range(len(keypoints) - 1):
        p_s, p_e = keypoints[i], keypoints[i+1]
        num = max(2, int(np.ceil(np.linalg.norm(p_e - p_s) / step)))
        for t in np.linspace(0, 1, num, endpoint=(i == len(keypoints)-2)):
            sampled_pts.append((1 - t) * p_s + t * p_e)
            
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    pcd_pts_np = np.asarray(pcd.points)
    q_pts = []

    for sp in sampled_pts:
        [k, idxs, _] = pcd_tree.search_radius_vector_3d(sp, radius)
        if k > 0:
            neighbors = pcd_pts_np[idxs]
            valid_mask = np.abs(neighbors[:, 1] - sp[1]) < 12.0 
            valid_neighbors = neighbors[valid_mask]
            if len(valid_neighbors) > 0:
                sorted_by_z = valid_neighbors[np.argsort(valid_neighbors[:, 2])]
                best_q = np.mean(sorted_by_z[:min(5, len(sorted_by_z))], axis=0)
            else:
                best_q = neighbors[np.argmin(neighbors[:, 2])]
            q_pts.append(best_q)
        else:
            [_, idxs, _] = pcd_tree.search_knn_vector_3d(sp, 1)
            q_pts.append(pcd_pts_np[idxs[0]])

    q_pts_filtered = [q_pts[0]]
    for pt in q_pts[1:]:
        if np.linalg.norm(pt - q_pts_filtered[-1]) > step * 0.4:
            q_pts_filtered.append(pt)
    q_pts_filtered = np.array(q_pts_filtered)

    window_size = 5
    if len(q_pts_filtered) > window_size:
        q_pts_smooth = np.zeros_like(q_pts_filtered)
        kernel = np.ones(window_size) / window_size
        for i in range(3):
            padded = np.pad(q_pts_filtered[:, i], (window_size//2, window_size//2), mode='edge')
            q_pts_smooth[:, i] = np.convolve(padded, kernel, mode='valid')
        return q_pts_smooth
    return q_pts_filtered

def process_height_measurement_and_viz(pcd_path, txt_path, top_ratio=0.05, point_size=1.5):
    print("加载数据并执行 PCA 对齐...")
    pcd = o3d.io.read_point_cloud(pcd_path)
    kps = load_keypoints_from_txt(txt_path)
    pcd_aligned, kp_aligned = align_pcd_and_keypoints(pcd, kps)
    
    # 统一化背景点云颜色
    pcd_aligned.paint_uniform_color([0.2, 0.2, 0.2]) 
    geos = [pcd_aligned]

    # --- 1. 提取骨架线与定位点 Q ---
    print("定位肩部基准点 Q...")
    backbone_pts = extract_smooth_backbone(pcd_aligned, kp_aligned)
    geos.append(create_thick_line(backbone_pts, radius=2.0, color=[0.0, 0.4, 0.8]))

    P2 = kp_aligned[1]
    distances_to_P2 = np.linalg.norm(backbone_pts - P2, axis=1)
    Q = backbone_pts[np.argmin(distances_to_P2)]
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(Q).paint_uniform_color([1, 1, 0])) # 亮黄色 Q 点

    # --- 2. 提取地面候选点 (最大Z值的前 5%) ---
    print(f"正在提取 Z 坐标最大前 {top_ratio*100}% 的点作为地面候选...")
    pts_np = np.asarray(pcd_aligned.points)
    z_coords = pts_np[:, 2]
    
    # 获取按 Z 排序的索引
    sorted_indices = np.argsort(z_coords)
    threshold_idx = int(len(z_coords) * (1.0 - top_ratio))
    candidate_indices = sorted_indices[threshold_idx:]
    candidate_pts = pts_np[candidate_indices]

    # 可视化候选点 (深蓝色)
    candidate_pcd = o3d.geometry.PointCloud()
    candidate_pcd.points = o3d.utility.Vector3dVector(candidate_pts)
    candidate_pcd.paint_uniform_color([0.0, 0.4, 1.0])
    geos.append(candidate_pcd)

    # --- 3. RANSAC 拟合地面与约束校验 ---
    print("使用 RANSAC 拟合平面并校验角度约束...")
    best_plane = None
    best_inliers = None
    max_retries = 500
    
    for attempt in range(max_retries):
        # 距离阈值设为 15mm 左右比较符合粗糙地面
        plane_model, inliers = candidate_pcd.segment_plane(distance_threshold=10.0, ransac_n=3, num_iterations=1000)
        A, B, C, D = plane_model
        
        # 校验平面法向量与 Z 轴 [0,0,1] 的夹角
        normal = np.array([A, B, C])
        normal = normal / np.linalg.norm(normal)
        cos_theta = np.abs(normal[2]) # Z轴的点积就是 |C|
        angle_deg = np.degrees(np.arccos(cos_theta))
        
        print(f"  [尝试 {attempt+1}] 拟合平面法向与Z轴夹角: {angle_deg:.2f}°")
        
        if angle_deg <= 10.0:
            best_plane = plane_model
            best_inliers = inliers
            break
        else:
            # 如果不符合要求，把这些错误的内点删掉，重新拟合
            print("  -> 夹角超过 10° 限制，剔除当前平面点并重试...")
            candidate_pcd = candidate_pcd.select_by_index(inliers, invert=True)
            if len(candidate_pcd.points) < 100:
                break

    if best_plane is None:
        raise ValueError("RANSAC 无法拟合出符合 <10° 约束的水平地面，请检查点云姿态或增加 top_ratio！")

    # ==============================================================
    # 【新增功能：手动调整平面 Z 轴高度】
    # z_offset_mm 为正数表示 Z 坐标变大（往下移），负数表示 Z 坐标变小（往上移）
    # 例如：想往下移动 5cm，就是 +50.0
    z_offset_mm = 30.0  
    
    A, B, C, D = best_plane
    # 应用平移公式 D_new = D - C * offset
    D_new = D - (C * z_offset_mm)
    best_plane = (A, B, C, D_new)
    
    print(f"  [手动微调] 地面已沿 Z 轴强制平移 {z_offset_mm} mm。")
    # ==============================================================


    # 可视化最终的 RANSAC 内点 (亮绿色)
    inlier_pcd = candidate_pcd.select_by_index(best_inliers)
    inlier_pcd.paint_uniform_color([0.0, 1.0, 0.0])
    # 增加点云球，让内点更显眼
    for pt in np.asarray(inlier_pcd.points)[::5]: # 每隔5个点画一个球避免卡顿
        geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=3.0).translate(pt).paint_uniform_color([0.0, 1.0, 0.0]))

    # 可视化地面平面网格 (浅绿色)
    bounds_min = np.min(pts_np, axis=0)
    bounds_max = np.max(pts_np, axis=0)
    geos.append(create_plane_mesh(best_plane, bounds_min, bounds_max, color=[0.3, 0.8, 0.3]))

    # --- 4. 计算垂直投影距离 (体高) ---
    A, B, C, D = best_plane
    normal = np.array([A, B, C])
    normal = normal / np.linalg.norm(normal) # 归一化法向量
    
    # 确保法向量指向上方（向着 Q 点的方向）
    if np.dot(normal, np.array([0, 0, -1])) > 0: # 假定Z正方向向下
        normal = -normal
        
    # 点到平面的距离公式: d = |Ax0 + By0 + Cz0 + D| / |n|
    distance = np.abs(np.dot(normal, Q) + D / np.linalg.norm([A, B, C]))
    
    # 计算 Q 在平面上的严格正交投影点 Q_proj
    # 平面方程: n·P + D' = 0 (其中 D' = D/|n|)
    D_norm = D / np.linalg.norm([A, B, C])
    Q_proj = Q - (np.dot(normal, Q) + D_norm) * normal

    print(f"\n====================================")
    print(f" >>> 肩部体高测量结果: {distance:.2f} mm")
    print(f"====================================\n")

    # --- 5. 可视化测量尺 ---
    # 投影落点可视化 (红色大球)
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(Q_proj).paint_uniform_color([1.0, 0.0, 0.0]))
    
    # 贯穿上下的红色体高测量线
    geos.append(create_thick_line([Q, Q_proj], radius=3.5, color=[1.0, 0.2, 0.2]))

    # --- 启动渲染 ---
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Pig Body Height: {distance:.2f}mm", width=1280, height=720)
    for g in geos:
        vis.add_geometry(g)
    
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0]) # 白底
    opt.point_size = point_size 
    
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # ================= 配置区 =================
    TXT_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\关键点坐标.txt"
    PCD_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\20260329_105532_288.pcd"
    
    TOP_Z_RATIO = 0.05     # 选取 Z 最大的前 5% 作为候选点
    POINT_SIZE = 1.0        # 整体点云颗粒大小
    # ==========================================

    try:
        process_height_measurement_and_viz(
            pcd_path=PCD_PATH, 
            txt_path=TXT_PATH, 
            top_ratio=TOP_Z_RATIO,
            point_size=POINT_SIZE
        )
    except Exception as e:
        print(f"运行失败: {e}")
