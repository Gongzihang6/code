# ==============================================================================
# 代码作用: 基于局部切片投影的猪体宽自动测量与三维可视化。
#
# 测量逻辑:
#   1. PCA对齐并提取平滑背部骨架线（复用体长逻辑）。
#   2. 在骨架线上寻找到距离 P2 (肩部关键点) 最近的点作为测量定位点 Q。
#   3. 计算 Q 点处骨架线的切线方向向量 (Tangent)。
#   4. 以 Q 为中心，法向量为切线方向，截取指定厚度 (如 10mm) 的切片点云。
#   5. 利用叉乘 (Z轴 × 切线) 计算出严格垂直于脊柱的“水平体宽方向”。
#   6. 遍历切片点云，将其投影到“体宽方向”上，找到正负极值点 a_i 和 a_j。
#   7. 两点之间的距离即为体宽。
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

# ================= 核心逻辑区 =================
def load_keypoints_from_txt(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到关键点文件: {file_path}")
    return np.loadtxt(file_path, delimiter=',')

def align_pcd_and_keypoints(pcd, keypoints):
    """PCA 空间对齐"""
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
    """提取平滑背部骨架线 (复用你的抗锯齿逻辑)"""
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
            valid_mask = np.abs(neighbors[:, 1] - sp[1]) < 12.0 # Y轴窄带约束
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

    # 距离截断与滑动平均平滑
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

def process_width_measurement_and_viz(pcd_path, txt_path, slice_thickness=15.0, point_size=1.5):
    print("加载数据并执行 PCA 对齐...")
    pcd = o3d.io.read_point_cloud(pcd_path)
    kps = load_keypoints_from_txt(txt_path)
    pcd_aligned, kp_aligned = align_pcd_and_keypoints(pcd, kps)
    
    # 将背景点云调暗为深灰色
    pcd_aligned.paint_uniform_color([0.15, 0.15, 0.15]) 
    geos = [pcd_aligned]

    # --- 1. 提取骨架线 ---
    print("提取平滑骨架线...")
    backbone_pts = extract_smooth_backbone(pcd_aligned, kp_aligned)
    geos.append(create_thick_line(backbone_pts, radius=2.0, color=[0.0, 0.4, 0.8])) # 暗蓝色骨架

    # --- 2. 确定测量定位点 Q ---
    P2 = kp_aligned[1] # 肩部关键点
    # 找到骨架线上距离 P2 最近的点作为 Q
    distances_to_P2 = np.linalg.norm(backbone_pts - P2, axis=1)
    idx_Q = np.argmin(distances_to_P2)
    Q = backbone_pts[idx_Q]

    # 可视化 P2 (红色) 和 Q (亮黄色)
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(P2).paint_uniform_color([1, 0, 0]))
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(Q).paint_uniform_color([1, 1, 0]))

    # --- 3. 计算切线方向与垂直切片 ---
    print(f"正在以 Q 点进行垂直切片 (厚度: {slice_thickness}mm)...")
    # 用前后点的差分近似切线方向
    if idx_Q == 0:
        tangent = backbone_pts[1] - backbone_pts[0]
    elif idx_Q == len(backbone_pts) - 1:
        tangent = backbone_pts[-1] - backbone_pts[-2]
    else:
        tangent = backbone_pts[idx_Q + 1] - backbone_pts[idx_Q - 1]
    
    tangent = tangent / np.linalg.norm(tangent)

    # 提取切片点云：所有点到平面 (法向量为tangent) 的距离 < thickness / 2
    pcd_pts_np = np.asarray(pcd_aligned.points)
    # 向量投影：|(P - Q) · tangent|
    dist_to_plane = np.abs(np.dot(pcd_pts_np - Q, tangent))
    slice_indices = np.where(dist_to_plane <= slice_thickness / 2.0)[0]
    slice_pts = pcd_pts_np[slice_indices]

    if len(slice_pts) == 0:
        raise ValueError("切片厚度过小或点云缺失，未截取到任何切片点！")

    # 可视化：把切片区域的点云提取出来，涂成显眼的高亮青绿色
    slice_pcd = o3d.geometry.PointCloud()
    slice_pcd.points = o3d.utility.Vector3dVector(slice_pts)
    slice_pcd.paint_uniform_color([0.0, 1.0, 0.8])
    geos.append(slice_pcd)

        # --- 4. 投影寻找最大体宽点 a_i 和 a_j (增加高度约束与水平卡尺法) ---
    # 定义体宽投影方向：绝对水平的体宽方向
    Z_axis = np.array([0, 0, 1])
    width_direction = np.cross(Z_axis, tangent)
    width_direction = width_direction / np.linalg.norm(width_direction)

    # 【优化 1：Z轴高度带约束】
    # 猪的肩宽通常在脊柱下方不远处。过滤掉切片中太靠下（如肚子/腿）的点
    # 假设 Q 点是脊柱，我们只在 Q 点向上 30mm，向下 150mm 的范围内寻找最宽处
    z_tolerance_up = 300.0    
    z_tolerance_down = 1500.0 
    
    valid_z_mask = (slice_pts[:, 2] <= Q[2] + z_tolerance_up) & (slice_pts[:, 2] >= Q[2] - z_tolerance_down)
    filtered_slice_pts = slice_pts[valid_z_mask]
    
    # 防止过滤参数设置过严导致找不到点，加个安全垫
    if len(filtered_slice_pts) < 10: 
        print("警告: Z轴高度约束过严，使用全部切片点...")
        filtered_slice_pts = slice_pts

    # 将过滤后的点向 width_direction 投影
    projections = np.dot(filtered_slice_pts - Q, width_direction)
    
    # 找到正负方向投影距离最大的两个原始点
    idx_max = np.argmax(projections)
    idx_min = np.argmin(projections)
    a_max_raw = filtered_slice_pts[idx_max]
    a_min_raw = filtered_slice_pts[idx_min]
    
    # 体宽计算保持不变
    body_width = projections[idx_max] - projections[idx_min]
    print(f"\n====================================")
    print(f" >>> 肩部体宽测量结果: {body_width:.2f} mm")
    print(f"====================================\n")

    # --- 5. 可视化测量结果 ---
    # 【优化 2：绝对水平卡尺法生成测量线】
    # 我们不再直接连接 a_max_raw 和 a_min_raw，而是构造一条完美的水平线
    # 取两个原始极值点的平均高度，让测量线在这个高度上水平穿过
    avg_z = (a_max_raw[2] + a_min_raw[2]) / 2.0
    
    # 基于 Q 点、水平方向向量和最大投影距离，推导出理想的端点坐标
    a_max_ideal = Q + width_direction * projections[idx_max]
    a_min_ideal = Q + width_direction * projections[idx_min]
    
    # 强制让它们的高度和X轴位置一致，消除斜率
    a_max_ideal[2] = avg_z
    a_min_ideal[2] = avg_z
    # (如果切片有厚度，原始点的 X/Y 也可能有微小偏差，直接使用 ideal 点可确保与脊柱切线绝对垂直)

    # 标记找到的原始极值点 (用小一点的实心球表示真实的表皮点)
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=3.0).translate(a_max_raw).paint_uniform_color([0.5, 0.0, 0.5]))
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=3.0).translate(a_min_raw).paint_uniform_color([0.5, 0.0, 0.5]))
    
    # 标记理想的卡尺端点并画线 (用紫红色)
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=5.0).translate(a_max_ideal).paint_uniform_color([1.0, 0.0, 1.0]))
    geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=5.0).translate(a_min_ideal).paint_uniform_color([1.0, 0.0, 1.0]))
    geos.append(create_thick_line([a_min_ideal, a_max_ideal], radius=3.0, color=[1.0, 0.2, 0.6]))


    # --- 启动渲染 ---
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Pig Shoulder Width: {body_width:.2f}mm", width=1280, height=720)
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
    
    SLICE_THICKNESS = 15.0  # 切片厚度 (mm)：建议 10~20，太小了点不够，太大了非截面误差大
    POINT_SIZE = 1.5        # 整体点云颗粒大小
    # ==========================================

    try:
        process_width_measurement_and_viz(
            pcd_path=PCD_PATH, 
            txt_path=TXT_PATH, 
            slice_thickness=SLICE_THICKNESS,
            point_size=POINT_SIZE
        )
    except Exception as e:
        print(f"运行失败: {e}")