# ==============================================================================
# 代码作用: 猪胸围测量算法原理的 2阶段深度可视化 (局部切片投影拟合 + 完整三维呈现)
#
# 测量逻辑:
#   1. PCA对齐，提取平滑骨架线，定位胸围基准点 Q。
#   2. 截取厚度 10mm 的切片，建立局部正交 2D 坐标系 (u, v)。
#   3. 将 3D 切片点向该切面投影，转化为极坐标 (r, theta)。
#   4. 角度分箱并取 90% 分位数提取外轮廓，使用 CubicSpline 周期性插值。
#   5. 按 2.5° 间隔取 144 个采样点，映射回 3D 计算总长度。
#
# 可视化升级:
#   - 弹窗 1：单独展示切面、局部坐标系、投影点云以及拟合出的平滑闭合椭圆。
#   - 弹窗 2：结合猪体完整点云，展示测围线在三维空间的实际包裹贴合情况。
# ==============================================================================

import open3d as o3d
import numpy as np
import copy
import os
from scipy.interpolate import CubicSpline

# ================= 辅助函数：生成加粗的三维圆柱线段 =================
def create_thick_line(points, radius=2.0, color=[0.0, 0.6, 1.0], closed=False):
    mesh_line = o3d.geometry.TriangleMesh()
    num_points = len(points)
    
    for i in range(num_points):
        if not closed and i == num_points - 1:
            break
            
        p0 = points[i]
        p1 = points[(i + 1) % num_points]
        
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

# ================= 核心骨架与对齐逻辑 =================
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

# ================= 测围算法与双窗可视化逻辑 =================
def process_girth_measurement_and_viz(pcd_path, txt_path, slice_thickness=10.0, point_size=1.5):
    print("加载数据并执行 PCA 对齐...")
    pcd = o3d.io.read_point_cloud(pcd_path)
    kps = load_keypoints_from_txt(txt_path)
    pcd_aligned, kp_aligned = align_pcd_and_keypoints(pcd, kps)
    
    # 统一背景点云颜色
    pcd_aligned.paint_uniform_color([0.15, 0.15, 0.15]) 

    # --- 1. 定位截面与建立局部坐标系 ---
    print("定位胸围基准点 Q 并建立切片坐标系...")
    backbone_pts = extract_smooth_backbone(pcd_aligned, kp_aligned)
    P3 = kp_aligned[2] 
    distances_to_P3 = np.linalg.norm(backbone_pts - P3, axis=1)
    idx_Q = np.argmin(distances_to_P3)
    Q = backbone_pts[idx_Q]

    if idx_Q == 0: tangent = backbone_pts[1] - backbone_pts[0]
    elif idx_Q == len(backbone_pts) - 1: tangent = backbone_pts[-1] - backbone_pts[-2]
    else: tangent = backbone_pts[idx_Q + 1] - backbone_pts[idx_Q - 1]
    tangent = tangent / np.linalg.norm(tangent)

    # 提取有厚度的原始切片点云
    pcd_pts_np = np.asarray(pcd_aligned.points)
    dist_to_plane = np.abs(np.dot(pcd_pts_np - Q, tangent))
    slice_pts = pcd_pts_np[dist_to_plane <= slice_thickness / 2.0]

    if len(slice_pts) == 0: raise ValueError("切片厚度过小，未截取到点云！")

    # 建立 2D 局部坐标系 (u_axis, v_axis)
    Z_axis = np.array([0, 0, 1])
    u_axis = np.cross(Z_axis, tangent)
    u_axis = u_axis / np.linalg.norm(u_axis)
    v_axis = np.cross(tangent, u_axis)
    v_axis = v_axis / np.linalg.norm(v_axis)

    # 计算切片几何中心 C
    C = np.mean(slice_pts, axis=0)

    # --- 2. 切片点向 2D 平面严格投影 ---
    slice_vectors = slice_pts - C
    x_2d = np.dot(slice_vectors, u_axis)
    y_2d = np.dot(slice_vectors, v_axis)
    
    # 构建绝对落在切面上的“投影点云”用于在窗口1中展示
    projected_3d_pts = C + np.outer(x_2d, u_axis) + np.outer(y_2d, v_axis)
    
    proj_pcd = o3d.geometry.PointCloud()
    proj_pcd.points = o3d.utility.Vector3dVector(projected_3d_pts)
    proj_pcd.paint_uniform_color([0.0, 0.8, 1.0]) # 青色表示投影后的纯平切片点

    # --- 3. 极坐标映射与插值平滑 ---
    angles = np.arctan2(y_2d, x_2d)
    radii = np.hypot(x_2d, y_2d)
    angles = np.mod(angles, 2 * np.pi)

    num_bins = 72
    bin_edges = np.linspace(0, 2 * np.pi, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_radii = np.zeros(num_bins)

    for i in range(num_bins):
        mask = (angles >= bin_edges[i]) & (angles < bin_edges[i+1])
        if np.any(mask):
            bin_radii[i] = np.percentile(radii[mask], 90) # 提取 90% 外边缘轮廓
        else:
            bin_radii[i] = np.nan

    valid = ~np.isnan(bin_radii)
    bin_radii[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), bin_radii[valid])

    # 周期性三次样条插值 (完美闭合平滑)
    angles_spline = np.append(bin_centers, bin_centers[0] + 2 * np.pi)
    radii_spline = np.append(bin_radii, bin_radii[0])
    cs = CubicSpline(angles_spline, radii_spline, bc_type='periodic')

    # 每 2.5° 采样一次 = 144 个点
    num_samples = 144
    sample_angles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
    sample_radii = cs(sample_angles)

    # 将 144 个采样点映射回 3D 空间
    sampled_3d_pts = []
    for ang, r in zip(sample_angles, sample_radii):
        pt_3d = C + r * np.cos(ang) * u_axis + r * np.sin(ang) * v_axis
        sampled_3d_pts.append(pt_3d)
    sampled_3d_pts = np.array(sampled_3d_pts)

    # 计算最终胸围
    girth = 0.0
    for i in range(num_samples):
        girth += np.linalg.norm(sampled_3d_pts[(i+1)%num_samples] - sampled_3d_pts[i])

    print(f"\n====================================")
    print(f" >>> 胸围测量结果: {girth:.2f} mm")
    print(f"====================================\n")

    # ================= 构造共同的几何元素 =================
    # 平滑包裹线
    ring_thick_line = create_thick_line(sampled_3d_pts, radius=1.5, color=[1.0, 0.4, 0.7], closed=True)
    # 144 个离散采样点球体
    sample_spheres = []
    for pt in sampled_3d_pts:
        sample_spheres.append(o3d.geometry.TriangleMesh.create_sphere(radius=2.0).translate(pt).paint_uniform_color([1.0, 0.9, 0.0]))

    # ================= 弹出窗口 1：切片与数学投影面剖析 =================
    print(">>> [窗口 1] 正在展示: 投影切面与插值拟合过程 (关闭后进入下一步)...")
    geos_step1 = [proj_pcd, ring_thick_line] + sample_spheres
    
    # 建立局部坐标系显示箭头 (红U, 绿V, 蓝法线)
    R_frame = np.column_stack((u_axis, v_axis, tangent))
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=80.0, origin=[0,0,0])
    frame.rotate(R_frame, center=[0,0,0])
    frame.translate(C)
    geos_step1.append(frame)

    vis1 = o3d.visualization.Visualizer()
    vis1.create_window(window_name="Step 1: Slice Projection & Spline Interpolation", width=1000, height=800)
    for g in geos_step1: vis1.add_geometry(g)
    vis1.get_render_option().background_color = np.array([1.0, 1.0, 1.0])
    vis1.get_render_option().point_size = 3.0
    vis1.run()
    vis1.destroy_window()

    # ================= 弹出窗口 2：完整的三维贴合结果 =================
    print(">>> [窗口 2] 正在展示: 完整 3D 测量结果...")
    geos_step2 = [pcd_aligned, ring_thick_line] + sample_spheres
    
    # 加入骨架和关键点作为解剖学参考
    geos_step2.append(create_thick_line(backbone_pts, radius=2.0, color=[0.0, 0.4, 0.8]))
    geos_step2.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(P3).paint_uniform_color([1, 0, 0])) # P3
    geos_step2.append(o3d.geometry.TriangleMesh.create_sphere(radius=6.0).translate(Q).paint_uniform_color([1, 1, 0]))  # Q

    vis2 = o3d.visualization.Visualizer()
    vis2.create_window(window_name=f"Step 2: Full Body Chest Girth ({girth:.2f}mm)", width=1280, height=720)
    for g in geos_step2: vis2.add_geometry(g)
    vis2.get_render_option().background_color = np.array([1.0, 1.0, 1.0])
    vis2.get_render_option().point_size = point_size
    vis2.run()
    vis2.destroy_window()
    print("测量与可视化流程结束！")

if __name__ == "__main__":
    # ================= 配置区 =================
    TXT_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\关键点坐标.txt"
    PCD_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\20260329_105532_288.pcd"
    
    SLICE_THICKNESS = 10.0  
    POINT_SIZE = 1.0        
    # ==========================================

    try:
        process_girth_measurement_and_viz(
            pcd_path=PCD_PATH, 
            txt_path=TXT_PATH, 
            slice_thickness=SLICE_THICKNESS,
            point_size=POINT_SIZE
        )
    except Exception as e:
        print(f"运行失败: {e}")