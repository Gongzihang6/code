import open3d as o3d
import numpy as np
import copy
import os
from scipy.interpolate import splprep, splev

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

def create_sphere_wireframe(center, radius, color=[1.0, 0.2, 0.8], resolution=24):
    angles = np.linspace(0, 2 * np.pi, resolution)
    cos_a, sin_a = np.cos(angles) * radius, np.sin(angles) * radius
    zrs = np.zeros_like(angles)
    pts = np.vstack((np.vstack((cos_a, sin_a, zrs)).T, 
                     np.vstack((cos_a, zrs, sin_a)).T, 
                     np.vstack((zrs, cos_a, sin_a)).T)) + center
    lines = []
    for j in range(3):
        start = j * resolution
        for i in range(resolution - 1):
            lines.append([start + i, start + i + 1])
        lines.append([start + resolution - 1, start])
    ls = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts), lines=o3d.utility.Vector2iVector(lines))
    ls.colors = o3d.utility.Vector3dVector([color for _ in range(len(lines))])
    return ls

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

def process_measurement_and_viz(pcd, keypoints, step=20.0, radius=40.0, point_size=1.0):
    pcd_aligned, kp_aligned = align_pcd_and_keypoints(pcd, keypoints)
    pcd_aligned.paint_uniform_color([0.1, 0.1, 0.1]) 
    geos = [pcd_aligned]

    # 1. 骨架点与基准线
    for pt in kp_aligned:
        geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=8.0).translate(pt).paint_uniform_color([1, 0, 0]))
    geos.append(create_thick_line(kp_aligned, radius=1.0, color=[1.0, 0.6, 0.6]))

    # 2. 均匀采样
    sampled_pts = []
    for i in range(len(kp_aligned) - 1):
        p_s, p_e = kp_aligned[i], kp_aligned[i+1]
        num = max(2, int(np.ceil(np.linalg.norm(p_e - p_s) / step)))
        for t in np.linspace(0, 1, num, endpoint=(i == len(kp_aligned)-2)):
            sampled_pts.append((1 - t) * p_s + t * p_e)
    
    # 3. KDTree 极值搜索
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_aligned)
    pcd_pts_np = np.asarray(pcd_aligned.points)
    q_pts = []

    for idx, sp in enumerate(sampled_pts):
        [k, idxs, _] = pcd_tree.search_radius_vector_3d(sp, radius)
        if k > 0:
            neighbors = pcd_pts_np[idxs]
            
            # 【优化 1：Y轴窄带约束】限制在中心线左右极小范围内（如 12mm），强行屏蔽尾巴偏移
            y_tolerance = 12.0 
            valid_mask = np.abs(neighbors[:, 1] - sp[1]) < y_tolerance
            valid_neighbors = neighbors[valid_mask]
            
            if len(valid_neighbors) > 0:
                # 【优化 2：Top-K 均值代替绝对最小值】取 Z 最小的 5 个点求平均，消除噪声引起的锯齿
                sorted_by_z = valid_neighbors[np.argsort(valid_neighbors[:, 2])]
                top_k = min(5, len(sorted_by_z))
                best_q = np.mean(sorted_by_z[:top_k], axis=0)
            else:
                # 如果受限区域没点，退化为全局最优
                best_q = neighbors[np.argmin(neighbors[:, 2])]
                
            q_pts.append(best_q)
        else:
            [_, idxs, _] = pcd_tree.search_knn_vector_3d(sp, 1)
            q_pts.append(pcd_pts_np[idxs[0]])
        
        if idx % 3 == 0:
            geos.append(create_sphere_wireframe(sp, radius))

    # 4. 去重截断与丝滑滤波
    q_pts_filtered = [q_pts[0]]
    for pt in q_pts[1:]:
        # 强制舍弃距离过近的点，防止样条曲线打结画圈
        if np.linalg.norm(pt - q_pts_filtered[-1]) > step * 0.4:
            q_pts_filtered.append(pt)
    q_pts_filtered = np.array(q_pts_filtered)

    # 【优化 3：滑动平均滤波】在数学上抹平曲线的微小抖动
    window_size = 5
    if len(q_pts_filtered) > window_size:
        q_pts_smooth = np.zeros_like(q_pts_filtered)
        kernel = np.ones(window_size) / window_size
        for i in range(3):
            # 边缘填充后卷积，保证长度不变且边缘不突变
            padded = np.pad(q_pts_filtered[:, i], (window_size//2, window_size//2), mode='edge')
            q_pts_smooth[:, i] = np.convolve(padded, kernel, mode='valid')
    else:
        q_pts_smooth = q_pts_filtered

    for qp in q_pts_smooth:
        geos.append(o3d.geometry.TriangleMesh.create_sphere(radius=4.5).translate(qp).paint_uniform_color([1, 0.9, 0]))

    # 计算最终体长并生成样条线
    total_len = np.sum(np.linalg.norm(q_pts_smooth[1:] - q_pts_smooth[:-1], axis=1))
    print(f"\n>>> 测量完成！体长: {total_len:.2f} mm")

    try:
        # 因为我们已经做过了数学滤波，适当提高 s 值能让样条表现得更像一条橡皮筋
        tck, u = splprep([q_pts_smooth[:,0], q_pts_smooth[:,1], q_pts_smooth[:,2]], s=len(q_pts_smooth)*2.0)
        smooth_curve_pts = np.vstack(splev(np.linspace(0, 1, 400), tck)).T
        geos.append(create_thick_line(smooth_curve_pts, radius=2.5, color=[0.0, 0.5, 1.0]))
    except Exception as e:
        print(f"平滑降级 ({e})")
        geos.append(create_thick_line(q_pts_smooth, radius=2.5, color=[0.0, 0.5, 1.0]))

    # 5. 可视化
    print("准备启动可视化窗口...")
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Pig Length: {total_len:.2f}mm", width=1280, height=720)
    for g in geos: vis.add_geometry(g)
    
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0]) 
    opt.point_size = point_size  
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    TXT_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\关键点坐标.txt"
    PCD_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\20260329_105532_288.pcd"
    
    STEP_SIZE = 20.0       
    SEARCH_RADIUS = 40.0   
    POINT_SIZE = 1.0       

    try:
        print(f"正在加载数据...")
        kps = load_keypoints_from_txt(TXT_PATH)
        pcd = o3d.io.read_point_cloud(PCD_PATH)
        process_measurement_and_viz(pcd, kps, step=STEP_SIZE, radius=SEARCH_RADIUS, point_size=POINT_SIZE)
    except Exception as e:
        print(f"运行失败: {e}")