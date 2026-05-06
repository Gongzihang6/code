# ==============================================================================
# 代码作用: 针对缺失腹部的残缺猪点云，使用“切片积分法”计算体积和表面积。
#
# 核心逻辑:
#   1. PCA 对齐：将猪的体长严格对齐到 X 轴。
#   2. 切片分割：沿 X 轴以固定步长（如 10mm）将点云切成若干 2D 薄片。
#   3. 2D 凸包修补：对每个薄片的 (Y, Z) 坐标求二维凸包，合理“脑补”出底部的直线肚皮。
#   4. 微元累加：体积 = Sum(2D面积 * 厚度)；表面积 = Sum(2D周长 * 厚度)。
# ==============================================================================

import open3d as o3d
import numpy as np
import copy
import os
from scipy.spatial import ConvexHull

def align_pig_pca(pcd):
    """复用 PCA 逻辑，确保猪体长对齐到 X 轴"""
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
    return pcd_aligned

def calculate_volume_by_slicing(pcd_path, slice_thickness=10.0):
    print(f"正在加载点云数据: {pcd_path} ...")
    if not os.path.exists(pcd_path):
        raise FileNotFoundError(f"找不到点云文件: {pcd_path}")
        
    pcd = o3d.io.read_point_cloud(pcd_path)
    if pcd.is_empty():
        raise ValueError("点云为空！")

    print("执行 PCA 空间对齐...")
    pcd_aligned = align_pig_pca(pcd)
    
    # 获取点云边界
    pts = np.asarray(pcd_aligned.points)
    min_x = np.min(pts[:, 0])
    max_x = np.max(pts[:, 0])

    print(f"沿体长方向(X轴)切割，切片厚度: {slice_thickness} mm...")
    
    total_volume = 0.0
    total_surface_area = 0.0
    
    # 用于可视化的几何体集合
    geometries = []
    
    # 背景点云调暗
    pcd_aligned.paint_uniform_color([0.2, 0.2, 0.2])
    geometries.append(pcd_aligned)

    # 从头到尾遍历切片
    curr_x = min_x
    valid_slices = 0
    
    while curr_x < max_x:
        # 提取当前厚度区间内的点
        mask = (pts[:, 0] >= curr_x) & (pts[:, 0] < curr_x + slice_thickness)
        slice_pts = pts[mask]
        
        # 至少需要 3 个点才能构成 2D 凸包
        if len(slice_pts) >= 3:
            # 降维到 Y-Z 平面
            pts_2d = slice_pts[:, 1:3]
            
            try:
                # 计算 2D 凸包
                hull = ConvexHull(pts_2d)
                
                # 在 scipy 的 ConvexHull 中：
                # 2D 点集的 hull.volume 代表【面积】
                # 2D 点集的 hull.area 代表【周长】
                slice_area = hull.volume  
                slice_perimeter = hull.area
                
                # 累加微元
                total_volume += slice_area * slice_thickness
                total_surface_area += slice_perimeter * slice_thickness
                valid_slices += 1
                
                # --- 生成可视化的“肋骨”线框 ---
                # 获取凸包外围顶点的索引，并闭合
                hull_indices = np.append(hull.vertices, hull.vertices[0])
                hull_pts_2d = pts_2d[hull_indices]
                
                # 还原到 3D 空间（取当前切片中心的 X 坐标）
                center_x = curr_x + slice_thickness / 2.0
                hull_pts_3d = np.column_stack((np.full(len(hull_pts_2d), center_x), hull_pts_2d))
                
                # 创建线条网格
                lines = [[i, i+1] for i in range(len(hull_pts_3d)-1)]
                line_set = o3d.geometry.LineSet(
                    points=o3d.utility.Vector3dVector(hull_pts_3d),
                    lines=o3d.utility.Vector2iVector(lines)
                )
                # 涂成高科技荧光绿
                line_set.colors = o3d.utility.Vector3dVector([[0.0, 1.0, 0.5] for _ in lines])
                geometries.append(line_set)
                
            except Exception:
                # 极少数情况下点共线会导致凸包计算失败，直接跳过这一极薄的切片
                pass
                
        curr_x += slice_thickness

    # 单位换算
    volume_liters = total_volume / 1_000_000.0  
    area_m2 = total_surface_area / 1_000_000.0  

    print(f"\n====================================")
    print(f" 🐷 切片微元法几何测量结果:")
    print(f" -> 有效切片数: {valid_slices} 片")
    print(f" -> 估算表面积: {total_surface_area:,.2f} mm²  (约 {area_m2:.4f} m²)")
    print(f" -> 估算体  积: {total_volume:,.2f} mm³  (约 {volume_liters:.2f} 升/L)")
    print(f"====================================\n")

    # 启动渲染
    print("启动 3D 可视化窗口...")
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Pig Volume Estimation ({volume_liters:.2f} L)", width=1280, height=720)
    
    for g in geometries:
        vis.add_geometry(g)
        
    opt = vis.get_render_option()
    opt.background_color = np.array([0.1, 0.1, 0.1]) # 深色背景凸显荧光线条
    opt.point_size = 1.0
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    PCD_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105532_288\20260329_105532_288.pcd"
    
    # 切片厚度：越小精度越高，但也越容易受局部噪点影响。10mm~20mm 通常是很好的平衡
    SLICE_THICKNESS = 1.0  

    try:
        calculate_volume_by_slicing(PCD_PATH, slice_thickness=SLICE_THICKNESS)
    except Exception as e:
        print(f"程序运行失败: {e}")