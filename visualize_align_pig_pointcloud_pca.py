# ==============================================================================
# 代码作用: 将三维猪点云数据进行基于PCA的空间姿态对齐，并在纯白背景下以偏黑色渲染点云。
#
# 功能:
#   1. 读取真实三维点云数据（或在缺失时自动生成模拟数据）。
#   2. 利用主成分分析 (PCA) 算法对点云进行空间位姿校正。
#   3. 将点云渲染颜色修改为偏黑色，并将可视化窗口背景设置为纯白色。
#   4. 渲染对齐后的点云和世界坐标系，支持自由调整点大小和坐标轴尺寸。
#
# 实现了什么:
#   - 空间解算：使得猪的体长（最大分布）、体高（次大分布）、体宽（最小分布）严格对齐到 X、Z、Y 轴。
#   - 显示优化：应用了高对比度的“白底黑点”视觉方案，消除环境光和原点云颜色的干扰，突出几何轮廓。
#
# 怎么实现的:
#   1. 姿态对齐: 通过点云去中心化后计算协方差矩阵，提取特征值与特征向量；按特征值降序提取主方向，并通过叉乘（Z × X = Y）保证右手坐标系，最后构造旋转矩阵应用变换。
#   2. 点云着色: 调用 pcd.paint_uniform_color([0.2, 0.2, 0.2]) 将点云全局赋予深灰色（偏黑）。
#   3. 背景控制: 获取 Open3D 的可视化渲染选项 render_option，将其 background_color 属性赋值为 [1.0, 1.0, 1.0] 以实现纯白背景。
# ==============================================================================

import open3d as o3d
import numpy as np
import copy

def align_pig_pointcloud_pca(pcd):
    """
    使用PCA对猪的点云进行空间对齐
    """
    # 深拷贝点云，避免直接修改原始对象
    pcd_aligned = copy.deepcopy(pcd)
    points = np.asarray(pcd_aligned.points)
    
    # 1. 计算质心并获取去中心化的坐标
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid

    # 2. 计算协方差矩阵
    cov_matrix = np.cov(centered_points, rowvar=False)

    # 3. 求解特征值和特征向量并降序排序
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors_sorted = eigenvectors[:, sorted_indices]

    # 4. 提取主成分方向并构建正交的新坐标轴
    v1 = eigenvectors_sorted[:, 0]        # 最大方差方向：体长 (X轴)
    v2 = eigenvectors_sorted[:, 1]        # 次大方差方向：体高 (Z轴)
    v3_new = np.cross(v2, v1)             # 叉乘保证右手系：体宽 (Y轴)

    # 5. 构造旋转矩阵 R
    R = np.vstack((v1, v3_new, v2))

    # 6. 应用位姿变换：先平移到原点，然后绕原点旋转
    pcd_aligned.translate(-centroid)
    pcd_aligned.rotate(R, center=(0, 0, 0))

    return pcd_aligned

def visualize_pointcloud(pcd, point_size=2.0, axis_size=1.0):
    """
    可视化点云和坐标轴
    """
    # 创建原点坐标轴网格：红色(X), 绿色(Y), 蓝色(Z)
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=axis_size, origin=[0, 0, 0]
    )

    # 初始化可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Pig Point Cloud PCA Alignment", width=1280, height=720)

    vis.add_geometry(pcd)
    vis.add_geometry(coordinate_frame)

    # 获取渲染选项并自定义显示参数
    render_option = vis.get_render_option()
    render_option.point_size = point_size
    
    # 【修改点 1】将背景颜色设置为纯白 (RGB: 1.0, 1.0, 1.0)
    render_option.background_color = np.asarray([1.0, 1.0, 1.0]) 

    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # ================= 参数配置区 =================
    POINT_CLOUD_PATH = r"F:\Gongzihang\2026\data\PigDataExtract\body\20260329_105410_942\20260329_105410_942.pcd"
    POINT_SIZE = 2.0                             # 点云颗粒大小
    AXIS_SIZE = 300.0                             # 坐标轴长度 
    # ==============================================

    print(f"尝试读取点云文件: {POINT_CLOUD_PATH} ...")
    
    try:
        pcd = o3d.io.read_point_cloud(POINT_CLOUD_PATH)
        if pcd.is_empty():
            raise ValueError("文件为空或不存在")
    except Exception as e:
        print(f"读取真实点云失败 ({e})。自动生成模拟数据...")
        
        # 模拟生成长方体点云
        np.random.seed(42)
        points = (np.random.rand(15000, 3) - 0.5) * np.array([150, 40, 70])
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # 随机打乱姿态以验证 PCA
        R_random = pcd.get_rotation_matrix_from_xyz((np.pi/4, np.pi/3, -np.pi/6))
        pcd.rotate(R_random, center=(0,0,0)).translate((100, -200, 50))

    # 【修改点 2】将所有点统一涂成偏黑色/深灰色 (RGB: 0.2, 0.2, 0.2)
    # 相比纯黑 (0,0,0)，保留一点灰度在光照下立体感会更好
    pcd.paint_uniform_color([0.1, 0.1, 0.1])

    print(f"点云准备完毕，数量: {len(pcd.points)} 个点")

    # 执行 PCA 姿态对齐
    print("正在进行 PCA 特征提取与空间对齐...")
    aligned_pcd = align_pig_pointcloud_pca(pcd)

    # 启动渲染
    print("打开可视化窗口 (红:体长X | 绿:体宽Y | 蓝:体高Z)...")
    visualize_pointcloud(aligned_pcd, point_size=POINT_SIZE, axis_size=AXIS_SIZE)