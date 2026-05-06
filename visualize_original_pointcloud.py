# ==============================================================================
# 代码作用: 直接可视化原始三维点云与世界坐标系原点坐标轴，并将点云统一着色。
#
# 功能:
#   1. 读取原始点云文件（不进行任何空间位姿、PCA变换或中心化操作）。
#   2. 强制将点云颜色覆盖为偏黑色的纯灰，消除原有颜色的干扰。
#   3. 在绝对空间原点 (0, 0, 0) 生成三维坐标轴指示器。
#   4. 支持通过参数自定义点云的渲染颗粒大小（point_size）和坐标轴的显示长度（axis_size）。
#
# 实现了什么:
#   让你能够最直观地观察原始点云在采集时的真实空间位置、姿态，以及它距离世界坐标系原点有多远，
#   同时通过高对比度的黑灰配色提升视觉清晰度。
#
# 怎么实现的:
#   1. 使用 pcd.paint_uniform_color([0.2, 0.2, 0.2]) 对整个点云进行统一着色。
#   2. 使用 o3d.geometry.TriangleMesh.create_coordinate_frame 创建坐标轴。
#   3. 将原始点云和坐标轴一起传入 O3D 的 Visualizer 渲染器。
#   4. 通过修改 vis.get_render_option().point_size 来控制点的大小。
# ==============================================================================

import open3d as o3d
import numpy as np
import os

def visualize_original_pointcloud(pcd_path, point_size=2.0, axis_size=100.0):
    """
    可视化原始点云与坐标轴
    """
    # 1. 加载点云数据
    if os.path.exists(pcd_path):
        print(f"正在加载原始点云: {pcd_path}")
        pcd = o3d.io.read_point_cloud(pcd_path)
        if pcd.is_empty():
            raise ValueError("点云文件为空或格式不支持！")
        
        # 【修改点】：将读取的真实点云统一涂成偏黑的纯灰色
        pcd.paint_uniform_color([0.2, 0.2, 0.2]) 
        
    else:
        print(f"警告: 找不到点云文件 '{pcd_path}'，正在生成模拟偏置数据进行演示...")
        pcd = o3d.geometry.PointCloud()
        # 生成一个模拟猪点云，并故意给一个很大的偏移量，模拟未经处理的原始传感器数据
        pts = (np.random.rand(10000, 3) - 0.5) * np.array([1200, 300, 200])
        # 偏置：X偏1000，Y偏500，Z偏1200
        pcd.points = o3d.utility.Vector3dVector(pts + np.array([1000, 500, 1200]))
        
        # 【修改点】：模拟数据也涂成偏黑的纯灰色
        pcd.paint_uniform_color([0.2, 0.2, 0.2]) 

    # 2. 生成世界坐标系原点轴
    # size 参数控制了 X/Y/Z 三个轴向外延伸的长度
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=axis_size, origin=[0, 0, 0]
    )

    # 3. 初始化渲染器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Original Point Cloud Visualization", width=1280, height=720)

    # 将几何体加入场景
    vis.add_geometry(pcd)
    vis.add_geometry(coordinate_frame)

    # 4. 获取渲染选项并设置动态参数
    opt = vis.get_render_option()
    opt.background_color = np.asarray([1.0, 1.0, 1.0]) # 纯白背景
    opt.point_size = point_size                        # 设置点云颗粒大小

    # 控制台提示信息
    print("\n=========================================")
    print(f"当前渲染参数:")
    print(f" -> 点云颜色: 偏黑色 (RGB: [0.2, 0.2, 0.2])")
    print(f" -> 点云大小 (Point Size): {point_size}")
    print(f" -> 坐标轴长度 (Axis Size): {axis_size}")
    print("-----------------------------------------")
    print("坐标轴颜色说明：")
    print(" [红色] = X 轴正方向")
    print(" [绿色] = Y 轴正方向")
    print(" [蓝色] = Z 轴正方向")
    print("=========================================\n")

    # 启动交互窗口
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # ================= 核心配置区 =================
    # 你的猪原始点云路径
    PCD_FILE_PATH = r"F:\Gongzihang\2026\data\KeyPointData\20260329_105410_942\20260329_105410_942.pcd"

    # 【参数 1】控制点云中每个点的显示大小（推荐范围 1.0 ~ 5.0）
    POINT_SIZE = 1.0   
    
    # 【参数 2】控制坐标轴的长度
    # 如果你的点云单位是毫米，猪离原点可能有一两千毫米远，建议把这个轴调大一点（比如 300~500）
    AXIS_SIZE = 300.0  
    # ==============================================

    try:
        visualize_original_pointcloud(
            pcd_path=PCD_FILE_PATH, 
            point_size=POINT_SIZE, 
            axis_size=AXIS_SIZE
        )
    except Exception as e:
        print(f"运行失败: {e}")
