import pandas as pd
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap  # 用于制作自定义渐变
import utils_vis

# 配置
# CSV 文件路径
csv_path = r"D:\PointCloud\DataSet\交通锥和人\交通锥和人\大锥4米\C32_v3.0.0_2025-12-15-16-37_5Frame.csv"

# 距离过滤范围 (米)
MIN_DIST = 0.3
MAX_DIST = 18.0

# 交通锥目标高度 (米)
# 大锥建议 0.80，小锥建议 0.45
TARGET_CONE_HEIGHT = 0.8


def main():
    print(f"正在读取文件: {csv_path}")
    print(f"颜色方案: 底绿 -> 中蓝 -> 顶红")

    try:
        # 1. 读取数据
        df = pd.read_csv(csv_path)
        points = df.iloc[:, 2:5].to_numpy().astype(np.float64)

        # 2. 距离过滤
        dists = np.linalg.norm(points, axis=1)
        mask_dist = (dists > MIN_DIST) & (dists < MAX_DIST)
        points = points[mask_dist]

        if points.shape[0] == 0:
            print("错误：范围内没有点。")
            return

        # 锁定地面高度
        z_values = points[:, 2]

        # 使用直方图众数法找地面
        counts, bin_edges = np.histogram(z_values, bins=100)
        max_idx = np.argmax(counts)
        ground_z_peak = (bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2
        print(f"锁定地面高度: {ground_z_peak:.3f} 米 (显示为绿色)")

        # 定义关键颜色节点：0.0=绿, 0.5=蓝, 1.0=红
        colors_list = [
            (0.0, 1.0, 0.0),  # 起始：纯绿 (Green)
            (0.0, 0.0, 1.0),  # 中间：纯蓝 (Blue)
            (1.0, 0.0, 0.0)  # 结束：纯红 (Red)
        ]
        # 创建渐变色盘
        custom_cmap = LinearSegmentedColormap.from_list("GreenBlueRed", colors_list)

        # 应用颜色
        # 归一化高度：
        # 地面(0) -> 绿色
        # 半山腰(0.5) -> 蓝色
        # 锥顶(1.0) -> 红色
        norm_z = (z_values - ground_z_peak) / TARGET_CONE_HEIGHT

        # 截断：低于地面的全是绿，高于锥顶的全是红
        norm_z_clamped = np.clip(norm_z, 0, 1)

        # 生成 RGB 颜色
        colors = custom_cmap(norm_z_clamped)[:, :3]

        # 4. 可视化
        geometry_data = []
        utils_vis.visualization_point_cloud(points, "TrafficCone", geometry_data, colors=colors)

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=f"Custom Color Viewer", width=1024, height=768)

        for item in geometry_data:
            vis.add_geometry(item['geometry'])

        opt = vis.get_render_option()
        opt.background_color = np.asarray([0, 0, 0])  # 纯黑背景
        opt.point_size = 4.0

        print(f"加载完成，显示点数: {points.shape[0]}")
        vis.run()
        vis.destroy_window()

    except Exception as e:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()