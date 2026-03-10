import pandas as pd
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import utils_vis

# =========================== 用户配置区域 ===========================
# CSV 文件路径
csv_path = r"D:\PointCloud\DataSet\交通锥和人\交通锥和人\大锥4米\dao\C32_v3.0.0_2025-12-15-16-38_5Frame.csv"

# 距离过滤范围 (米) - 你要求的 0.3 到 18 米
MIN_DIST = 0.3
MAX_DIST = 18.0

# 交通锥目标高度 (米) - 决定彩虹色的拉伸范围
# 大锥建议填 0.80，小锥建议填 0.45
TARGET_CONE_HEIGHT = 0.45


# ===================================================================

def main():
    print(f"正在读取文件: {csv_path}")
    print(f"配置参数: 距离 {MIN_DIST}-{MAX_DIST}m | 锥高 {TARGET_CONE_HEIGHT}m")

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

        # =================【核心修复：直方图锁定地面】=================
        z_values = points[:, 2]

        # 计算 Z 轴高度的直方图，把高度切成 100 份
        counts, bin_edges = np.histogram(z_values, bins=100)

        # 找到点数最多的那一份（众数），这绝对是地面
        max_idx = np.argmax(counts)
        ground_z_peak = (bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2

        print(f"【自动校准】检测到地面层位于 Z = {ground_z_peak:.3f} 米")
        print("已将此高度强制设为【蓝色起始点】。")

        # ================= 颜色映射逻辑 =================
        # 公式：(点的高度 - 地面高度) / 锥桶高度
        # 结果：地面 ≈ 0.0 (蓝)，锥顶 ≈ 1.0 (红)
        norm_z = (z_values - ground_z_peak) / TARGET_CONE_HEIGHT

        # 截断颜色：
        # 小于 0 的（地下噪点）：强制设为 0 (深蓝)
        # 大于 1 的（高处物体）：强制设为 1 (深红)
        norm_z_clamped = np.clip(norm_z, 0, 1)

        # 使用 jet 色盘
        cmap = plt.cm.get_cmap('jet')
        colors = cmap(norm_z_clamped)[:, :3]

        # ================= 优化：高处背景去干扰 =================
        # 为了避免 18 米范围内的墙壁全红太刺眼
        # 我们把高度超过 "锥桶高度 + 0.5米" 的物体设为灰色
        high_background_thresh = ground_z_peak + TARGET_CONE_HEIGHT + 0.5
        high_background_mask = z_values > high_background_thresh

        # 将高背景设为灰色 (如果你想保留红色，注释掉下面这行)
        # colors[high_background_mask] = [0.4, 0.4, 0.4]

        # ================= 可视化 =================
        geometry_data = []
        utils_vis.visualization_point_cloud(points, "TrafficCone", geometry_data, colors=colors)

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=f"Corrected Cone Viewer", width=1024, height=768)

        for item in geometry_data:
            vis.add_geometry(item['geometry'])

        opt = vis.get_render_option()
        opt.background_color = np.asarray([0, 0, 0])  # 纯黑背景
        opt.point_size = 4.0

        vis.run()
        vis.destroy_window()

    except Exception as e:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()