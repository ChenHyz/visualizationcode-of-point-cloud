import pandas as pd
import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import utils_vis

# =========================== 用户参数配置区 ===========================
csv_path = r"D:\PointCloud\DataSet\交通锥和人\交通锥和人\大锥4米\C32_v3.0.0_2025-12-15-16-37_5Frame.csv"

# --- 1. 基础过滤与聚类 ---
# 范围设定
MIN_DIST = 0.3
MAX_DIST = 18.0

# 聚类参数调优
# EPS: 0.40 -> 0.45 (稍微调大，保证密集点云不会被切碎)
# MIN_PTS: 5 (聚类时的最低要求，后面会有更严的筛选)
CLUSTER_EPS = 0.45
CLUSTER_MIN_PTS = 5

# --- 2. 尺寸筛选规则 (核心修改区) ---

# [直立状态]
# 高度: 35cm - 100cm (放宽上限，防止密集点云因光斑导致高度测量偏大)
STAND_H_MIN, STAND_H_MAX = 0.40, 0.90

# 宽度: 【新增下限】防止"极窄"噪点被误检
STAND_W_MIN = 0.15  # 最小宽度 15cm (小于这个的可能是杆子或噪点)
STAND_W_MAX = 0.60  # 最大宽度 60cm (大锥底座约38cm，留余量)

# [倒下状态]
LIE_H_MAX = 0.50  # 倒下高度上限
LIE_LEN_MIN, LIE_LEN_MAX = 0.40, 1.00  # 倒下的长度范围

# --- 3. 密度与强度特征 (去伪存真) ---
# 【新增】最少点数限制：稀疏噪点通常点很少，真正的交通锥点应该比较多
MIN_POINTS_PER_OBJECT = 10

# 线束与强度
MIN_SCAN_LINES = 2
MIN_INTENSITY_AVG = 5.0  # 保持较低，避免漏检暗的物体

# --- 颜色校准 ---
TARGET_CONE_HEIGHT = 0.70


# =======================================================================

def get_custom_colors(z_values, ground_z):
    """生成绿-蓝-红渐变色"""
    colors_list = [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
    custom_cmap = LinearSegmentedColormap.from_list("GreenBlueRed", colors_list)
    norm_z = (z_values - ground_z) / TARGET_CONE_HEIGHT
    norm_z = np.clip(norm_z, 0, 1)
    return custom_cmap(norm_z)[:, :3]


def analyze_object_state(points, intensities, laser_ids):
    """
    分析物体状态：直立、倒下或噪声
    """
    # --- 1. 点数密度检查 (解决稀疏点误检) ---
    if len(points) < MIN_POINTS_PER_OBJECT:
        return "Noise_Sparse", 0, 0

    # --- 2. 基础尺寸计算 ---
    z_min, z_max = np.min(points[:, 2]), np.max(points[:, 2])
    height = z_max - z_min

    x_span = np.max(points[:, 0]) - np.min(points[:, 0])
    y_span = np.max(points[:, 1]) - np.min(points[:, 1])
    width_xy = max(x_span, y_span)  # 水平最大跨度

    # --- 3. 文献特征过滤 ---
    unique_scan_lines = len(np.unique(laser_ids))
    avg_int = np.mean(intensities)

    if unique_scan_lines < MIN_SCAN_LINES: return "Noise_Lines", 0, 0
    if avg_int < MIN_INTENSITY_AVG: return "Noise_Intensity", 0, 0

    # --- 4. 状态分类 ---

    # [判定 A: 直立 Standing]
    if (STAND_H_MIN < height < STAND_H_MAX):
        # 【核心修改】增加宽度下限，剔除极窄的稀疏点
        if (STAND_W_MIN < width_xy < STAND_W_MAX):
            return "Standing", width_xy, height

    # [判定 B: 倒下 Lying]
    if (height < LIE_H_MAX):
        if (LIE_LEN_MIN < width_xy < LIE_LEN_MAX):
            return "Lying", width_xy, height

    return "Noise_Shape", width_xy, height


def main():
    print(f"正在读取: {csv_path}")
    print("应用: 点数阈值去稀疏 + 宽度下限去极窄 + 移除复杂几何拟合")

    # 1. 读取数据
    df = pd.read_csv(csv_path)
    points = df.iloc[:, 2:5].to_numpy().astype(np.float64)
    laser_ids = df.iloc[:, 1].to_numpy().astype(int)
    intensities = df.iloc[:, 7].to_numpy().astype(np.float64)

    # 2. 距离过滤
    dists = np.linalg.norm(points, axis=1)
    mask = (dists > MIN_DIST) & (dists < MAX_DIST)
    points = points[mask]
    laser_ids = laser_ids[mask]
    intensities = intensities[mask]

    if len(points) == 0: return

    # 3. 锁定地面
    counts, bin_edges = np.histogram(points[:, 2], bins=100)
    ground_z = (bin_edges[np.argmax(counts)] + bin_edges[np.argmax(counts) + 1]) / 2
    print(f"地面高度: {ground_z:.3f} m")

    all_colors = get_custom_colors(points[:, 2], ground_z)

    # 4. 去地面 (稍微留一点点根部 0.02)
    is_ground = points[:, 2] < (ground_z + 0.02)
    ng_idx = np.where(~is_ground)[0]

    ng_pts = points[ng_idx]
    ng_lids = laser_ids[ng_idx]
    ng_ints = intensities[ng_idx]

    # 5. 聚类
    print("正在聚类...")
    clustering = DBSCAN(eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_PTS).fit(ng_pts)
    labels = clustering.labels_

    # 6. 分析
    bboxes = []
    unique_labels = set(labels)

    for k in unique_labels:
        if k == -1: continue

        mask = (labels == k)
        curr_pts = ng_pts[mask]
        curr_lid = ng_lids[mask]
        curr_int = ng_ints[mask]

        # 调用分析逻辑
        state, w, h = analyze_object_state(curr_pts, curr_int, curr_lid)

        if state in ["Standing", "Lying"]:
            # 打印被保留的点的信息，方便你调试
            print(f"  -> ID:{k} [{state}] H:{h:.2f}m W:{w:.2f}m 点数:{len(curr_pts)}")

            pcd_temp = o3d.geometry.PointCloud()
            pcd_temp.points = o3d.utility.Vector3dVector(curr_pts)
            bbox = pcd_temp.get_axis_aligned_bounding_box()

            bbox.color = (0, 1, 0) if state == "Standing" else (0, 0, 1)
            bboxes.append(bbox)

    # 7. 可视化
    print(f"检测到 {len(bboxes)} 个目标")

    geo_data = []
    utils_vis.visualization_point_cloud(points, "All", geo_data, colors=all_colors)
    pcd_all = geo_data[0]['geometry']

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Clean Detection v4", width=1024, height=768)

    vis.add_geometry(pcd_all)
    for box in bboxes:
        vis.add_geometry(box)

    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0])
    opt.point_size = 3.5

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()