import os
import numpy as np
import pandas as pd
import open3d as o3d
from time import time
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull, QhullError

# visualization
import matplotlib.pyplot as plt
def visualization_point_cloud_path(path, name, geometry_data):
    pcd = o3d.io.read_point_cloud(path)
    geometry_data.append({
        "name": name,
        "geometry": pcd,
    })

def visualization_point_cloud(points, name, geometry_data, colors=None, labels=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    elif labels is not None:
        colors = np.random.rand(max(labels) + 2, 3)
        pcd_colors = np.array([colors[label] if label != -1 else [0, 0, 0] for label in labels])
        pcd.colors = o3d.utility.Vector3dVector(pcd_colors)
    geometry_data.append({
        "name": name,
        "geometry": pcd,
    })

def visualization_line(direction, point_on_line, name, geometry_data):
    length=5
    color=[1, 0, 0]
    direction = direction / np.linalg.norm(direction)

    p0 = np.array(point_on_line)
    p1 = p0 - direction * length
    p2 = p0 + direction * length

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.vstack([p1, p2]))
    line_set.lines = o3d.utility.Vector2iVector([[0, 1]])
    line_set.colors = o3d.utility.Vector3dVector([color])

    geometry_data.append({
        "name": name,
        "geometry": line_set,
    })