# src/geometry.py

import numpy as np

from pyquaternion import Quaternion
from nuscenes.utils.geometry_utils import transform_matrix


def get_lidar_to_camera_transform(
    nusc,
    lidar_token,
    camera_token
):

    lidar_sd = nusc.get(
        "sample_data",
        lidar_token
    )

    camera_sd = nusc.get(
        "sample_data",
        camera_token
    )

    # 获取标定记录
    lidar_cs = nusc.get(
        "calibrated_sensor",
        lidar_sd["calibrated_sensor_token"]
    )

    camera_cs = nusc.get(
        "calibrated_sensor",
        camera_sd["calibrated_sensor_token"]
    )

    # 获取车辆位姿
    lidar_pose = nusc.get(
        "ego_pose",
        lidar_sd["ego_pose_token"]
    )

    camera_pose = nusc.get(
        "ego_pose",
        camera_sd["ego_pose_token"]
    )

    # LiDAR -> ego
    T_ego_lidar = transform_matrix(
        lidar_cs["translation"],
        Quaternion(lidar_cs["rotation"])
    )

    # ego(LiDAR时刻) -> global
    T_global_ego_lidar = transform_matrix(
        lidar_pose["translation"],
        Quaternion(lidar_pose["rotation"])
    )

    # Camera -> ego
    T_ego_camera = transform_matrix(
        camera_cs["translation"],
        Quaternion(camera_cs["rotation"])
    )

    # ego(Camera时刻) -> global
    T_global_ego_camera = transform_matrix(
        camera_pose["translation"],
        Quaternion(camera_pose["rotation"])
    )

    # LiDAR -> global
    T_global_lidar = (
        T_global_ego_lidar @ T_ego_lidar
    )

    # Camera -> global
    T_global_camera = (
        T_global_ego_camera @ T_ego_camera
    )

    # global -> Camera
    T_camera_global = np.linalg.inv(
        T_global_camera
    )

    # LiDAR -> Camera
    T_camera_lidar = (
        T_camera_global @ T_global_lidar
    )

    intrinsic = np.asarray(
        camera_cs["camera_intrinsic"],
        dtype=np.float64
    )

    return T_camera_lidar, intrinsic


def project_points_to_image(
    points,
    T_camera_lidar,
    intrinsic,
    image_width,
    image_height
):

    if len(points) == 0:
        return np.empty((0, 2)), np.empty((0, 3))

    # 齐次坐标
    points_h = np.concatenate(
        [
            points,
            np.ones((len(points), 1))
        ],
        axis=1
    )

    # LiDAR -> Camera
    points_camera = (
        T_camera_lidar @ points_h.T
    ).T[:, :3]

    # 只保留相机前方的点
    valid = points_camera[:, 2] > 0.1

    points_camera = points_camera[valid]

    if len(points_camera) == 0:
        return np.empty((0, 2)), points_camera

    # Camera -> Image
    projected = (
        intrinsic @ points_camera.T
    ).T

    uv = projected[:, :2] / projected[:, 2:3]

    # 图像范围筛选
    valid_image = (
        (uv[:, 0] >= 0) &
        (uv[:, 0] < image_width) &
        (uv[:, 1] >= 0) &
        (uv[:, 1] < image_height)
    )

    return uv[valid_image], points_camera[valid_image]


def project_cluster_to_image(
    cluster_points,
    T_camera_lidar,
    intrinsic,
    image_width,
    image_height
):

    uv, _ = project_points_to_image(
        cluster_points,
        T_camera_lidar,
        intrinsic,
        image_width,
        image_height
    )

    if len(uv) < 3:
        return None

    x1 = float(np.min(uv[:, 0]))
    y1 = float(np.min(uv[:, 1]))

    x2 = float(np.max(uv[:, 0]))
    y2 = float(np.max(uv[:, 1]))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def project_lidar_points_to_image(points_lidar, T_camera_lidar, camera_intrinsic, image_shape):
    """
    将 LiDAR 原始点云投影到相机图像平面。

    参数：
        points_lidar: N×3，LiDAR坐标系下的三维点
        T_camera_lidar: LiDAR坐标系到Camera坐标系的4×4变换矩阵
        camera_intrinsic: 相机内参矩阵3×3
        image_shape: 图像shape，例如 image.shape

    返回：
        pixels: 图像中的像素坐标，N×2
        depths: 对应点在相机坐标系下的深度
    """

    points_lidar = np.asarray(points_lidar, dtype=np.float32)

    if points_lidar.ndim != 2 or points_lidar.shape[1] != 3:
        raise ValueError(
            "points_lidar必须是N×3的数组，"
            f"当前shape为{points_lidar.shape}"
        )

    if len(points_lidar) == 0:
        return np.empty((0, 2)), np.empty((0,))

    # 转换为齐次坐标
    points_homogeneous = np.hstack([
        points_lidar,
        np.ones((len(points_lidar), 1))
    ])

    # LiDAR坐标系 -> Camera坐标系
    points_camera = (
        T_camera_lidar @ points_homogeneous.T
    ).T[:, :3]

    # 过滤相机后方的点
    valid = points_camera[:, 2] > 0.1
    points_camera = points_camera[valid]

    if len(points_camera) == 0:
        return np.empty((0, 2)), np.empty((0,))

    depths = points_camera[:, 2]

    # Camera坐标系 -> 图像像素坐标
    projected = (
        camera_intrinsic @ points_camera.T
    ).T

    u = projected[:, 0] / projected[:, 2]
    v = projected[:, 1] / projected[:, 2]

    height, width = image_shape[:2]

    # 只保留图像范围内的点
    inside = (
        (u >= 0) & (u < width) &
        (v >= 0) & (v < height)
    )

    pixels = np.column_stack([
        u[inside],
        v[inside]
    ])

    return pixels, depths[inside]