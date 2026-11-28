# src/lidar_detector.py

import numpy as np

from nuscenes.utils.data_classes import LidarPointCloud
from sklearn.cluster import DBSCAN
from nuscenes.nuscenes import NuScenes


class LidarDetector:

    def __init__(
        self,
        eps=0.8,
        min_samples=8,
        voxel_size=0.15
    ):

        self.eps = eps
        self.min_samples = min_samples
        self.voxel_size = voxel_size

    def voxel_downsample(self, points):

        if len(points) == 0:
            return points

        voxel_indices = np.floor(
            points / self.voxel_size
        ).astype(np.int32)

        _, unique_indices = np.unique(
            voxel_indices,
            axis=0,
            return_index=True
        )

        return points[unique_indices]

    def detect(self, nusc:NuScenes, sample_token,  point_drop_ratio=0.0, noise_std=0.0, seed=42):

        sample = nusc.get(
            "sample",
            sample_token
        )

        lidar_token = sample["data"]["LIDAR_TOP"]

        lidar_path = nusc.get_sample_data_path(
            lidar_token
        )

        pc = LidarPointCloud.from_file(
            lidar_path
        )

        points = pc.points[:3, :].T.copy()

        # 1. 限定感兴趣区域
        mask = (
            (points[:, 0] > 2.0) &
            (points[:, 0] < 50.0) &
            (points[:, 1] > -25.0) &
            (points[:, 1] < 25.0) &
            (points[:, 2] > -2.5) &
            (points[:, 2] < 3.0)
        )

        points = points[mask]

        # 2. 点云随机丢弃实验
        rng = np.random.default_rng(seed)

        if point_drop_ratio > 0 and len(points) > 0:

            keep_mask = (
                rng.random(len(points))
                >= point_drop_ratio
            )

            points = points[keep_mask]

        # 3. 点云噪声实验
        if noise_std > 0 and len(points) > 0:

            noise = rng.normal(
                0,
                noise_std,
                points.shape
            )

            points = points + noise

        # 4. 体素降采样
        points = self.voxel_downsample(points)

        if len(points) == 0:
            return [], points, np.empty((0,), dtype=int)

        # 5. DBSCAN 聚类
        clustering = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples
        )

        labels = clustering.fit_predict(points)

        detections = []

        for label in np.unique(labels):

            if label == -1:
                continue

            cluster_points = points[
                labels == label
            ]

            if len(cluster_points) < self.min_samples:
                continue

            min_xyz = cluster_points.min(axis=0)
            max_xyz = cluster_points.max(axis=0)

            center = (
                min_xyz + max_xyz
            ) / 2

            size = (
                max_xyz - min_xyz
            )

            length, width, height = size.tolist()

            # 6. 尺寸过滤
            if not (
                0.3 < length < 15.0 and
                0.3 < width < 8.0 and
                0.3 < height < 5.0
            ):
                continue

            detections.append({
                "cluster_id": int(label),
                "center": center.tolist(),
                "size": size.tolist(),
                "min_xyz": min_xyz.tolist(),
                "max_xyz": max_xyz.tolist(),
                "num_points": int(len(cluster_points)),
                # 内部使用，保存 JSON 时需要删除
                "_points": cluster_points
            })

        return detections, points, labels