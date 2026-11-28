# src/fusion.py

import numpy as np


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def lidar_reliability(lidar_det):

    num_points = lidar_det["num_points"]

    center = np.asarray(
        lidar_det["center"]
    )

    distance = np.linalg.norm(center)

    # 点云密度可靠性
    density_score = min(
        num_points / 40.0,
        1.0
    )

    # 距离可靠性
    distance_score = np.exp(
        -distance / 80.0
    )

    quality = (
        density_score * distance_score
    )

    return float(np.clip(quality, 0.0, 1.0))


def match_and_fuse(
    camera_detections,
    lidar_detections,
    iou_threshold=0.05,
    fusion_mode="dynamic",
    fixed_lidar_weight=0.25
):

    fused_results = []

    used_lidar = set()

    for camera_det in camera_detections:

        camera_box = camera_det["bbox"]

        best_iou = 0.0
        best_index = None

        # 搜索最佳 LiDAR 匹配框
        for i, lidar_det in enumerate(lidar_detections):

            if i in used_lidar:
                continue

            lidar_box = lidar_det.get(
                "bbox2d"
            )

            if lidar_box is None:
                continue

            iou = calculate_iou(
                camera_box,
                lidar_box
            )

            if iou > best_iou:

                best_iou = iou
                best_index = i

        # 没有匹配成功，保留相机检测结果
        if (
            best_index is None or
            best_iou < iou_threshold
        ):

            fused_results.append({
                "class": camera_det["class"],
                "bbox": camera_box,
                "score": camera_det["score"],
                "camera_score": camera_det["score"],
                "lidar_quality": 0.0,
                "matched": False,
                "iou": 0.0,
                "num_points": 0
            })

            continue

        # 匹配成功
        used_lidar.add(best_index)

        lidar_det = lidar_detections[best_index]

        lidar_box = lidar_det["bbox2d"]

        camera_score = camera_det["score"]

        lidar_quality = lidar_reliability(
            lidar_det
        )

        # 固定权重融合
        if fusion_mode == "fixed":

            w_lidar = fixed_lidar_weight

        # 动态权重融合
        else:

            w_lidar = 0.45 * lidar_quality

        w_lidar = float(
            np.clip(w_lidar, 0.0, 0.45)
        )

        w_camera = 1.0 - w_lidar

        # 置信度融合
        fused_score = (
            w_camera * camera_score +
            w_lidar * lidar_quality
        )

        # 框坐标融合
        fused_box = (
            w_camera * np.asarray(camera_box) +
            w_lidar * np.asarray(lidar_box)
        )

        fused_results.append({
            "class": camera_det["class"],
            "bbox": fused_box.tolist(),
            "score": float(fused_score),
            "camera_score": float(camera_score),
            "lidar_quality": float(lidar_quality),
            "lidar_weight": float(w_lidar),
            "matched": True,
            "iou": float(best_iou),
            "num_points": int(
                lidar_det["num_points"]
            )
        })

    return fused_results