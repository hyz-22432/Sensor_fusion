# src/visualization.py

import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def draw_detections(
    image,
    detections,
    output_path,
    color=(0, 255, 0)
):

    result = image.copy()

    for det in detections:

        x1, y1, x2, y2 = map(
            int,
            det["bbox"]
        )

        label = "{} {:.2f}".format(
            det["class"],
            det["score"]
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            result,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    cv2.imwrite(
        output_path,
        result
    )


def draw_lidar_boxes(
    image,
    lidar_detections,
    output_path
):

    result = image.copy()

    for det in lidar_detections:

        bbox = det.get("bbox2d")

        if bbox is None:
            continue

        x1, y1, x2, y2 = map(
            int,
            bbox
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            result,
            "LiDAR",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    cv2.imwrite(
        output_path,
        result
    )


def save_bev(
    points,
    detections,
    output_path
):

    plt.figure(figsize=(10, 8))

    if len(points) > 0:

        plt.scatter(
            points[:, 0],
            points[:, 1],
            s=0.5
        )

    for det in detections:

        center = det["center"]
        size = det["size"]

        x, y = center[0], center[1]
        length, width = size[0], size[1]

        rect_x = [
            x - length / 2,
            x + length / 2,
            x + length / 2,
            x - length / 2,
            x - length / 2
        ]

        rect_y = [
            y - width / 2,
            y - width / 2,
            y + width / 2,
            y + width / 2,
            y - width / 2
        ]

        plt.plot(
            rect_x,
            rect_y,
            linewidth=1.5
        )

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("LiDAR BEV Clustering")

    plt.axis("equal")
    plt.grid(True)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def draw_lidar_points(
    image,
    pixels,
    depths,
    point_radius=2
):
    """
    将投影后的LiDAR点绘制到相机图像上。
    根据距离给点云着色。
    """

    result = image.copy()

    if len(pixels) == 0:
        return result

    pixels = np.asarray(pixels)
    depths = np.asarray(depths)

    # 根据深度范围归一化
    d_min = np.percentile(depths, 5)
    d_max = np.percentile(depths, 95)

    if d_max <= d_min:
        d_max = d_min + 1e-6

    normalized = (
        (depths - d_min) /
        (d_max - d_min) * 255
    )

    normalized = np.clip(
        normalized, 0, 255
    ).astype(np.uint8)

    # 根据深度生成颜色
    colors = cv2.applyColorMap(
        normalized.reshape(-1, 1),
        cv2.COLORMAP_JET
    ).reshape(-1, 3)

    # 远处的点先画，近处的点后画
    order = np.argsort(depths)[::-1]

    for i in order:
        x = int(round(pixels[i, 0]))
        y = int(round(pixels[i, 1]))

        color = tuple(
            int(c) for c in colors[i]
        )

        cv2.circle(
            result,
            (x, y),
            point_radius,
            color,
            -1,
            lineType=cv2.LINE_AA
        )

    return result