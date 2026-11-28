# src/evaluation.py

import numpy as np

from nuscenes.utils.geometry_utils import BoxVisibility


CLASS_MAPPING = {

    "vehicle.car": "car",

    "vehicle.truck": "truck",

    "vehicle.bus.rigid": "bus",

    "vehicle.bus.bendy": "bus",

    "vehicle.bicycle": "bicycle",

    "vehicle.motorcycle": "motorcycle",

    "human.pedestrian.adult": "person",

    "human.pedestrian.child": "person",

    "human.pedestrian.construction_worker": "person",

    "human.pedestrian.police_officer": "person"

}


def get_ground_truth(
    nusc,
    camera_token,
    image_width,
    image_height
):

    _, boxes, intrinsic = nusc.get_sample_data(
        camera_token,
        box_vis_level=BoxVisibility.ANY
    )

    ground_truth = []

    for box in boxes:

        category = box.name

        if category not in CLASS_MAPPING:
            continue

        cls_name = CLASS_MAPPING[category]

        corners = box.corners().T

        # 只使用相机前方的角点
        corners = corners[
            corners[:, 2] > 0.1
        ]

        if len(corners) < 4:
            continue

        projected = (
            intrinsic @ corners.T
        ).T

        uv = (
            projected[:, :2] /
            projected[:, 2:3]
        )

        x1 = max(
            0.0,
            float(np.min(uv[:, 0]))
        )

        y1 = max(
            0.0,
            float(np.min(uv[:, 1]))
        )

        x2 = min(
            float(image_width - 1),
            float(np.max(uv[:, 0]))
        )

        y2 = min(
            float(image_height - 1),
            float(np.max(uv[:, 1]))
        )

        if x2 <= x1 or y2 <= y1:
            continue

        ground_truth.append({

            "class": cls_name,

            "bbox": [x1, y1, x2, y2]

        })

    return ground_truth


def iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def evaluate_frame(
    predictions,
    ground_truth,
    iou_threshold=0.5
):

    tp = 0
    fp = 0
    fn = 0

    classes = set(
        x["class"] for x in ground_truth
    )

    classes.update(
        x["class"] for x in predictions
    )

    for cls in classes:

        preds = [
            p for p in predictions
            if p["class"] == cls
        ]

        gts = [
            g for g in ground_truth
            if g["class"] == cls
        ]

        preds = sorted(
            preds,
            key=lambda x: x["score"],
            reverse=True
        )

        matched_gt = set()

        for pred in preds:

            best_iou = 0.0
            best_gt = None

            for i, gt in enumerate(gts):

                if i in matched_gt:
                    continue

                current_iou = iou(
                    pred["bbox"],
                    gt["bbox"]
                )

                if current_iou > best_iou:

                    best_iou = current_iou
                    best_gt = i

            if (
                best_gt is not None and
                best_iou >= iou_threshold
            ):

                tp += 1
                matched_gt.add(best_gt)

            else:

                fp += 1

        fn += len(gts) - len(matched_gt)

    return tp, fp, fn


def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1)
    }