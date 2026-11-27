import os
import json
import argparse
import cv2
import pandas as pd

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.utils.data_classes import LidarPointCloud

from src.camera_detector import CameraDetector
from src.lidar_detector import LidarDetector

from src.geometry import get_lidar_to_camera_transform, project_cluster_to_image, project_lidar_points_to_image
from src.fusion import match_and_fuse
from src.evaluation import get_ground_truth,evaluate_frame, calculate_metrics
from src.visualization import draw_detections, draw_lidar_boxes, save_bev, draw_lidar_points


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATAROOT = r".\dataset\nuScenes"
WEIGHTS = r".\models\yolo11n.pt"

def get_validation_samples(nusc: NuScenes, max_samples):

    splits = create_splits_scenes()

    val_scene_names = set(
        splits["mini_val"]
    )

    scene_token_to_name = {
        scene["token"]: scene["name"]
        for scene in nusc.scene
    }

    samples = []

    for sample in nusc.sample:

        scene_token = sample["scene_token"]

        scene_name = scene_token_to_name.get(
            scene_token
        )

        if scene_name in val_scene_names:
            samples.append(sample)

    samples = samples[:max_samples]

    return samples


def save_json(path, data):

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    with open(path,"w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def remove_internal_points(detections: list[dict]):

    results = []

    for det in detections:

        item = {
            k: v
            for k, v in det.items()
            if k != "_points"
        }

        results.append(item)

    return results


def run(args: argparse.Namespace):

    # ==========================================
    # 1. 加载数据集
    # ==========================================

    if not os.path.exists(DATAROOT):
        raise FileNotFoundError(
            f"数据集路径不存在: {DATAROOT}"
        )
    nusc = NuScenes(
        version="v1.0-mini",
        dataroot=DATAROOT,
        verbose=True
    )

    print("nuScenes 加载成功")

    # ==========================================
    # 2. 获取官方验证场景
    # ==========================================

    samples = get_validation_samples(
        nusc,
        args.samples
    )

    if len(samples) == 0:

        raise RuntimeError(
            "没有找到 mini_val 样本，请检查数据集版本和路径"
        )

    print("本次处理样本数量:", len(samples))

    # ==========================================
    # 3. 初始化模型
    # ==========================================

    camera_detector = None

    if args.mode != "lidar_only":
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(
                f"YOLO 权重不存在: {WEIGHTS}"
            )
        camera_detector = CameraDetector(
            weights=WEIGHTS,
            conf=args.conf
        )

    lidar_detector = LidarDetector(
        eps=args.eps,
        min_samples=args.min_samples,
        voxel_size=args.voxel_size
    )

    # ==========================================
    # 4. 输出目录
    # ==========================================

    output_dir = os.path.join(
        PROJECT_ROOT,
        "outputs",
        args.mode + "_" + args.fusion
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # ==========================================
    # 5. 评价统计
    # ==========================================

    camera_tp = 0
    camera_fp = 0
    camera_fn = 0

    fusion_tp = 0
    fusion_fp = 0
    fusion_fn = 0

    total_camera = 0
    total_lidar = 0
    total_matches = 0

    frame_records = []

    # ==========================================
    # 6. 遍历样本
    # ==========================================

    for frame_index, sample in enumerate(samples):

        print(
            f"\n处理进度: {frame_index + 1}/{len(samples)}"
        )

        sample_token = sample["token"]

        camera_token = sample["data"]["CAM_FRONT"]
        lidar_token = sample["data"]["LIDAR_TOP"]

        camera_path = nusc.get_sample_data_path(
            camera_token
        )
        lidar_path = nusc.get_sample_data_path(
            lidar_token
        )

        image = cv2.imread(camera_path)

        if image is None:

            print("图像读取失败，跳过:", camera_path)
            continue

        height, width = image.shape[:2]

        # ======================================
        # 6.1 Camera 检测
        # ======================================

        camera_detections = []

        if camera_detector is not None:

            camera_detections, _ = (
                camera_detector.detect(camera_path)
            )

            # 只保留与 nuScenes 标注可以对应的类别
            valid_classes = {
                "car",
                "truck",
                "bus",
                "person",
                "bicycle",
                "motorcycle"
            }

            camera_detections = [
                det for det in camera_detections
                if det["class"] in valid_classes
            ]

            total_camera += len(camera_detections)

        # ======================================
        # 6.2 LiDAR 检测
        # ======================================

        lidar_detections = []
        lidar_points = []
        labels = []

        if args.mode != "camera_only":

            point_drop_ratio = 0.0
            noise_std = 0.0

            if args.mode == "drop30":
                point_drop_ratio = 0.3

            elif args.mode == "noise":
                noise_std = 0.1

            lidar_detections, lidar_points, labels = (
                lidar_detector.detect(
                    nusc,
                    sample_token,
                    point_drop_ratio=point_drop_ratio,
                    noise_std=noise_std,
                    seed=args.seed + frame_index
                )
            )

            total_lidar += len(lidar_detections)

        # ======================================
        # 6.3 LiDAR -> Camera 坐标变换
        # 6.4 投影 LiDAR 聚类框
        # ======================================
        if args.mode != "camera_only":

            T_camera_lidar, intrinsic = (
                get_lidar_to_camera_transform(
                    nusc,
                    lidar_token,
                    camera_token
                )
            )
        
            for det in lidar_detections:

                cluster_points = det["_points"]

                bbox2d = project_cluster_to_image(
                    cluster_points,
                    T_camera_lidar,
                    intrinsic,
                    width,
                    height
                )

                det["bbox2d"] = bbox2d

        # ======================================
        # 6.5 跨模态融合
        # ======================================

        fusion_results = match_and_fuse(
            camera_detections,
            lidar_detections,
            iou_threshold=args.iou_threshold,
            fusion_mode=args.fusion,
            fixed_lidar_weight=args.fixed_weight
        )

        matched_count = sum(
            1 for det in fusion_results
            if det["matched"]
        )

        total_matches += matched_count

        # ======================================
        # 6.6 读取真实标注
        # ======================================

        ground_truth = []

        if camera_detector is not None:

            ground_truth = get_ground_truth(
                nusc,
                camera_token,
                width,
                height
            )

            # Camera 评价
            frame_camera_tp, frame_camera_fp, frame_camera_fn = evaluate_frame(
                camera_detections,
                ground_truth
            )

            camera_tp += frame_camera_tp
            camera_fp += frame_camera_fp
            camera_fn += frame_camera_fn

            # 融合评价
            frame_fusion_tp, frame_fusion_fp, frame_fusion_fn = evaluate_frame(
                fusion_results,
                ground_truth
            )

            fusion_tp += frame_fusion_tp
            fusion_fp += frame_fusion_fp
            fusion_fn += frame_fusion_fn

        # ======================================
        # 6.7 保存可视化结果
        # ======================================

        frame_dir = os.path.join(
            output_dir,
            f"frame_{frame_index:04d}"
        )

        os.makedirs(
            frame_dir,
            exist_ok=True
        )

        # Camera 检测图
        if camera_detector is not None:
            draw_detections(
                image,
                camera_detections,
                os.path.join(
                    frame_dir,
                    "camera.jpg"
                )
            )

        if args.mode != "camera_only":
            # 读取原始LiDAR点云
            pc = LidarPointCloud.from_file(lidar_path)

            # nuScenes点云原始格式为4×N
            # 取前三维XYZ，转换为N×3
            raw_lidar_points = pc.points[:3, :].T

            # 将原始点云投影到相机图像
            projected_pixels, projected_depths = (
                project_lidar_points_to_image(
                    raw_lidar_points,
                    T_camera_lidar,
                    intrinsic,
                    image.shape
                )
            )
            lidar_projection = draw_lidar_points(
                image.copy(),
                projected_pixels,
                projected_depths,
                point_radius=2
            )

            cv2.imwrite(
                os.path.join(
                    frame_dir,
                    "lidar_projection.jpg"
                ),
                lidar_projection
            )

            # LiDAR 投影图
            draw_lidar_boxes(
                image,
                lidar_detections,
                os.path.join(
                    frame_dir,
                    "lidar_boxes_projection.jpg"
                )
            )

            # BEV 图
            save_bev(
                lidar_points,
                lidar_detections,
                os.path.join(
                    frame_dir,
                    "lidar_bev.jpg"
                )
            )
            
        # 融合结果图
        draw_detections(
            image,
            fusion_results,
            os.path.join(
                frame_dir,
                "fusion.jpg"
            ),
            color=(0, 255, 255)
        )

        # ======================================
        # 6.8 保存 JSON
        # ======================================

        save_json(
            os.path.join(
                frame_dir,
                "camera.json"
            ),
            camera_detections
        )

        save_json(
            os.path.join(
                frame_dir,
                "lidar.json"
            ),
            remove_internal_points(
                lidar_detections
            )
        )

        save_json(
            os.path.join(
                frame_dir,
                "fusion.json"
            ),
            fusion_results
        )

        save_json(
            os.path.join(
                frame_dir,
                "ground_truth.json"
            ),
            ground_truth
        )

        frame_records.append({

            "frame": frame_index,

            "camera_detections": len(
                camera_detections
            ),

            "lidar_clusters": len(
                lidar_detections
            ),

            "matched": matched_count,

            "ground_truth": len(
                ground_truth
            )

        })
        # ======================================
        # 6.9 保存当前 sample 的量化统计 summary
        # ======================================

        sample_result = {

            "mode": args.mode,

            "fusion": args.fusion,

            # 当前只统计一个 sample
            "samples": 1,

            # 当前 sample 的基本信息
            "sample_index": frame_index,
            "sample_token": sample_token,

            # 当前 sample 的检测数量
            "camera_detections": len(camera_detections),

            "lidar_clusters": len(lidar_detections),

            "matched_targets": matched_count

        }

        # 非 LiDAR-only 模式下，计算语义检测指标
        if args.mode != "lidar_only":

            sample_result["camera_metrics"] = calculate_metrics(
                frame_camera_tp,
                frame_camera_fp,
                frame_camera_fn
            )

            sample_result["fusion_metrics"] = calculate_metrics(
                frame_fusion_tp,
                frame_fusion_fp,
                frame_fusion_fn
            )

        # 保存到当前 sample 的结果文件夹
        save_json(
            os.path.join(
                frame_dir,
                f"summary_{frame_index}.json"
            ),
            sample_result
        )

        print(
            f"当前 sample 量化统计已保存: "
            f"{os.path.join(frame_dir, f'summary_{frame_index}.json')}"
        )

        print(
            "Camera:", len(camera_detections),
            "LiDAR:", len(lidar_detections),
            "匹配:", matched_count,
            "GT:", len(ground_truth)
        )

    # ==========================================
    # 7. 计算最终指标
    # ==========================================

    result = {

        "mode": args.mode,

        "fusion": args.fusion,

        "samples": len(frame_records),

        "camera_detections": total_camera,

        "lidar_clusters": total_lidar,

        "matched_targets": total_matches

    }

    if args.mode != "lidar_only":

        result["camera_metrics"] = calculate_metrics(
            camera_tp,
            camera_fp,
            camera_fn
        )

        result["fusion_metrics"] = calculate_metrics(
            fusion_tp,
            fusion_fp,
            fusion_fn
        )

    save_json(
        os.path.join(
            output_dir,
            "summary.json"
        ),
        result
    )

    pd.DataFrame(
        frame_records
    ).to_csv(
        os.path.join(
            output_dir,
            "frame_statistics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== 实验完成 ==========")

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=4
    ))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        type=str,
        default="normal",
        choices=[
            "normal",
            "camera_only",
            "lidar_only",
            "drop30",
            "noise"
        ]
    )

    parser.add_argument(
        "--fusion",
        type=str,
        default="dynamic",
        choices=[
            "fixed",
            "dynamic"
        ]
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=20
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--min_samples",
        type=int,
        default=8
    )

    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.15
    )

    parser.add_argument(
        "--iou_threshold",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--fixed_weight",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    run(args)
