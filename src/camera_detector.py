import os
import json
import cv2
from ultralytics import YOLO

class CameraDetector:

    def __init__(self, weights="models/yolo11n.pt", conf=0.25, device=None):
        """
        初始化 YOLO 检测器

        weights: 模型权重路径
        conf: 置信度阈值
        device: None 自动选择，也可以指定 "0" 或 "cpu"
        """

        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def detect(self, image_path):
        """
        对单张相机图像进行目标检测
        """
        results = self.model.predict(
            source=image_path,
            conf=self.conf,
            device=self.device,
            verbose=False
        )

        result = results[0]

        detections = []

        if result.boxes is not None:

            boxes = result.boxes

            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)

            for box, score, cls_id in zip(
                xyxy,
                scores,
                classes
            ):

                x1, y1, x2, y2 = box.tolist()

                detections.append({
                    "class": result.names[cls_id],
                    "class_id": int(cls_id),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "score": float(score)
                })

        return detections, result

    def save_results(self, detections, result, output_image, output_json):
        """
        保存检测图像和 JSON 结果
        """

        os.makedirs(
            os.path.dirname(output_image),
            exist_ok=True
        )

        os.makedirs(
            os.path.dirname(output_json),
            exist_ok=True
        )

        # YOLO 自带检测框可视化
        annotated_image = result.plot()

        cv2.imwrite(
            output_image,
            annotated_image
        )

        with open(
            output_json,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(detections, f, ensure_ascii=False, indent=4)