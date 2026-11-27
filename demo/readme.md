## Quick Demo

### 1. 环境准备

本项目基于 Python、PyTorch、Ultralytics 和 nuScenes devkit 实现。

安装项目依赖：

```bash
pip install -r requirements.txt
```

项目中已包含nuScenes数据集，可以直接用于测试，也可以下载并配置 nuScenes v1.0-mini 数据集，将数据集路径配置到项目配置文件中。

### 2. Demo 运行

本 Demo 选取 20 个固定关键帧，展示相机检测、LiDAR 点云处理以及多传感器融合过程。

建议运行配置：

- Samples：20
- mode: normal
- Fusion mode：Dynamic

运行前，可以通过以下命令查看项目实际支持的参数：

```bash
python main.py --help
```

根据 `main.py` 中 argparse 定义的参数，将运行配置设置为 20 个样本、Dynamic 融合模式。

### 3. 输出结果

每个样本保存以下结果：

| 文件 | 内容 |
|---|---|
| camera.jpg | 相机单模态目标检测结果 |
| camera.json | 相机检测结果数据 |
| lidar_bev.jpg | LiDAR 鸟瞰图结果 |
| lidar.json | LiDAR 点云结果数据 |
| lidar_projection.jpg | LiDAR 点云投影结果 |
| lidar_boxes_projection.jpg | LiDAR 点云聚类检测框 |
| fusion.jpg | 相机与 LiDAR 融合检测结果 |
| ground_truth.json | 当前样本的真实值 |
| summary.json | 当前样本的评价统计信息 |

demo结果的保存位置：`./results`

### 4. Demo 展示内容

运行后，可以依次查看：

1. 相机图像中的目标检测框；
2. LiDAR 点云投影与几何候选区域；
3. 相机与 LiDAR 候选区域的匹配情况；
4. Dynamic 权重融合后的最终检测结果。

通过以上结果，可以直观了解系统从多源数据输入到融合检测输出的完整处理流程。

**说明：** Demo 主要用于展示系统运行流程和结果可视化，不代表完整实验的定量评价结果。