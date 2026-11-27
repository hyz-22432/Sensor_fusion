# 基于相机与激光雷达的多传感器目标检测及自适应决策级融合

## 1. 项目简介

本项目是《多传感器智能信息融合》课程设计项目，基于 nuScenes 数据集，实现相机（Camera）与激光雷达（LiDAR）的多传感器目标检测及决策级融合。

项目选取 nuScenes 数据集中的前视相机 `CAM_FRONT` 和顶部激光雷达 `LIDAR_TOP` 作为主要数据源，分别提取图像语义信息和点云几何信息，在完成传感器坐标标定与空间投影后，通过目标匹配实现跨模态信息融合。

项目重点研究固定权重融合与基于传感器可靠性的动态权重融合，并通过点云丢失、点云噪声等实验分析不同传感器状态下融合方法的表现。

**项目名称：** 基于相机与激光雷达的多传感器目标检测及自适应决策级融合

**项目数据集：** nuScenes v1.0-mini

**主要技术：** YOLO11n、DBSCAN、点云投影、IoU 匹配、固定权重融合、动态权重融合

**应用方向：** 自动驾驶、多传感器信息融合、智能感知与目标检测

### 主要功能

- **相机目标检测：** 使用 YOLO11n 对相机图像进行目标检测。
- **LiDAR 点云处理：** 使用 DBSCAN 对点云进行聚类，提取目标几何候选区域。
- **坐标变换与点云投影：** 根据 nuScenes 标定信息，将 LiDAR 点云投影至相机图像平面。
- **跨模态目标匹配：** 使用 IoU 对相机检测框与 LiDAR 投影候选框进行匹配。
- **多传感器融合：** 实现固定权重融合和动态权重融合。
- **鲁棒性实验：** 通过点云随机丢失和高斯噪声模拟传感器异常。
- **结果可视化与评价：** 输出检测结果、点云投影图、BEV 鸟瞰图和实验评价指标。

## 2. 技术路线

项目整体流程如下：

```text
                 nuScenes 数据集
                        |
              +---------+---------+
              |                   |
          CAM_FRONT             LIDAR_TOP
              |                   |
         图像预处理            点云读取
              |                   |
          YOLO11n             体素降采样
              |                   |
         2D目标检测             DBSCAN聚类
              |                   |
              |              几何候选区域
              |                   |
              +---------+---------+
                        |
                 坐标变换与投影
                        |
                 跨模态目标匹配
                        |
                 IoU匹配与关联
                        |
              +---------+---------+
              |                   |
           固定权重融合          动态权重融合
              |                   |
              +---------+---------+
                        |
                   融合检测结果
                        |
             可视化、指标计算与实验分析
```

### 2.1 相机目标检测

使用 YOLO11n 预训练模型对 `CAM_FRONT` 图像进行目标检测，获得目标类别、置信度和二维边界框。

检测结果表示为：

\[
D_C=\{(b_i^C,c_i,s_i)\}
\]

其中：

- \(b_i^C\)：相机检测框；
- \(c_i\)：目标类别；
- \(s_i\)：检测置信度。

### 2.2 LiDAR 点云处理

使用 nuScenes 提供的 `LIDAR_TOP` 点云数据，通过体素降采样减少点云数量，再使用 DBSCAN 对三维点云进行聚类。

DBSCAN 根据空间距离将相邻点划分为不同簇，每个有效点云簇可计算其中心位置、空间尺寸和点数，并进一步形成三维几何候选框。

需要说明的是：当前方案中的 DBSCAN 主要用于提取几何候选区域，并不具备完整的三维语义分类能力。

### 2.3 坐标变换与点云投影

利用 nuScenes 提供的传感器标定参数和车辆位姿信息，将 LiDAR 坐标系中的点转换到 Camera 坐标系。

变换过程为：

\[
P_{global}=T_{global}^{ego}T_{ego}^{lidar}P_{lidar}
\]

\[
P_{camera}=T_{camera}^{ego}T_{global}^{camera^{-1}}P_{global}
\]

随后使用相机内参矩阵将三维点投影至二维图像平面：

\[
\begin{bmatrix}
u'\\v'\\w'
\end{bmatrix}
=
K
\begin{bmatrix}
X_c\\Y_c\\Z_c
\end{bmatrix}
\]

\[
u=\frac{u'}{w'},\qquad v=\frac{v'}{w'}
\]

通过上述过程，可以得到 LiDAR 点云在相机图像中的投影位置，并根据投影点计算聚类候选区域的二维边界框。

### 2.4 跨模态目标匹配

将 LiDAR 聚类候选框投影到相机图像平面，与 YOLO11n 输出的二维检测框进行 IoU 匹配。

IoU 定义为：

\[
IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

根据设定的匹配阈值，选择匹配程度较高的目标对，建立相机检测结果与 LiDAR 几何候选区域之间的关联。

### 2.5 多传感器融合

项目实现两种融合策略。

**（1）固定权重融合**

给定相机和 LiDAR 的固定融合权重：

\[
S_f=w_C S_C+w_L S_L
\]

其中：

\[
w_C+w_L=1
\]

融合边界框也采用相同的权重进行加权计算。

**（2）动态权重融合**

考虑到 LiDAR 点云质量会受到目标距离和有效点数量的影响，构造 LiDAR 可靠性评价函数：

\[
Q_L=\min\left(\frac{N}{40},1\right)
\exp\left(-\frac{d}{80}\right)
\]

其中：

- \(N\)：目标聚类中的有效点数量；
- \(d\)：目标与传感器之间的距离；
- \(Q_L\)：LiDAR 可靠性估计值。

根据可靠性动态调整 LiDAR 融合权重：

\[
w_L=0.45Q_L
\]

\[
w_C=1-w_L
\]

最终融合得分为：

\[
S_f=w_C S_C+w_L Q_L
\]

融合边界框通过相同的动态权重进行加权计算。

该动态权重策略属于启发式可靠性建模，实际效果需要通过实验验证。

## 3. 项目目录结构

```text
Sensor_Fusion/
│
├── data/
│   └── nuscenes/
│       ├── samples/
│       ├── sweeps/
│       ├── v1.0-mini/
│       └── maps/
│
├── models/
│   └── yolo11n.pt
│
├── src/
│   ├── __init__.py
│   ├── camera_detector.py
│   ├── lidar_detector.py
│   ├── geometry.py
│   ├── fusion.py
│   ├── evaluation.py
│   └── visualization.py
│
├── outputs/
│   ├── images/
│   ├── results/
│   └── summary.json
│
├── main.py
├── requirements.txt
└── README.md
```

主要文件说明：

| 文件 | 功能 |
|---|---|
| `main.py` | 主程序，负责实验流程和参数配置 |
| `camera_detector.py` | YOLO11n 相机目标检测 |
| `lidar_detector.py` | LiDAR 点云预处理与 DBSCAN 聚类 |
| `geometry.py` | 传感器坐标变换和点云投影 |
| `fusion.py` | 跨模态匹配及多传感器融合 |
| `evaluation.py` | Ground Truth 获取和评价指标计算 |
| `visualization.py` | 检测结果、点云投影和 BEV 可视化 |
| `models/yolo11n.pt` | YOLO11n 预训练权重 |
| `outputs/` | 保存实验结果和可视化图片 |

## 4. 环境配置

### 4.1 开发环境

推荐配置：

- 操作系统：Windows 10 / Windows 11
- Python：3.9 或 3.10
- IDE：PyCharm
- 深度学习框架：PyTorch
- GPU：支持 CUDA 的 NVIDIA 显卡（推荐）

### 4.2 安装依赖

创建虚拟环境：

```bash
conda create -n sensor_fusion python=3.10
conda activate sensor_fusion
```

安装 PyTorch：

请根据本机 NVIDIA 显卡驱动和 CUDA 环境，从 PyTorch 官方安装页面选择对应版本。

安装其他依赖：

```bash
pip install nuscenes-devkit
pip install ultralytics
pip install scikit-learn
pip install numpy
pip install opencv-python
pip install matplotlib
pip install pandas
pip install pyquaternion
```

也可以使用项目提供的依赖文件：

```bash
pip install -r requirements.txt
```

注意：PyTorch 建议单独安装，确保与本机 CUDA 环境兼容。

## 5. 数据集准备

本项目使用 nuScenes v1.0-mini 数据集。

数据集下载地址：

https://www.nuscenes.org/download

下载并解压后，将数据放置在项目的 `data/nuscenes/` 目录下。

目录结构示例：

```text
data/nuscenes/
├── samples/
│   ├── CAM_FRONT/
│   ├── LIDAR_TOP/
│   └── ...
│
├── sweeps/
│
├── v1.0-mini/
│   ├── sample.json
│   ├── sample_data.json
│   ├── calibrated_sensor.json
│   ├── ego_pose.json
│   └── ...
│
└── maps/
```

数据集路径需要与 `main.py` 中的 `DATAROOT` 保持一致。

例如：

```python
DATAROOT = os.path.join(
    PROJECT_ROOT,
    "data",
    "nuscenes"
)
```

如果数据集存放在其他位置，也可以修改为绝对路径：

```python
DATAROOT = r"D:\MultiSensorFusion\data\nuscenes"
```

## 6. 模型权重准备

本项目使用 YOLO11n 预训练模型。

将权重文件放入：

```text
models/yolo11n.pt
```

Ultralytics 官方模型文档：

https://docs.ultralytics.com/models/yolo11/

如果项目首次运行时无法找到模型权重，需要检查权重文件是否存在，以及 `main.py` 中的模型路径是否正确。

## 7. 程序运行

在项目根目录打开终端，运行以下命令。

### 7.1 基础测试

先使用一个样本测试整个流程：

```bash
python main.py --mode normal --samples 1
```

建议确认以下内容：

- 相机图像能够正常读取；
- YOLO11n 能够正常检测目标；
- LiDAR 点云能够正常读取和聚类；
- 坐标变换和点云投影正常；
- 融合结果能够正常生成；
- 输出目录中能够保存可视化结果。

### 7.2 相机单模态实验

```bash
python main.py --mode camera_only --samples 5
```

仅使用相机进行目标检测，作为 Camera-only 基线。

### 7.3 LiDAR 单模态实验

```bash
python main.py --mode lidar_only --samples 5
```

仅使用 LiDAR 进行点云处理和几何候选区域提取。

注意：当前 DBSCAN 方法不包含目标语义分类，因此 LiDAR-only 主要用于几何候选区域和点云可视化分析，不直接计算与相机语义检测相同含义的 F1 指标。

### 7.4 固定权重融合实验

```bash
python main.py --mode normal --fusion fixed --samples 5
```

使用固定权重完成相机和 LiDAR 的决策级融合。

### 7.5 动态权重融合实验

```bash
python main.py --mode normal --fusion dynamic --samples 5
```

根据 LiDAR 点云数量和目标距离动态调整传感器权重。

### 7.6 点云丢失实验

```bash
python main.py --mode drop30 --fusion dynamic --samples 5
```

随机丢弃部分 LiDAR 点云，模拟传感器数据缺失，分析融合方法对点云缺失的鲁棒性。

### 7.7 点云噪声实验

```bash
python main.py --mode noise --fusion dynamic --samples 5
```

通过向 LiDAR 点云添加高斯噪声，模拟测量误差，分析不同融合策略的表现。

说明：以上命令中的参数名称应与当前 `main.py` 保持一致。具体可选参数、默认值及支持的模式，以程序源码和 `python main.py --help` 的输出为准。

## 8. 实验设计

为了分析不同融合方法的效果，设计以下实验：

| 实验编号 | 实验方案 | 实验目的 |
|---|---|---|
| 1 | Camera-only | 建立相机检测基线 |
| 2 | LiDAR-only | 分析点云几何候选提取效果 |
| 3 | Fixed Fusion | 分析固定权重融合效果 |
| 4 | Dynamic Fusion | 分析动态权重融合效果 |
| 5 | Point Drop | 分析点云丢失情况下的鲁棒性 |
| 6 | Gaussian Noise | 分析点云噪声情况下的鲁棒性 |

建议在相同的验证样本上运行各组实验，确保比较条件一致。

可以进一步改变点云丢失比例和噪声标准差，观察不同传感器质量条件下的融合表现。

## 9. 评价指标

本项目使用 Precision、Recall 和 F1-score 评价具有语义类别的相机检测及融合检测结果。

### 9.1 Precision

精确率表示模型检测结果中正确检测目标的比例：

\[
Precision=\frac{TP}{TP+FP}
\]

### 9.2 Recall

召回率表示真实目标中被正确检测出来的比例：

\[
Recall=\frac{TP}{TP+FN}
\]

### 9.3 F1-score

F1-score 综合考虑精确率和召回率：

\[
F1=\frac{2\times Precision\times Recall}
{Precision+Recall}
\]

### 9.4 IoU 匹配阈值

项目采用 IoU=0.5 作为预测框与 Ground Truth 匹配的判定阈值。

当前评价方式是将 nuScenes 三维 Ground Truth 框投影到相机图像平面，再与二维预测框进行匹配。

因此，该评价结果属于基于二维投影框的检测评价，**不等同于 nuScenes 官方三维检测指标 mAP 或 NDS**。

此外，DBSCAN 本身不提供语义类别，LiDAR-only 的几何候选结果不应直接与 Camera-only 的语义检测 F1 进行同口径比较。

## 10. 实验结果输出

程序运行后，实验结果保存在 `outputs/` 目录下。

主要结果包括：

- 相机目标检测可视化结果；
- LiDAR 点云投影图；
- LiDAR 聚类候选框投影图；
- LiDAR BEV 鸟瞰图；
- 多传感器融合检测结果；
- Ground Truth 可视化结果；
- 每帧实验统计数据；
- 实验汇总 JSON 文件。

其中：

| 文件类型 | 内容 |
|---|---|
| Camera 可视化图 | YOLO11n 检测结果 |
| LiDAR Projection 图 | 原始 LiDAR 点云在相机图像上的投影 |
| LiDAR Boxes 图 | DBSCAN 几何候选框投影 |
| BEV 图 | LiDAR 点云俯视分布 |
| Fusion 图 | 相机与 LiDAR 融合结果 |
| `summary.json` | 实验整体评价指标 |
| `frame_statistics.csv` | 每帧检测与实验统计数据 |

具体输出文件名和目录层级以当前 `main.py` 的实现为准。

## 11. 参数调整建议

当检测效果不理想时，可以从以下几个方面调整参数。

### 11.1 YOLO 检测参数

- `conf`：置信度阈值；
- `imgsz`：模型输入图像尺寸。

适当调整置信度阈值，可以平衡误检与漏检。

### 11.2 DBSCAN 参数

- `eps`：邻域搜索半径；
- `min_samples`：形成核心点所需的最小样本数；
- `voxel_size`：体素降采样尺寸。

其中：

- `eps` 过小可能导致同一目标被分割成多个簇；
- `eps` 过大可能导致相邻目标合并；
- `min_samples` 过大可能导致小目标被过滤；
- `voxel_size` 过大可能损失目标的几何细节。

### 11.3 融合参数

- 固定融合权重；
- 动态融合最大权重；
- LiDAR 可靠性函数中的距离衰减参数；
- 跨模态 IoU 匹配阈值。

建议通过多组实验比较参数变化对最终结果的影响，而不是只根据单帧可视化结果判断算法优劣。

## 12. 常见问题

### 12.1 `unexpected keyword argument 'voxel_size'`

如果出现：

```text
TypeError: __init__() got an unexpected keyword argument 'voxel_size'
```

说明 `main.py` 创建 `LidarDetector` 时传入了 `voxel_size`，但 `lidar_detector.py` 的构造函数没有定义该参数。

需要确保构造函数包含：

```python
def __init__(
    self,
    eps=0.8,
    min_samples=8,
    voxel_size=0.15
):
    self.eps = eps
    self.min_samples = min_samples
    self.voxel_size = voxel_size
```

### 12.2 `PointCloud.rotate` 旋转矩阵维度错误

如果出现：

```text
ValueError: shapes (4,) and (3,N) not aligned
```

说明将四元数直接传给了需要 3×3 旋转矩阵的函数。

可以使用：

```python
rotation_matrix = Quaternion(rotation).rotation_matrix
pc.rotate(rotation_matrix)
```

### 12.3 LiDAR 投影图显示的是矩形框而不是点云

需要区分：

- 点云投影：绘制每个 LiDAR 点在图像上的投影位置；
- 检测框投影：绘制 DBSCAN 聚类结果形成的候选框。

如果希望显示原始点云，应将所有有效 LiDAR 点投影到图像上，再使用 `cv2.circle()` 绘制，而不是调用只绘制检测框的函数。

### 12.4 点云投影位置不正确

优先检查：

1. `calibrated_sensor` 标定参数是否正确读取；
2. `ego_pose` 是否使用当前传感器对应的位姿；
3. LiDAR 到 Camera 的变换矩阵方向是否正确；
4. 相机内参矩阵是否正确；
5. 是否过滤了相机坐标系中深度小于等于零的点。

nuScenes 中不同传感器的采样时间可能存在差异。使用各自的 ego pose 可以补偿车辆位姿变化，但不能完全补偿目标自身运动。

### 12.5 数据集无法读取

检查：

- `DATAROOT` 是否正确；
- `samples/` 是否存在；
- `v1.0-mini/` 是否存在；
- 数据集版本是否为 `v1.0-mini`；
- nuScenes devkit 是否正确安装。

### 12.6 CUDA 不可用

检查 PyTorch 是否安装了支持当前 CUDA 环境的版本：

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

如果返回 `False`，需要检查 PyTorch 安装版本和 NVIDIA 驱动环境。

## 13. 项目特点与局限性

### 项目特点

1. 实现了相机与 LiDAR 两种传感器数据的读取和处理。
2. 利用 nuScenes 标定信息完成跨传感器坐标变换。
3. 实现了从 LiDAR 三维点云到相机二维图像的投影。
4. 通过 IoU 实现不同模态检测结果的关联。
5. 实现固定权重和动态权重两种决策级融合方案。
6. 设计点云缺失与噪声实验，分析融合算法的鲁棒性。

### 当前方案的局限性

1. DBSCAN 主要提取几何候选区域，缺少完整的三维语义识别能力。
2. 当前融合方法依赖二维投影框和 IoU 匹配，遮挡及投影重叠可能影响关联准确性。
3. 动态权重函数采用启发式设计，尚需进一步实验验证和优化。
4. 当前评价基于二维投影 Ground Truth，不是完整的三维目标检测评价。
5. 对动态目标的时间同步和运动补偿尚不充分。

后续可以考虑引入 PointPillars、CenterPoint 等三维目标检测模型，进一步提升 LiDAR 分支的语义检测能力，并探索更完善的特征级融合方法。

## 14. 参考资料

1. nuScenes Dataset: https://www.nuscenes.org/
2. 项目用的数据集：https://www.nuscenes.org/data/v1.0-mini.tgz
3. Ultralytics YOLO Documentation: https://docs.ultralytics.com/
4. Scikit-learn DBSCAN Documentation: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html
5. nuScenes Devkit: https://github.com/nutonomy/nuscenes-devkit
6. PyTorch Documentation: https://pytorch.org/docs/stable/index.html

---

