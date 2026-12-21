# PointNet 风格候选质量估计

[研究协议](protocol.md) · [点集与推理](__init__.py) · [训练](train.py) · [恢复验证](verify.py)

几何聚类先独立产生候选。每个局部点集按 xyz 排序并固定取 64 行，短点集循环填充，减全簇均值再按 4 米缩放。学习目标是候选中心附近是否存在同类有效标注。训练时仅用三维中心和投影视场判定监督，推理只读激光雷达点。该概率不能代替实例级匹配。一个目标周围的多个候选都可能得到正标签。训练监督覆盖左相机视场，视野外质量属于外推。

三层共享映射后按通道最大池化，分类器输出经 sigmoid 转为概率。训练从原始输出直接计算二元交叉熵。主比较仅替换 QI 的质量因子，探索组仅按 0.50 删框。

## 本地复现

执行目录是旗舰仓库根目录。示例假设已按项目说明取得 KITTI 数据，且仓库位于工作区的 repos 下。训练用 Python 3.11、PyTorch 2.8.0、NumPy 2.4.6、OpenCV 5.1.0.95。CPU 三线程。预处理会核对冻结划分、标定、标签和各序列点云 CRC。使用全新输出目录。每轮训练都会保留断点，重复调用 full 可恢复最近一次完整 epoch，跳过已验证的终点。

除登记的四帧外缺帧即报错。训练前必须完成预实验，从首轮恢复并与连续训练轨迹核对。

```text
python -m point_quality.test_quality -v
python -m point_quality.prepare ../../data/kitti/training ../../experiments/pointnet/cache 0000 0001 0002 0003 0004 0005 0006 0007 0008 0009
python -m point_quality.study ../../experiments/pointnet pilot
python -m point_quality.study ../../experiments/pointnet full
python -m point_quality.study ../../experiments/pointnet audit
```

主集成模型位于实验目录的 `pointnet-v1-s17/quality.npz`。其余两个种子保留作重复试验。检查 `paired.json` 的样本数、阳性数、Brier、AP 和阈值诊断。开发序列 0000 只用于接口自检。独立评测请按旗舰协议另行运行。

推理调用 `PointQuality(path).apply(lidar_candidates(scan, calibration))`，仅改质量，保留几何、顺序、支持数与原评分，空集零分。候选和跟踪分母不同。

PointNet 架构 © Qi 等，[CVPR 2017](https://arxiv.org/abs/1612.00593)。数据及适用衍生物遵守 [KITTI 条款](https://www.cvlibs.net/datasets/kitti/)，缓存与标注仅留本地。
