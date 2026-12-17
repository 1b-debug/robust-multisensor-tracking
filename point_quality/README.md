# PointNet 风格候选质量估计 / LiDAR proposal quality

[研究协议与标签定义 / Protocol](protocol.md) · [点集与推理 / Inference](__init__.py) · [训练 / Training](train.py) · [恢复验证 / Recovery](verify.py)

几何聚类先独立产生候选。每个局部点集按 xyz 排序并固定取 64 行，短点集循环填充，减全簇均值再按 4 米缩放。学习目标是候选中心附近是否存在同类有效标注。训练时仅用三维中心和投影视场判定监督，推理只读激光雷达点。该概率不能代替实例级匹配。一个目标周围的多个候选都可能得到正标签。训练监督覆盖左相机视场，视野外质量属于外推。

The shared map φ applies three affine layers and ReLU per point. Coordinate-wise maxima feed a two-layer classifier with a sigmoid probability. A fixed lexicographic order makes subsampling invariant to the incoming point order. The binary loss is the negative mean of y log p + (1−y) log(1−p), evaluated from logits for numerical stability. The point-count heuristic and network share candidate geometry. In QI the scalar replaces the quality input to observation covariance. Thresholding at 0.50 is a separate exploratory test that discards proposals and keeps the original covariance input.

## 本地复现 / Local reproduction

执行目录是旗舰仓库根目录。示例假设已按项目说明取得 KITTI 数据，且仓库位于工作区的 repos 下。训练用 Python 3.11、PyTorch 2.8.0、NumPy 2.4.6、OpenCV 5.1.0.95。CPU 三线程。预处理会核对冻结划分、标定、标签和各序列点云 CRC。使用全新输出目录。每轮训练都会保留断点，重复调用 full 可恢复最近一次完整 epoch，跳过已验证的终点。

Run from the flagship repository root. The examples use a sibling data directory and a fresh experiment directory two levels above it. A missing source frame fails preprocessing except for the four absent scans declared in the split. The study launcher runs the pilot process, resumes at epoch one, compares the effective trajectory against uninterrupted training and requires this audit before full training.

```text
python -m point_quality.test_quality -v
python -m point_quality.prepare ../../data/kitti/training ../../experiments/pointnet/cache 0000 0001 0002 0003 0004 0005 0006 0007 0008 0009
python -m point_quality.study ../../experiments/pointnet pilot
python -m point_quality.study ../../experiments/pointnet full
python -m point_quality.study ../../experiments/pointnet audit
```

主集成模型位于实验目录的 `pointnet-v1-s17/quality.npz`。其余两个种子保留作重复试验。检查 `paired.json` 的样本数、阳性数、Brier、AP 和阈值诊断。开发序列 0000 只用于接口自检。独立评测请按旗舰协议另行运行。

The Python inference interface is `PointQuality(path).apply(lidar_candidates(scan, calibration))`. Each returned observation retains the geometry, index order, support count and original score. Only quality changes. Empty groups score zero. For full-sequence release evidence use the separate tracking evaluation, since candidate classification and tracking have different denominators.

PointNet architecture concept © Qi et al., [CVPR 2017](https://arxiv.org/abs/1612.00593). The reliability adaptation and experiment implementation were developed with Codex. KITTI [dataset terms](https://www.cvlibs.net/datasets/kitti/) apply to data and applicable derivatives. Keep cached point sets and original labels local.
