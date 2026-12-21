# 点云质量模型

本说明仅适用于 point-quality-v1.zip，包含用 KITTI Tracking 0001–0009 训练的三个 64 点质量估计器、训练凭据和步日志，无原始扫描、图片、标签或第三方模型权重。仅供非商业学习，采用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。

源数据 © Andreas Geiger、Philip Lenz、Christoph Stiller、Raquel Urtasun 及 [KITTI 团队](https://www.cvlibs.net/datasets/kitti/)。引用 Geiger、Lenz、Urtasun（CVPR 2012）及 Geiger 等（IJRR 2013）。2026 年，1b-debug 项目对几何簇采样，并训练共享 MLP 与最大池化模型。见[协议](protocol.md)与 [PointNet 原文](https://arxiv.org/abs/1612.00593)。数据作者未作背书。

模型由本项目随机初始化训练，单独的点云模型压缩包按上述署名、非商业、相同方式共享条款提供。保留本说明与出处。验证校验和后解压，根目录可作为矩阵程序的 POINTS 参数。
