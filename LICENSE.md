# 许可、来源和公开范围

核对日期为 2026 年 12 月 17 日。此处不授权使用第三方图片、权重或仿真资产。

1b-debug 在适用范围内保留原创内容的权利。公开展示未另行授予软件或数据许可。超出法律和平台条款允许范围的使用请先核实授权。各同级仓库及第三方组件适用原有条款。本文列出实际来源与分发边界。

## 数据与材料

point-quality-v1.zip 另有[署名与许可](point_quality/NOTICE.md)。

| 来源和版本 | 用途与条款 | 公开范围 |
|---|---|---|
| [Geiger、Lenz、Urtasun 等，KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) | [KITTI 条款](https://www.cvlibs.net/datasets/kitti/)，CC BY-NC-SA 3.0。使用有标签训练序列跟踪、学习点云及提供仿真纹理。 | 仅序列编号、摘要、测量、汇总和图表，不含传感器文件、标签、纹理、图片或视频片段。 |
| [COCO Consortium, 2017](https://cocodataset.org/#termsofuse) | 历史六类检测训练。标注为 CC BY 4.0，图片权利依各贡献者而定。 | 仅方法和数值，不含图片或标注。 |
| [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) | 同级项目随机初始化训练，适用 AGPL-3.0 或单独商业条款。 | 未确认历史导出的再分发权限，不含上游包、权重或转换的 ONNX。请依适用权限参考[训练配方](docs/reproduce.md)，复训无法保证逐字节一致。 |
| [CARLA 团队，0.9.16](https://github.com/carla-simulator/carla/tree/0.9.16) | 仿真代码 MIT，项目资产 CC BY 4.0，引擎与第三方另有条款。 | 仅客户端与汇总，无服务端、地图、引擎或缓冲。 |
| 1b-debug，[实现记录](CONTRIBUTIONS.md) | 研究代码、方法说明、跟踪统计、双车脚本及演示。 | [图表](paper/figures.py)、[回放](talk/replay.html)与[视频](talk/fusion.mp4)来自本项目数值和仿真几何，不含道路实拍。 |

## 方法与外部依赖

Weng 等的 [AB3DMOT](https://arxiv.org/abs/2008.08063) 为[本地基线](evaluation/README.md)提供依据。共享点映射和对称池化参考 Qi 等的 [PointNet](https://arxiv.org/abs/1612.00593)。本地输入、目标或评估协议有所不同。Luiten 等的 HOTA 由 TrackEval 计算。见[文献](paper/portfolio.bib)。未复制原文或插图。

依赖另装，见[版本清单](requirements.txt)与[环境说明](docs/reproduce.md)。编解码、BLAS 和几何库等随附组件遵守各包声明。

| 上游与版本 | 用途 | 包声明条款 |
|---|---|---|
| [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0, [pycocotools](https://pypi.org/project/pycocotools/2.0.11/) 2.0.11 | 跟踪指标与评测环境 | MIT, FreeBSD 包声明 |
| [NumPy](https://numpy.org/) 2.4.6, [SciPy](https://scipy.org/) 1.17.1, [Shapely](https://shapely.readthedocs.io/) 2.2.0 | 数值、分配及几何核验 | BSD 系列 及随附声明 |
| [OpenCV](https://opencv.org/) 5.1.0.95 Python wheel, [ONNX Runtime](https://onnxruntime.ai/) 1.24.4 | 双目、解码与模型执行 | Apache-2.0, MIT |
| [PyTorch](https://pytorch.org/) 2.8.0 | 训练与数值核验 | BSD-3-Clause 及随附声明 |
| [psutil](https://github.com/giampaolo/psutil) 7.2.2, [Matplotlib](https://matplotlib.org/) 3.11.2 | 资源统计与制图 | BSD-3-Clause, Matplotlib 许可 |
| [pytest](https://pytest.org/) 9.2.0, [Ruff](https://github.com/astral-sh/ruff) 0.17.7 | 测试与静态检查 | MIT |
| [Eigen](https://gitlab.com/libeigen/eigen) 3.4.0, [GoogleTest](https://github.com/google/googletest) 1.15.2 | 状态估计本地构建 | MPL-2.0 稠密矩阵头文件, BSD-3-Clause |

[四个同级仓库](CONTRIBUTIONS.md)各自检出。状态估计采用 MIT，其余见各仓声明。此处不捆绑依赖源码或编译库。
