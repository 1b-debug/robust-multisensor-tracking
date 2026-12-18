# 许可、来源和公开范围 / Rights and provenance

Reviewed 2026-12-17. 1b-debug retains rights where applicable in original material. Public display does not grant a separate software or data license. Check permissions before reuse beyond applicable law and GitHub terms. The separate repositories, third-party dependencies and cited work keep their own terms. Nothing here authorizes use of third-party images, weights or simulation assets.

1b-debug 在适用范围内保留原创内容的权利。公开展示未另行授予软件或数据许可。超出法律和平台条款允许范围的使用请先核实授权。各同级仓库及第三方组件适用原有条款。本文列出实际来源与分发边界。

## Data and authored material / 数据与材料

The separately packaged point-quality-v1.zip has its own [attribution and terms](point_quality/NOTICE.md). 点云模型包单列来源与许可。

| Source and version | Role and terms | Distribution boundary / 公开范围 |
|---|---|---|
| [Geiger, Lenz, Urtasun and collaborators, KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) | [KITTI terms](https://www.cvlibs.net/datasets/kitti/), CC BY-NC-SA 3.0. Labeled training sequences for tracking, point learning and a simulation texture. | Sequence IDs, file digests, measurements, aggregate counts and charts. No sensor dumps, labels, textures, imagery or original clips. 原始文件请自行按条款取得。 |
| [COCO Consortium, 2017](https://cocodataset.org/#termsofuse) | Historical six-class detector training. Annotations CC BY 4.0. Image rights depend on original contributors. | Methods and numerical measurements only. 不含 COCO 图片或标注。 |
| [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) | Historical randomly initialized detector trained by the sibling project. Upstream AGPL-3.0 or separate commercial terms. | No upstream package, weights or converted YOLO ONNX file. Redistribution conditions for this historical export were not cleared. Use the [recipe](docs/reproduce.md) with applicable rights. 复训不保证逐字节复现历史导出。 |
| [CARLA team, 0.9.16](https://github.com/carla-simulator/carla/tree/0.9.16) | Simulator code MIT, project assets CC BY 4.0 with separate engine and third-party terms. | Client scripts and aggregate measurements. No server, maps, engine or captured buffers. 仅提供客户端代码和汇总。 |
| 1b-debug, [implementation record](CONTRIBUTIONS.md) | Study code, mathematical exposition, tracking statistics, original scripted two-vehicle scenarios and presentation. | Numerical plots rebuilt by [figures.py](paper/figures.py). The [offline replay](talk/replay.html) renders simulated geometry. No road footage. 图表与仿真演示源于本项目记录。 |

## Methods and external components / 方法与外部依赖

[AB3DMOT](https://arxiv.org/abs/2008.08063) by Weng et al. motivates the [local baseline](evaluation/README.md). [PointNet](https://arxiv.org/abs/1612.00593) by Qi et al. motivates the shared point maps and symmetric pooling. The local implementations use different inputs, objectives or evaluation protocols. Luiten et al.'s HOTA is computed with TrackEval. Further references appear in the [bibliography](paper/portfolio.bib). 本地实现与原文对照的差异见各模块协议，未复制论文全文或插图。

Install the following separately. Version numbers for Python packages are pinned in [requirements.txt](requirements.txt) and the [environment instructions](docs/reproduce.md). Binary distributions can include additional notices, especially codecs, BLAS and geometry libraries. The package notices govern those bundled dependencies.

| Upstream maintainers and release | Use | Stated package terms |
|---|---|---|
| [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0, [pycocotools](https://pypi.org/project/pycocotools/2.0.11/) 2.0.11 | Tracking metrics and evaluation environment | MIT, FreeBSD package notice |
| [NumPy](https://numpy.org/) 2.4.6, [SciPy](https://scipy.org/) 1.17.1, [Shapely](https://shapely.readthedocs.io/) 2.2.0 | Numeric operations, assignment and geometry checks | BSD-family plus bundled notices |
| [OpenCV](https://opencv.org/) 5.1.0.95 Python wheel, [ONNX Runtime](https://onnxruntime.ai/) 1.24.4 | Stereo, decoding and model execution | Apache-2.0, MIT |
| [PyTorch](https://pytorch.org/) 2.8.0 | Training and numerical verification | BSD-3-Clause plus bundled notices |
| [psutil](https://github.com/giampaolo/psutil) 7.2.2, [Matplotlib](https://matplotlib.org/) 3.11.2 | Resource accounting and plots | BSD-3-Clause, Matplotlib license |
| [pytest](https://pytest.org/) 9.2.0, [Ruff](https://github.com/astral-sh/ruff) 0.17.7 | Test and lint | MIT |
| [Eigen](https://gitlab.com/libeigen/eigen) 3.4.0, [GoogleTest](https://github.com/google/googletest) 1.15.2 | Native estimation sibling build | MPL-2.0 dense headers, BSD-3-Clause |

The [four sibling repositories](CONTRIBUTIONS.md) supply runtime code through separate checkouts. The state estimation library uses MIT. The others have their own notices. No dependency source tree or compiled library is bundled here.
