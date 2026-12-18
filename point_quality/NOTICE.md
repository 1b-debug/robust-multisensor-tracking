# Point quality exports / 点云质量模型

The release bundle point-quality-v1.zip contains three 64-point scalar quality estimators trained here on KITTI Tracking sequences 0001–0009, a training receipt and step logs. They were trained from random initialization. The package contains no raw scans, imagery, labels or third-party model weights. It is provided for noncommercial study under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), including attribution, noncommercial use and share-alike requirements. This notice applies only to that archive.

Source data © Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun and the [KITTI team](https://www.cvlibs.net/datasets/kitti/). Cite Geiger, Lenz and Urtasun, CVPR 2012, and Geiger et al., IJRR 2013. Transformation by 1b-debug with Codex, 2026. Geometric clusters were sampled and used to train a shared MLP with max pooling. See the [protocol](protocol.md) and [PointNet paper](https://arxiv.org/abs/1612.00593). No endorsement by the dataset authors is implied.

模型由本项目随机初始化训练，单独的点云模型压缩包按上述署名、非商业、相同方式共享条款提供。保留本说明与出处。验证校验和后解压，根目录可作为矩阵程序的 POINTS 参数。
