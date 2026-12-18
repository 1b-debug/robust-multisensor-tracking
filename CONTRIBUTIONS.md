# 研究分工与版本 / Contributions and versions

**1b-debug** 选定机器人感知、状态估计与运动控制方向，提出从零训练诉求，指定任务书、证据门槛、发布范围和身份边界。**Codex** 依据已有项目完成文献梳理、程序实现、实验调度、结果复核、文稿和演示。分工不代表个人独立手写、论文发表、外部同行评审或熟练度证明。

**1b-debug** selected the subject, scratch-training requirement, scope, evidence criteria and publication boundaries. **Codex** used the earlier projects to implement, execute, check, analyze and document this study. Separate model contexts checked portions of the work. The repository makes no claim of external peer review, sole manual authorship or individual proficiency.

## 版本映射 / Git history

| Flagship revision | Evidence and implementation / 对应工作 |
|---|---|
| `892076b` | KITTI split and coordinates / 数据分组和坐标 |
| `71e9d37` | Shared point network, labels, pilot and deterministic resume / 点集学习及恢复 |
| `b766be2` | Stereo depth, clustering, ego motion, 3D tracking, caching, scoring and AB3DMOT core / 双目、点云、跟踪与评测 |
| `b6116dfca1e16edfa108f288189f4d816a3c4abc` | H4 frozen 2026-12-17 16:08:25 UTC+08 / 闭环冻结 |
| `714ece2`, `4a449a5` | H4 outcome and repair of timing axes from the original traces / 结果与耗时列更正 |
| `7457fe1` | Offline risk audit / 离线风险核验 |
| `f60baff7aeffbafc3cfc023e30a395694d94c87e` | H1–H3 frozen 2026-12-17 16:22:03 UTC+08 / 三维矩阵冻结 |
| `3d3c7f8` | Table generation, point scoring, component pins and CI / 汇总与依赖校验 |

The formal versions above predate the generated reports. Read the current tables and analysis tools alongside the recorded source revisions. The H4 default accepts single-sensor births. KITTI uses paired births and equal initial covariance in the primary fusion comparison. The later flag enabling equal initialization defaults off in the simulation. Replaying the 78 scenarios on `3d3c7f8` reproduced all 24 paired differences and the failure trajectory table.

正式提交记录算法和协议。汇总脚本和报告在其后加入。闭环允许单传感器起轨，KITTI 主融合比较要求双路配对起轨并统一初始协方差。后加入的统一初始协方差开关在仿真中默认关闭。复跑全部 78 条场景，24 对差值和失败案例表与记录一致。

## 同级依赖 / Sibling sources

[Component verifier](components.py) checks selected source files at the revisions below. It does not certify arbitrary changes to an existing checkout. Use a fresh parent directory for the full combination.

| Repository | Pinned revision | Actual use / 实际调用 |
|---|---|---|
| [robotics-state-estimation](https://github.com/1b-debug/robotics-state-estimation) | `2d16cc962db8e5610643745bef3c0cc247191231` | KF predict/update, native bridge, adaptive R / 滤波与自适应 |
| [mot17-kalman-tracker](https://github.com/1b-debug/mot17-kalman-tracker) | `472937f0d7410775da83147040ee5dad52d7ebb7` | Lifecycle, missed frames, deletion / 生命周期 |
| [vehicle-path-tracking](https://github.com/1b-debug/vehicle-path-tracking) | `1c986a7f7d2ac22e0c2e8d09644a6600de03b5d1` | Kinematic bicycle, steering limits, Pure Pursuit / 动力学与横向控制 |
| [coco2017-scratch-detector](https://github.com/1b-debug/coco2017-scratch-detector) | `621fffb5d5f34e04c6dba9d9e68b14617ede9c40` | ONNX Runtime boxes on real and rendered images / 实际图像检测 |

H4 recorded COCO revision `e136d3a88f404fe89bbbbf0f8ea9846a8bf66a7d`, which has the same detector.py. Its box matrix bypasses this detector. The raw intervention exercises it. [Attribution and license boundaries](LICENSE.md) cover the literature and third-party software.
