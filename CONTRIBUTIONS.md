# 版本与实验来源

跟踪评测和闭环实验分别冻结代码。复算时，先核对下表中的提交，再检查各组件的固定版本。

## 版本映射

| 融合库版本 | 对应工作 |
|---|---|
| `892076b` | 数据分组和坐标 |
| `71e9d37` | 点集学习及恢复 |
| `b766be2` | 双目、点云、跟踪与评测 |
| `b6116dfca1e16edfa108f288189f4d816a3c4abc` | 闭环冻结（2026-12-17 16:08:25 UTC+08） |
| `714ece2`, `4a449a5` | 结果与耗时列更正 |
| `7457fe1` | 离线风险核验 |
| `f60baff7aeffbafc3cfc023e30a395694d94c87e` | 三维矩阵冻结（2026-12-17 16:22:03 UTC+08） |
| `3d3c7f8` | 汇总与依赖校验 |

正式提交记录算法和协议。汇总脚本和报告在其后加入。闭环允许单传感器起轨，KITTI 主融合比较要求双路配对起轨并统一初始协方差。后加入的统一初始协方差开关在仿真中默认关闭。复跑全部 78 条场景，24 对差值和失败案例表与记录一致。

## 同级依赖

[版本校验](components.py)检查以下提交的指定源码，不能证明既有副本的任意改动兼容。请在新父目录中复现。

| 仓库 | 固定版本 | 实际调用 |
|---|---|---|
| [robotics-state-estimation](https://github.com/1b-debug/robotics-state-estimation) | `2d16cc962db8e5610643745bef3c0cc247191231` | 滤波与自适应 |
| [mot17-kalman-tracker](https://github.com/1b-debug/mot17-kalman-tracker) | `472937f0d7410775da83147040ee5dad52d7ebb7` | 生命周期 |
| [vehicle-path-tracking](https://github.com/1b-debug/vehicle-path-tracking) | `1c986a7f7d2ac22e0c2e8d09644a6600de03b5d1` | 动力学与横向控制 |
| [coco2017-scratch-detector](https://github.com/1b-debug/coco2017-scratch-detector) | `621fffb5d5f34e04c6dba9d9e68b14617ede9c40` | 实际图像检测 |

H4 记录的检测版本 e136d3a88f404fe89bbbbf0f8ea9846a8bf66a7d 与上表的 detector.py 相同。框级矩阵跳过检测，原始干预才实际使用。[许可与来源](LICENSE.md)列出引用和第三方软件。
