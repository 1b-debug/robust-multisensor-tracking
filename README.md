# 传感器退化下的多模态融合、三维跟踪与驾驶控制

[版本记录与附件校验](CHANGELOG.md)

[视频演示](talk/fusion.mp4) · [复核报告](docs/report.md) · [离线回放](talk/replay.html) · [技术报告 PDF](paper/zh.pdf) · [研究汇报](talk/research.pdf) · [实测表](results/tracking-v1/tracking.csv) · [复现](docs/reproduce.md)

**光线变暗或点云变稀时，降低可疑观测的权重能否让车辆轨迹更稳定？** 在 KITTI Tracking 的 7 个留出序列上，自适应融合 QI 比固定融合 F 的内部三维 HOTA 平均高 **0.157 点**。只有 3 个序列改善，95% 地理块重采样区间为 [−0.204, +0.436]。结果未达到预注册的 +0.5 点门槛。

![11 种退化条件的配对差与区间，低照改善而联合退化下降](paper/tracking.png)

低照下差值为 +1.003 点，联合退化为 −0.401 点。按事先规定的顺序，第一处诊断匹配分歧在序列 0010 第 2 帧。两组对轨迹 1 都接受了同一观测。QI 将观测噪声协方差乘以 2.244，三维 IoU 为 0.246，F 为 0.278，分落诊断阈值 0.25 两侧。HOTA 本身在 19 个阈值上计算。

## 从观测到轨迹

[双目视觉与点云候选](sensors.py) → [标定与自车补偿](geometry.py) → [配对、分配与滤波](fusion.py) → [预测与风险](contracts/README.md) → [评分](evaluation/README.md)。历史自训六类 YOLO11n 配合 SGBM 估深，激光雷达独立聚类。相机模型由随机初始化在 COCO 2,400 图上训练。新一轮 TinyDet 和官方预训练对照单列在 [检测仓库](https://github.com/1b-debug/coco2017-scratch-detector)。

$$
R_{s,t}=R_{s,0}\,\mathrm{clip}\left(
[1+3(1-q_{s,t})^2]\,
\frac{2+\sum_{j\in W_{s,t}}\min(\mathrm{NIS}_{s,j}/3,6)}
{2+|W_{s,t}|},\,0.5,\,8\right).
$$

每条轨迹的传感器 $s$ 使用世界系基准协方差和当帧质量 $q$。窗口 $W$ 只含此前最多 8 次通过门控的三维归一化新息平方。F 固定倍率为 1，Q 仅用质量，I 仅用历史，QI 组合两项。起轨使用相同的未缩放协方差。缺测只预测，超过保留期才删除。降低中心更新权重无法直接修正错误的框尺寸或航向。

| 检验 | 配对观测 | 解释 |
|---|---|---|
| H2 互补性 | QI−Q +0.118 点，QI−I −0.066 点 | 未达到两项均 +0.25 点的要求 |
| H3 原 ID 恢复 | 双路中断 20 帧，保留 12 → 24 帧，恢复 0 → 42 / 57 | 短保留必然过期，5 帧中断反而从 67 降到 64 / 77 |
| 点云学习 | 67,246 个候选上 Brier 从 0.285 降至 0.065–0.067 | 3 个种子的跟踪差为 +0.205、+0.274、+0.229 点，均未到 +0.5 点 |
| H4 闭环 | 18 个退化配对的最小间距均差 +0.00329 m | 未到 +0.25 m，理想状态组也因规划遗漏穿越而在 3.1 s 碰撞 |

[预注册与停止规则](docs/tracking-v1.md) · [逐序列和区间](results/tracking-v1/summary.json) · [点云训练](point_quality/README.md) · [候选指标](results/tracking-v1/point.json) · [闭环 78 次运行](results/h4-v1/README.md) · [CARLA 反馈复查](carla_probe/README.md)

## 用公开表格验证结果

在仓库根目录用 Python 3.11 运行 `python review.py`，只需标准库。检查 1,470 行跟踪表、77 个主比较配对、24 个闭环配对和 32 帧离线回放。应看到 +0.157 点与 +0.00329 m。逐序列贡献、图表来源和失败原因见[复核报告](docs/report.md)。

## 本机运行

在独立父目录下检出本仓库，使用 Windows x64、Git 和 uv。命令会在同级目录检出 4 个固定版本组件。无需 KITTI 或模型即可运行框级制动演示。每次选择未占用的输出目录。离线回放请下载 HTML 后用浏览器打开。

~~~powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
.venv\Scripts\python.exe components.py --fetch
.venv\Scripts\python.exe -m simulation demo runs/demo
.venv\Scripts\python.exe -m simulation.verify runs/demo
~~~

预期输出为 `brake-700-QI-normal`，最小间距约 3.424 m，完成通过，验证计数 1。详见[安装、原始检测与完整实验](docs/reproduce.md)。

## 适用边界与来源

KITTI 有标注序列按 9 / 5 / 7 划分。训练、开发、评估按[序列与地理块](docs/coordinates.md)隔离，未核实 Raw 行程。行人仅 5 个评估序列非空。二维使用 TrackEval 的 KITTI 口径，三维保留二维可见性筛选，仅用于本地研究。真实序列只离线回放。闭环采用两个脚本，框级正式实验与原始双目、点云反馈测试分别报告。单机无检测缓存的 294 帧 CPU 测试预热后约 2.74 帧/秒，未达到 10 Hz 的标称频率。[计时范围与分位数](results/tracking-v1/benchmark.json)

参考 AB3DMOT、PointNet 和 HOTA 等[研究工作](paper/portfolio.bib)。[版本与实验来源](CONTRIBUTIONS.md) · [许可与素材来源](LICENSE.md)
