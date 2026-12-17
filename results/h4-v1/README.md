# 融合权重与闭环间距 / Does adaptive weighting improve clearance?

[冻结协议](../../simulation/protocol.md) · [78 条轨迹统计](runs.csv) · [24 对差值](paired.csv) · [组均值和分母](summary.json) · [首个失败案例](case.csv)

2026-12-17 16:08:25 +08:00 冻结 H4，旗舰提交 `b6116dfca1e16edfa108f288189f4d816a3c4abc`。两个脚本，每个脚本使用 101、202、303 三个种子。O 使用当前理想状态，V 使用视觉，F 固定观测噪声，QI 联合质量和新息。此表使用框级误差模型。检测器和原始双目点云反馈干预另测。

**H4 未获支持。** 18 个退化配对的最小间距均值差 QI−F 为 +0.00329 m，低于 +0.25 m。6 个正常配对为 +0.16878 m。两组通行时间差均为 −0.01667 s。F 与 QI 全部完成，无碰撞、超时。下表给出每组 6 次的均值，每个距离取单次运行中最小的有符号分离轴间距。速度和控制平顺性不可由间距推断。

| 条件 / Condition | F (m) | QI (m) | F jerk RMS (m/s³) | QI jerk RMS (m/s³) |
|---|---:|---:|---:|---:|
| 正常 / Normal | 3.249 | 3.418 | 7.508 | 8.222 |
| 雷达中断 / Outage | 2.669 | 2.814 | 11.333 | 11.276 |
| 双路遮挡 / Occlusion | 3.255 | 3.360 | 8.535 | 9.901 |
| 联合退化 / Joint | 3.335 | 3.095 | 19.041 | 19.429 |

### 理想状态仍会碰撞

按预注册顺序，第一次失败为 merge-101-O-normal。理想状态触发了规划器的一处边界问题。起初已有可用轨迹，未触发缺测限速，自车以 10 m/s 行驶。2.1 s 才将并线车辆视为风险，开始以 6 m/s² 制动。3.0 s 时外车横坐标 y=2.0 m，按当前横向速度外推一秒为 −2.0 m。两个端点都落在 ±1.95 m 外，规划器漏掉区间内部穿越，发出 +2.5 m/s² 的指令。3.1 s 两车发生重叠，间距 −0.347 m。碰撞帧不再积分。该次有效 TTC 数为零，不能将缺失解释为安全。

F 在同脚本一开始因无确认轨迹回退到目标速度 6 m/s，2.0 s 时后轴位置 14.615 m，O 已到 20 m。仅凭该对比无法把碰撞归于单一指令。三个 O 种子产生相同运动，三次碰撞对应同一个失败场景。只使用两类外车轨迹，误差与质量分数相关性由仿真设定。不能推断道路安全性，也不能把有噪声观测的结果解释为感知能力超过理想状态。保留原控制器与全部失败。

### English summary

The 18 degraded pairs gained 0.00329 m in mean minimum clearance, missing the prespecified 0.25 m target. Both fusion methods completed all runs. Joint degradation reduced mean clearance and increased jerk under QI. The ideal-state merge failed at 3.1 s. The controller skipped its cautious fallback when a track was already present. At 3.0 s it checked only the current and one-second lateral positions and missed a crossing between them. These observations do not isolate one causal command. Three deterministic repetitions represent one failed scene. With only two scripts, the study supports neither a population claim nor a real-world safety claim.

### 复现 / Reproduction

Run from the flagship root with robotics-state-estimation at `2d16cc962db8e5610643745bef3c0cc247191231`, mot17-kalman-tracker at `472937f0d7410775da83147040ee5dad52d7ebb7` and vehicle-path-tracking at `1c986a7f7d2ac22e0c2e8d09644a6600de03b5d1`. Only the separate raw pilot used coco2017-scratch-detector at `5bbc821112aa5e327ee0ce70c7f0aaec641304f7`. The box matrix snapshot includes that sibling at `e136d3a88f404fe89bbbbf0f8ea9846a8bf66a7d` without invoking it. Use fresh output paths. Empty TTC and passage cells mean no valid sample and non-completion respectively. The initial export at 714ece2 transposed planning P50 and sensing P95. This corrected table uses the same trajectories and reads the percentile axis first. Use this revision to generate reports. Timing and gzip file hashes vary.

```sh
python -m simulation matrix runs/matrix
python -m simulation.report runs/matrix runs/report
```

The original matrix uses the simulation at b6116df. The report command was added afterwards. The CPU was an Intel Core i7-14650HX with affinity limited to three logical CPUs. The measurements exclude sensor model initialization and vehicle integration. Other local CPU work was active.
