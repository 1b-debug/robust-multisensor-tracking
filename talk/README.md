# 相机和激光雷达退化时，调权有用吗？

[研究汇报 PDF](research.pdf) · [含讲者备注和可编辑图表的 PPTX](research.pptx) · [离线演示](replay.html)

第 5 页给出主比较的全部七段序列。第 10 页单独改变轨迹保留期。第 13 页可配合离线演示，下载 replay.html 后用浏览器直接打开，定位第 30 帧，再向前、向后各走一帧。播放以 0.2 倍速回看 32 个仿真采样点，无需服务器。禁用脚本时可读第 13 页和[逐帧数据](../results/h4-v1/case.csv)。

| 页 | 数据与协议 | 读数边界 |
|---|---|---|
| 1–8 | [跟踪协议](../docs/tracking-v1.md)、[统计表](../results/tracking-v1/summary.json)、[逐序列结果](../results/tracking-v1/tracking.csv) | 车辆，三维内部 HOTA。第 8 页为首个诊断匹配差异，单独使用 0.25 阈值 |
| 9 | [候选质量协议](../point_quality/protocol.md)、[跟踪替换比较](../results/tracking-v1/summary.json) | Brier 来自完整点云合格候选。三种子跟踪差分别平均四种条件 |
| 10 | [恢复统计](../results/tracking-v1/summary.json) | 分别为 77、64、57 个共同事件。首次匹配不同 ID 包括重新起轨 |
| 11–13 | [闭环协议](../simulation/protocol.md)、[各组结果](../results/h4-v1/README.md) | 框级仿真和单独的传感器反馈验证。未实车测试 |
| 14 | 未来实验建议 | 尚未验证 |

跟踪冻结于 `f60baff7aeffbafc3cfc023e30a395694d94c87e`，闭环冻结于 `b6116dfca1e16edfa108f288189f4d816a3c4abc`。表中差值先在未舍入数据上计算。图表由项目聚合数据和自建仿真生成。[KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 数据由 KITTI 团队提供，按 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 条款使用。此目录不含 KITTI 图像、点云或标注文件。1b-debug 确定研究方向和自训要求，Codex 按任务书完成实现、实验和材料整理。

## English guide

The slides and speaker notes are in Chinese. Slide 5 shows all seven sequences for the primary local 3D tracking comparison. The average change was +0.157 points with only three positive sequences. Slide 10 changes track retention alone. Download the self-contained HTML file for slide 13 and inspect frames 29–31. The ideal-state simulation missed a crossing between two prediction endpoints. No road safety claim follows from this example.
