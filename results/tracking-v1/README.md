# 配对结果 / Paired estimates

- [Tracking CSV](tracking.csv) contains 735 runs × 2 classes. Sequence IDs are strings. 2d and 3d HOTA, IDF1, DetA and AssA use a 100-point scale. Missing values denote empty denominators. Keep empty-class false positives. See the [matching rules](../../evaluation/README.md).
- [Summary](summary.json) retains every registered sequence change and block interval. [Protocol](../../docs/tracking-v1.md) defines the decision gates. The primary change of +0.157 points does not meet the +0.5 target.
- [Point estimates](point.json) are cluster support scores stratified by class, sequence, seed and thinning. [Strata](strata.json) contains the sequences field of the diagnostics output, including natural occlusion, accepted innovations and offline risk counts. No frame-level labels are bundled.
- [CPU timing](benchmark.json) covers all 294 frames of clean 0010, no detection cache, batch one, with ten warm-up frames. [Raw simulation timing](../h4-v1/sensor-timing.json) is a separate 31-frame brake/F/normal/700 run with three logical CPUs, OpenCV and BLAS set to one thread, no sensor disk writes. It skips five frames for quantiles. Rendering, stereo inference, LiDAR, tracking, planning and total latency are milliseconds. The full pipeline achieved 2.815 frames/s. Both CPU runs used an i7-14650HX on Windows. No GPU inference memory was allocated by these runs.

主量为各序列 11 个条件的等权配对差，再对 7 序列取均值。自然遮挡与注入退化分表。分类校准改善没有达到跟踪实用增益门槛。真实序列按帧读盘，原始仿真计时排除写盘。两者均不满足 10 Hz 实时要求。完整数值、失败帧、两秒断流恢复与短断流代价见[报告](../../paper/zh.pdf)。
