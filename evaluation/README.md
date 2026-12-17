# 本地跟踪评测 / Local tracking evaluation

## 两条评测路径

输入为逐帧 JSON Lines。运行环境使用 Python 3.11、NumPy 2.4.6、SciPy 1.17.1、TrackEval 1.3.0。测试另需 Shapely 2.2.0 与 pytest 9.2.0。下列相对路径对应本地工作目录布局。替换输入与新输出路径即可使用自己的序列。脚本拒绝覆盖已有目录。

```sh
python -m pytest -q evaluation -p no:cacheprovider
python -m evaluation ../../experiments/kitti-dev-0000-v1/observations.jsonl ../../data/kitti/training/label_02/0000.txt ../../experiments/metrics/replay-01 --baseline-calibration ../../data/kitti/training/calib/0000.txt
python -m evaluation ../../experiments/metrics/replay-01/tracks.jsonl ../../data/kitti/training/label_02/0000.txt ../../experiments/metrics/replay-02
```

每行含从零开始的连续 frame、递增秒数 t、相机到世界的 4×4 pose 和 tracks。每轨提供非负整数 id、category、相机 0 校正系的几何中心 center、长宽高 dimensions、KITTI 绕 y 轴的 yaw，以及裁剪后的像素角点 bbox=[左,上,右,下]。可选 forecast 的键为未来秒数字符串，值为世界系三维位置。基线输入改用 shape 和 observations，各条观测含 sensor、category、center、dimensions、yaw。只读取 LiDAR 候选。GT 为独立标签文件，仅在跟踪完成后读取。命令复用外部 KITTI 文件，本目录不分发原始传感器数据。

- **二维**。使用 TrackEval 的 Kitti2DBox 读取器、预处理、HOTA、CLEAR、Identity，按类别单独处理。投影后按二维 IoU ≥0.5 匈牙利匹配，移除与 Van（Car 干扰类）、Person（Pedestrian 干扰类）、遮挡等级 >2 或截断 >0 真值匹配的预测。未匹配且高 ≤25 像素或与 DontCare 相交面积占预测面积 >50% 的框也移除。保留索引与忽略原因逐条对齐。临时文件的置信度列携带源行号，所用指标不依赖此列打分。
- **内部三维**。保留同一批通过二维预处理的目标与预测，以旋转三维 IoU 替换相似度。这是带相机可见性条件的内部指标，受投影及二维忽略规则影响。水平多边形逐边裁剪，交面积乘垂直相交长度得到交体积。HOTA 使用 TrackEval 全局身份对齐，在 0.05 至 0.95 间步进 0.05，逐阈值计算 √(DetA·AssA) 后平均。HOTA、DetA、AssA、IDF1 乘 100。CLEAR 和 IDF1 阈值为 0.5。各序列各类单独输出。没有 GT 的类别保留误报计数，汇总有 GT 的序列时显式排除空类。
- **诊断**。逐帧以三维 IoU ≥0.25 做最大重叠和匹配，记录相机系误差、匹配覆盖率、相邻有效帧同 ID 保留比例、换 ID 次数。该匹配与 HOTA 全局对齐及 CLEAR 有别。对每个 [开始,结束) 中断，要求中断前一帧已匹配，并从此前帧至结束后 1 秒窗口全程有有效真值。记录首次恢复原 ID 的秒数、首次匹配到其他 ID、未恢复数。此定义包括一路失联时另一路持续跟踪的对象，恢复时间可为零。仅恢复成功者参与平均时长。10 Hz 预测以完整连续 GT 窗口数为分母，起点匹配后按世界系三维距离计算末帧 FDE，ADE 另要求所有中间帧都有预测。没有有效分母或预测时输出 null，覆盖率和样本数另列。

## 论文方法复现与开发案例

按 Weng 等人的 [AB3DMOT，IROS 2020](https://doi.org/10.1109/IROS45743.2020.9341164) 论文独立实现三维常速度 KF、旋转框 IoU、按类匈牙利分配。状态为位置、航向、长宽高、三维速度，前七项为观测。常速度模型按帧间秒数推进。航向残差按 π 周期折回，使用线性求解和 Joseph 协方差更新。开发配置选用 0.10 关联阈值，连续三次命中后输出，连续三次失配即删除，不输出滑行帧。该实现使用相机相对运动，不补偿自车。过程噪声、初值、观测噪声在 baseline.py 给出。使用自主几何点云候选与开发序列，和原文检测器、验证划分及跨召回率 sAMOTA 有差异。仅复现方法核心。

开发序列 0000 共 154 帧，Car 二维及内部三维 HOTA 分别为 23.7300、18.0572，Pedestrian 为 2.4476、1.9759。Car 二维 CLEAR FP 850、FN 51，三维 FP 930、FN 131。三维诊断匹配 173/215，位置 RMSE 0.547 m，受匹配筛选影响。Pedestrian 有效真值仅 19 个实例，点云几何候选有大量误报。数字来自开发基线，不能代替正式评估。

按标签顺序选择前帧匹配、当前帧首次失配的 Car。第 122 帧真值 5 的原轨迹 1583 仍匹配源观测 21，关联 IoU 0.6694。点云候选与真值 IoU 0.2444，更新后 0.2373。相机候选 2 对应 0.4685。点云候选宽 2.783 m，真值宽 1.687 m。该案例说明身份维持与定位可同时出现不同结果。可检验预测是相机可靠而点云退化时，按传感器分别调节观测噪声有望减少中心漂移。若误差主要来自尺寸与航向，单改中心权重可能仍无法提高三维 HOTA。

## English protocol

Run the commands above from the repository root, replacing the private example paths and using fresh output directories. The first data command tracks raw LiDAR proposals with the independent paper baseline. The second only evaluates stored predictions. Each frame supplies a zero-based index, increasing time in seconds, a world-from-camera pose and tracks with integer IDs, class, rectified camera geometric centre, length/width/height, KITTI yaw and projected xyxy pixels. Optional forecasts map offset seconds to world xyz. The reference runner consumes observations and image shape before opening labels.

The official TrackEval 1.3.0 KITTI reader handles distractors, truncation, occlusion and unmatched small or DontCare predictions. The internal 3D result uses the same retained objects and oriented volume IoU. This local score depends on camera visibility. HOTA averages 19 globally aligned thresholds from .05 to .95. CLEAR and identity use .50. Rates are percentages for HOTA, DetA, AssA and IDF1. Retain empty-class false positives separately from supported-sequence macro means. Diagnostic Hungarian matches maximize summed 3D IoU after zeroing overlaps below .25. Position errors condition on matches. Recovery requires a previous match and continuous valid labels over the outage and one full second afterwards at 10 Hz. Report wrong first ID, unrecovered count and mean delay among successful recoveries. Forecast coverage counts contiguous labelled windows. FDE requires a matched origin and endpoint forecast, ADE all intermediate world positions too.

The [paper](https://arxiv.org/abs/2008.08063) motivates the ten-state linear filter and 3D assignment. Local choices include a .10 link cutoff, three consecutive hits to publish, deletion on the third miss, relative camera motion and geometric proposals. The detector, sequences and metric differ from the paper. On development sequence 0000 the 154-frame 2D/internal 3D HOTA pairs are Car 23.7300/18.0572 and Pedestrian 2.4476/1.9759. The first Car diagnostic loss after a match occurs at frame 122, GT 5. Track 1583 still accepts candidate 21 at .6694 association IoU. Truth overlaps are .2444 for LiDAR, .2373 after filtering and .4685 for camera candidate 2. Width inflation (2.783 m vs 1.687 m) can limit center-only adaptation. The independent rerun matched both class reports exactly. Codex implemented the adaptation and tests from the paper and project interfaces. [TrackEval](https://github.com/JonathonLuiten/TrackEval) supplies metric implementations. [KITTI](https://www.cvlibs.net/datasets/kitti/) data remain subject to CC BY-NC-SA 3.0.
