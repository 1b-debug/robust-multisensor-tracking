# 离线感知与短时风险 / Offline risk contract

`kitti-risk/1`，适用于真实 KITTI 序列。该模块不读取标注，不能改变录制的行驶轨迹。闭环规划、控制与指令时刻另见 [simulation](../simulation/protocol.md)。预测接触表示当前状态与假设下两个矩形可能相遇，不能据此统计真实事故或验证安全性。

## 使用与复查

在仓库根目录运行 `python -m pytest -q contracts`。若已按 study.py 生成跟踪记录，以下示例只读取已有传感器缓存和跟踪文件。CACHE 为含 complete.json 的单序列目录，RUN 为含 result.json 和压缩轨迹的单方法输出目录。

```text
python -m contracts.audit CACHE KITTI_TRAINING RUN
```

审计工具验证检测和轨迹摘要、标定版本、选择索引和每帧输入，顺序重算风险。旧轨迹没有 risk 时输出复算值。新轨迹另要求风险逐字段相同。无需标签。下面的最小示例只含空轨迹，完整夹具见 test_contract.py。

```python
from contracts import RiskMonitor
import numpy as np
monitor = RiskMonitor()
for i in range(2):
    frame = dict(frame=i, t=i / 10, pose=np.eye(4).tolist())
    print(monitor.step(frame, [])["reason"])
# no_previous_pose
# no_visible_tracks
```

## 字段和时钟

- 外层索引 `result.json` 提供运行序列、分区、方法、条件、软件与缓存摘要。序列 recipe.json 记录传感器版本、标定摘要、模型与源文件指纹。帧缓存以帧号和 source 中的原文件 SHA-256 索引双目和点云，缺测值为 null。pose 是当前校正相机零到世界的齐次变换。标定采用 KITTI 已校正的图像和 P2、P3，不再进行畸变校正。参见[坐标图](../docs/coordinates.md)。
- 帧号从 0 连续递增。时钟为标称 10 Hz，采集和接收均按帧号除以 10 处理，处理耗时以独立墙钟统计。此处没有真实包时间或控制生效时间。clock 只接受接收时间不早于采集、截至决策时已收到、年龄不超过 50 ms 的新包。合成测试包含 5 Hz 低频、超时、丢包、重复及逆序。对于当前同步协议，缺失帧不补插观测。
- 每帧观测 ID 为被选中观测的零基索引，相机在前，点云在后。input 提供相机数量、所选点云原索引、增益与密度缓存键、掩码及断路信息。类别、像素框、相机中心坐标、长宽高、航向、分数和质量从对应缓存恢复。按 fusion.variance 和更新记录 scale 重建世界观测协方差。groups 为关联候选分组，updates 记录门控结果和拒绝，support 为实际采用的索引。无支持时无校正，可结合分组、门控和缺测记录判断原因。
- 轨迹按序列与整数 id 识别，x 为世界系三维中心和速度，covariance 为同序 6×6 矩阵，status 和 misses 记录生命周期。forecast 的键从 0.1 到 2.0，步长 0.1，起点继承帧时刻，值为恒速世界位置。validate_frame 检查尺寸、正半定、划分、支持观测唯一性及全部 20 个预测点。风险只消费已确认且投影可见轨迹。

## 接触与不确定性

以相机中心近似自车几何中心，当前校正相机 x 轴向右、z 轴向前，忽略高差和地面倾斜。自车矩形宽 1.8 m，长 4.5 m，仅为实验假设。目标长宽和航向由跟踪器给出。当前与上一帧相机世界位置的一阶后差给出自车速度。目标 1 秒预测位置减当前中心给出恒速速度，再减自车速度，旋回当前相机系。方向固定，在双方矩形的四个轴上分别求满足 |偏移 + 速度 × 时间| ≤ 两个投影半径之和的时间区间，与 [0,2] 秒求交。最早交点为 TTC，同刻以较小 ID 优先。初始相交为 0。静止分离、远离且不相交、时域外无效。横穿可能形成接触。

风险输出与帧对齐。id、ttc_s、relative_xz_mps、sigma_xz_1s_m 仅在有预测接触时有效。ego_world_mps 在首帧为空。无有效接触时字段为 null，reason 区分缺前帧、无可见轨迹、无效预测和时域内无接触。invalid 计数单列。缺预测不解读为道路畅通，离线流程只返回提示，闭环仿真有独立限速回退。

第 n 步世界系位置协方差由 forecast_covariance 精确重建。令 d=0.1 秒、H=[I,ndI]。取 HPHᵀ，叠加独立加速度噪声 diag(9,9,1) 乘 d⁴ n(4n²−1)/12，再加每步数值正则累积的 10⁻⁷[n+d²n(n−1)(2n−1)/6]I。系数来自对每步 (i+1/2)² 和 i² 求和。单测逐步传播 20 次，与闭式结果容差 10⁻¹²。sigma_xz_1s_m 为目标 1 秒位置协方差旋回当前相机后横向和纵向标准差，仅作诊断。没有加入自车定位和航向误差，也没有把标准差解释为碰撞概率。

## English

Each sequence owns a fresh RiskMonitor. Feed consecutive frames and projected confirmed tracks to step after filtering. No labels, future poses or controller commands enter this diagnostic. The nominal acquisition and receipt time equals frame/10 seconds. Missing data stay missing. The helper clock rejects stale, repeated and out-of-order packets in asynchronous fixtures. Measurement indices refer to selected camera observations first, then selected LiDAR proposals.

Estimate ego velocity by a backward difference of camera origins. Subtract it from the target velocity derived from the 1 s forecast, then express relative motion in the current camera x-z plane. Approximate the ego footprint by a 1.8 m wide, 4.5 m long rectangle centred at the camera. Intersect the four continuous separating-axis time intervals for two fixed-heading rectangles with [0,2] seconds. Select earliest contact, then lowest track ID. Existing overlap yields zero. Missing, invalid and out-of-horizon predictions receive explicit reasons. These are model-based warnings on recorded data. They do not measure actual collisions.

The position uncertainty is reconstructible from posterior covariance at each 0.1 s tick by forecast_covariance, using the same independent process noise as fusion.py. The one-second relative-axis target deviations omit ego uncertainty. The audit command checks receipt hashes, observation selection, track covariance, forecasts and recomputed risk.
