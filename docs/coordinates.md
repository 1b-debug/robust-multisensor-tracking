# 坐标与时钟 v1

右手坐标系，列向量，单位依次为米、弧度、秒。

```
世界系（首次 GPS 位置为原点，东、北、天）
  ↑ T_world_from_imu(t)  偏航绕天向从东逆时针至北，Rz Ry Rx
IMU（x 前，y 左，z 上）
  ↓ Tr_imu_velo
Velodyne（x 前，y 左，z 上，原点在扫描仪）
  ↓ R_rect · Tr_velo_cam
校正相机 0（x 右，y 下，z 前）
  ↓ P2 或 P3 后除以深度
左右彩色图像（u 右，v 下）
```

T_C_from_A = T_C_from_B T_B_from_A。速度仅旋转。GPS 提供自车运动，世界系取首点局部切平面，不提供目标身份。KITTI 标注底面中心、h,w,l 及绕相机 +y 的角度 ry。在相机 y 减去 h/2 得几何中心，长轴为 (cos ry,0,−sin ry)。内部框用几何中心、长宽高与偏航。双目三角化使用左右校正投影矩阵，剔除相机后方与近零深度。

标称 10 Hz，t = 帧号/10，未实测采样抖动或帧内同步。区分采集、接收、处理与施加控制的时刻。事件按接收顺序处理，预测不得读取截止后采集或接收的观测。雷达缺失不插值，0001 第 177–180 帧缺失。

# 划分依据

开发前仅依训练压缩包索引、序列边界、GPS 和标注数分组。01–07、08–09、11–12、00/14–17 各自成块，18–19 保守合并。地理块未经原始行程核对。仅估计留出序列表现。17 无有效车辆，合并计分保留误报。训练行人少，单列结果。未使用官方测试、Raw 或 KITTI 预训练检测器。传输后重验哈希。

数据 © KITTI 团队，[CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/)。[跟踪基准](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)。引用 Geiger、Lenz、Urtasun（CVPR 2012）与 Geiger 等（IJRR 2013）。
