# Town01 · independent feedback check / 三维反馈复核

Three fresh CARLA 0.9.16 Windows servers on this laptop, one client per server. One straight lane, spawn 0, parked lead vehicle 21 m ahead, fixed 0.1 s physics ticks. After settling and warm-up we recorded 70 synchronized stereo BGRA pairs (640 × 320) and 32-channel LiDAR scans per run. The controller uses ego speed and a forward LiDAR range proxy, the fifth percentile of supported in-corridor returns. Images check synchronization and rendering only. This probe does not measure tracking accuracy or safe driving.

在第 18 步发送一次全制动。发送前的 19 次测量中，点云摘要、速度、位置和测距一致。第 19 步干预组速度低 0.13567 m/s，量测距离多 0.00504 m，最大位置差 0.10642 m。另一次正常行驶 70 步的速度、位置、测距和点云摘要全部复现。图像统计略有差异，不宣称像素确定性。测距来自前方走廊内的点，不能保证是前车表面。

| Run | Travel (m) | Tick to command P50 / P95 (ms) | Hz incl. logging |
|---|---:|---:|---:|
| Normal | 10.3575 | 24.71 / 28.01 | 27.16 |
| Brake | 10.3058 | 27.83 / 43.27 | 24.79 |
| Repeat | 10.3575 | 25.29 / 30.52 | 28.75 |

[Recomputed values](results.json) use brake minus normal. Peak translation separation was 0.10642 m. All 19 pre-action LiDAR hashes agree. All 70 agree for the repeat. Reporting wall throughput separately from simulation time avoids confusing a 10 Hz clock with execution speed.

### Local protocol / 本地运行

Use a **dedicated empty** 0.9.16 Windows instance and matching Python client with NumPy. The server needs a graphics device even in offscreen mode. Start with `-RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=23140 -fps=20`. Use a new server for each invocation of [capture.py](capture.py), with a unique name, `--load-empty --frames 70`, and `--impulse -1`, `18`, then `-1`. The explicit map switch resets the empty world. Never point this at a shared server. The client reads only loopback. [compare.py](compare.py) takes the three resulting directories in order and a fresh JSON output path, verifies files, and recomputes every command. Keep raw buffers local. No CARLA assets included.

每次启动全新空服务器。尝试在同一实例中二次换图时服务器退出，失败运行未纳入。完整实验矩阵另见 [H4](../results/h4-v1/README.md)。本例使用物理模拟器验证反馈与时序，不给 KITTI 离线序列追加闭环结论。
