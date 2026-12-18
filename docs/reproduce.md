# 从制动演示到正式矩阵 / From demo to registered matrix

[中文](../README.md) · [English](../README.en.md) · [Version map](../CONTRIBUTIONS.md) · [Rights](../LICENSE.md)

## 1 · CPU environment / 环境

Windows checkout line endings affect byte-level source hashes. A fresh evaluation needs a new OUT directory. In the frozen run, lifecycle.py used LF and detector.py used CRLF. The current metrics implementation also has a local variable rename. Never attach a fresh checkout to archived in-progress outputs. Windows 换行符和变量重命名会改变文件摘要。复算使用新目录，原实验只从原快照恢复。

Start from the [README](../README.en.md) in an isolated Git clone. Use Windows x64, Python 3.11.7 and uv 0.12.12. Run commands from the repository root. In the examples below **python denotes the environment interpreter** `.venv\Scripts\python.exe`. Use fresh outputs except when explicitly resuming. The initial setup reads [requirements.txt](../requirements.txt) and uses [components.py](../components.py) to clone four siblings at exact commits. Existing siblings are never reset. An incompatible source raises an error. With local Git mirrors, pass `--mirror` and the directory containing the four repositories to the fetch step. A downloaded ZIP lacks the history required to verify components.

先按首页安装。下文的 python 指虚拟环境解释器。请在 Git 检出的仓库根运行。旧版 Windows 检出须保留 LF，例如克隆时为该次 Git 命令设置 `-c core.autocrlf=false`。不要在旧输出中混用不同换行符。离线机器可以使用同级仓库镜像和已缓存依赖。镜像需包含冻结提交。已有目录不匹配时请使用新的父目录。安装 PyTorch 后可运行完整单元测试。

~~~powershell
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip check
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m pytest -q
~~~

Tests used PyTorch 2.8.0+cpu. Point training ran on CPU with the 2.8.0+cu126 wheel, three threads and no AMP. The tracking study used ONNX Runtime 1.24.4 CPU, OpenCV 5.1.0, NumPy 2.4.6, SciPy 1.17.1 and TrackEval 1.3.0. It needs no CUDA device. For native KITTI prediction and correction, follow the [C++17 build](https://github.com/1b-debug/robotics-state-estimation/blob/2d16cc962db8e5610643745bef3c0cc247191231/docs/build.md) in that sibling. The study used a double-precision Windows DLL. Here LIB denotes its path, for example `../robotics-state-estimation/build/estimation.dll` for the single-configuration Ninja build.

测试环境使用 CPU 版 PyTorch，正式点云训练使用带 CUDA 12.6 的轮子并显式使用 CPU。真实矩阵需要状态估计仓库的 CMake 构建和 CTest 校验。仿真可直接使用 Python 实现。以下大写路径代号需替换为实际路径，带空格的路径加引号。

## 2 · Feedback without licensed data / 无外部数据的反馈对照

~~~text
python -m simulation audit runs/audit
python -m simulation.verify runs/audit
python -m simulation matrix runs/h4
python -m simulation.verify runs/h4
python -m simulation.report runs/h4 runs/h4-table
~~~

The audit checks a reference, a control intervention and a disconnected negative control. Expect 3 verified traces and a failed feedback test for the disconnected trace. The [H4 protocol](../simulation/protocol.md) fixes braking and merging scripts, 3 seeds, ideal observations only in the normal condition and 3 observation methods across 4 conditions. The 78-run matrix regenerates [24 pairs](../results/h4-v1/paired.csv). Compare all physical outcomes. Measured latencies and compressed file hashes vary. An ideal-observation collision is an expected failure of the planner.

审计逐帧检查指令施加后是否改变后续观测。正常、干预、断开反馈三次均保留。断开反馈应判为未通过。正式框级实验使用 Pure Pursuit 与固定纵向规划逻辑。查看 [首个失败过程](../results/h4-v1/case.csv)，可验证规划器漏判了两个采样端点之间的横向穿越。不要把框级结果当作传感器渲染性能。

## 3 · Actual detection / 实际检测

- DATA = KITTI Tracking labeled training root from the [benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php). Supply `image_02`, `image_03`, `velodyne`, `oxts`, `calib` and `label_02` below it. Respect source terms. For the raw simulation alone TEXTURE is `DATA/image_02/0003/000050.png`. This training image supplies a fixed crop for rendering.
 - CAMERA = `runs/scale-small/weights/selected.onnx` from the detection sibling's [historical training recipe](https://github.com/1b-debug/coco2017-scratch-detector/blob/621fffb5d5f34e04c6dba9d9e68b14617ede9c40/docs/scale-protocol.md). Use the small arm, 384-pixel training and 640-pixel tracking inference. The detector reads the class names from ONNX metadata. No upstream or converted YOLO weights are shipped. Retraining does not promise identical bytes.
- POINTS = point experiment directory containing `paired.json` and three `pointnet-v1-s*/quality.npz` files. METRICS = the absolute Python executable with the scoring packages above. The formal run used a separate interpreter with the same scoring versions. OUT = a fresh matrix directory.

~~~text
python -m simulation audit runs/raw --weights CAMERA --texture TEXTURE
python -m simulation.verify runs/raw
~~~

Raw rendering passes synthetic stereo frames and scans through actual detection. On the original inputs the audit recorded 31 frames per trace, with camera and LiDAR support counts 11 and 30 in support.json. The [CARLA experiment](../carla_probe/README.md) separately tests synchronized sensors and LiDAR feedback.

原始仿真使用训练序列纹理生成双目图和模拟点云，经过实际检测。原始输入复测中，干预改变了后续传感器内容和指令。CARLA 使用独立的测距控制器。真实道路录制不能验证反馈。

## 4 · KITTI study / 真实序列复现

[Prepare and train PointNet-style quality](../point_quality/README.md) using the prescribed cache and study directory. Run the interruption pilot before full training and audit the 3 × 3,432 updates. Then run the [registered matrix](tracking-v1.md). To review only the published outcomes without private data, inspect [tracking.csv](../results/tracking-v1/tracking.csv), [summary.json](../results/tracking-v1/summary.json) and regenerate the plots with the last command below.

先按点云说明完成预处理、断点试验和三种子训练，确认结果已通过校验。真实矩阵将复核配置和相机哈希。若重新训练得到不同相机权重，仅能在独立研究副本中提前登记新的 `camera_sha256`、版本和输出目录，并标为新实验。禁止把新权重产生的结果写回原登记实验。完整重跑须自行取得符合条款的数据和模型，公开汇总不含可还原逐帧真值的压缩记录。

~~~text
python matrix.py DATA CAMERA POINTS LIB METRICS OUT --partition evaluation --workers 3
python summarize.py OUT runs/summary
python -m point_quality.score_cache OUT/cache DATA/label_02 runs/point.json --partition evaluation
python diagnostics.py OUT/runs DATA/label_02 runs/diagnostic.json
python benchmark.py DATA CAMERA LIB runs/benchmark.json --reference OUT
python paper/recompute.py
python paper/figures.py
~~~

The registered hash gate in [tracking-v1.json](../configs/tracking-v1.json) rejects any other camera model. A retrained export requires a separately registered configuration and a new run in a separate copy. It cannot establish numerical reproduction of this run. Keep the diagnostic output local. The last command reads the distributed result tables and writes the two figure sets under paper. To plot new measurements, use a separate checkout with the corresponding tables.

- Verify 735 cells and 1,470 class rows. Each result binds its sequence, condition, method, input cache and compressed trajectory and scores. Only resume the matrix in the same OUT after confirming the previous process has stopped. The lock rejects a concurrent writer. Conflicting sources, hashes or damaged artifacts require investigation and separate outputs. Missing scans 177–180 of sequence 0001 are declared. Unexpected missing input fails.
- CPU benchmark, i7-14650HX, batch 1, two OpenCV threads, one BLAS thread. Sequence 0010, clean QI, 294 frames without a detection cache. Setup 2.175 s, first frame 340.41 ms. Excluding the first 10 frames, P50/P95 were 360.55/454.47 ms and throughput 2.74 frames/s. Peak process working set 185.22 MiB. The OS may cache files. Output serialization and scoring are excluded. See [stage results](../results/tracking-v1/benchmark.json). The CSV timings measure tracking from cached observations.
- 主表每序列 105 格，按类别列出。三维方向框重叠、匹配及忽略规则见[评价说明](../evaluation/README.md)。输出目录包含输入清单、分帧检测缓存、执行日志和逐格压缩轨迹。等待旧进程停止后才可按相同参数恢复。损坏或版本冲突须保留原证据并另开目录。磁盘剩余低于 45 GiB 时跟踪任务会拒绝继续。系统文件缓存仍可能命中。表中跟踪耗时不含检测，不能替代无检测缓存的整链测试。
