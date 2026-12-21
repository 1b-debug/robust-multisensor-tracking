# 从制动演示到正式矩阵

[首页](../README.md) · [版本清单](../CONTRIBUTIONS.md) · [许可](../LICENSE.md)

## 1 · 处理器环境

冻结版本中 lifecycle.py 使用 LF，detector.py 使用 CRLF。评测程序后来重命名了局部变量。换行和源码变化都会改变摘要，不能在新检出目录接续历史实验。

请用独立 Git 副本，Windows x64、Python 3.11.7、uv 0.12.12。首页使用 [依赖清单](../requirements.txt) 和 [组件校验器](../components.py) 检出四个固定版本，不覆盖现有仓库，版本不兼容会报错。本地镜像可在获取命令追加 `--mirror` 和四库的父目录。ZIP 缺少校验所需的历史。

先按首页安装。下文的 python 指虚拟环境解释器。请在 Git 检出的仓库根运行。旧版 Windows 检出须保留 LF，例如克隆时为该次 Git 命令设置 `-c core.autocrlf=false`。不要在旧输出中混用不同换行符。离线机器可以使用同级仓库镜像和已缓存依赖。镜像需包含冻结提交。已有目录不匹配时请使用新的父目录。安装 PyTorch 后可运行完整单元测试。

~~~powershell
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip check
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m pytest -q
~~~

测试用 PyTorch 2.8.0+cpu，点云训练用 2.8.0+cu126 的 CPU 模式、三线程、关闭混合精度。跟踪采用依赖清单的处理器版本，无需 CUDA。KITTI 预测与修正依赖[同级 C++17 构建](https://github.com/1b-debug/robotics-state-estimation/blob/main/docs/build.md)（实验版本 `2d16cc962db8e5610643745bef3c0cc247191231`）。LIB 指双精度动态库路径，例如单配置 Ninja 输出的 `../robotics-state-estimation/build/estimation.dll`。

测试环境使用 CPU 版 PyTorch，正式点云训练使用带 CUDA 12.6 的轮子并显式使用 CPU。真实矩阵需要状态估计仓库的 CMake 构建和 CTest 校验。仿真可直接使用 Python 实现。以下大写路径代号需替换为实际路径，带空格的路径加引号。

## 2 · 无外部数据的反馈对照

~~~text
python -m simulation audit runs/audit
python -m simulation.verify runs/audit
python -m simulation matrix runs/h4
python -m simulation.verify runs/h4
python -m simulation.report runs/h4 runs/h4-table
~~~

应核验 3 条轨迹。[闭环协议](../simulation/protocol.md) 含两脚本、三个种子，理想状态仅正常组，三种观测方法各四条件。共 78 次运行，核对 [24 对差值](../results/h4-v1/paired.csv) 和物理结果。耗时和压缩摘要可变。

审计逐帧检查指令施加后是否改变后续观测。正常、干预、断开反馈三次均保留。断开反馈应判为未通过。正式框级实验使用 Pure Pursuit 与固定纵向规划逻辑。查看 [首个失败过程](../results/h4-v1/case.csv)，可验证规划器漏判了两个采样端点之间的横向穿越。不要把框级结果当作传感器渲染性能。

## 3 · 实际检测

- DATA 为 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 有标签训练根目录，按许可准备 image_02、image_03、velodyne、oxts、calib、label_02。原始仿真纹理 TEXTURE 为 `DATA/image_02/0003/000050.png`。
- CAMERA 取[历史检测配方](https://github.com/1b-debug/coco2017-scratch-detector/blob/main/docs/scale-protocol.md)（实验版本 `621fffb5d5f34e04c6dba9d9e68b14617ede9c40`）小规模组的 `runs/scale-small/weights/selected.onnx`，训练 384 像素、推理 640 像素，类别取自模型元数据。权重不随仓库发布。
- POINTS 含 paired.json 和三个 pointnet-v1-s*/quality.npz。METRICS 为装有评分包的解释器绝对路径，正式实验独立使用同版本环境。OUT 为新目录。

~~~text
python -m simulation audit runs/raw --weights CAMERA --texture TEXTURE
python -m simulation.verify runs/raw
~~~

原始路径用合成双目与点云执行检测，每条审计轨迹 31 帧。原 support.json 的相机、雷达支持计数分别为 11、30。[CARLA 实验](../carla_probe/README.md) 另测同步和雷达反馈。

原始仿真使用训练序列纹理生成双目图和模拟点云，经过实际检测。原始输入复测中，干预改变了后续传感器内容和指令。CARLA 使用独立的测距控制器。真实道路录制不能验证反馈。

## 4 · 真实序列复现

先按[点云说明](../point_quality/README.md)建缓存、测试中断恢复并审计 3 × 3,432 次训练更新，再运行[注册矩阵](tracking-v1.md)。无私有数据可直接使用 [CSV](../results/tracking-v1/tracking.csv)、[汇总](../results/tracking-v1/summary.json) 及下列最后两条命令。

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

[模型哈希](../configs/tracking-v1.json)拒绝其他相机模型。重训导出需独立副本、重新登记配置，无法证明与本次数字一致。诊断文件留在本地。最后一条命令根据发布表重画两组图，绘制新值时另建副本。

- 核对 735 格、1,470 个分类行。各格绑定序列、条件、方法、缓存、压缩轨迹和评分。写锁防止并发。序列 0001 第 177–180 帧雷达缺失已登记，其余意外缺失报错。
- i7-14650HX，批量 1，OpenCV 两线程、BLAS 单线程。0010 正常组 QI 无检测缓存 294 帧，准备 2.175 s，首帧 340.41 ms。去掉前 10 帧后 P50/P95 为 360.55/454.47 ms、2.74 帧/秒，峰值工作集 185.22 MiB。不含输出序列化与评分。见[各阶段计时](../results/tracking-v1/benchmark.json)。
- 主表每序列 105 格，按类别列出。三维方向框重叠、匹配及忽略规则见[评价说明](../evaluation/README.md)。输出目录包含输入清单、分帧检测缓存、执行日志和逐格压缩轨迹。等待旧进程停止后才可按相同参数恢复。损坏或版本冲突须保留原证据并另开目录。磁盘剩余低于 45 GiB 时跟踪任务会拒绝继续。系统文件缓存仍可能命中。表中跟踪耗时不含检测，不能替代无检测缓存的整链测试。
