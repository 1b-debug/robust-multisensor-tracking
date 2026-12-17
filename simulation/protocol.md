# H4 · Closed-loop transfer / 闭环控制检验

**Scope / 范围**

Both F and QI use the default single-sensor birth policy in this simulation. With only one scripted actor and no background clusters this isolates covariance adaptation. The KITTI development policy requiring agreement at birth tackles background clutter and is a separate factor. Do not attribute between-domain differences to covariance alone.
One scripted car and one ego vehicle on a straight road in a synchronous kinematic simulation. The question is whether replacing fixed fusion F with QI increases clearance while preserving completion and passage time. Offline tracking scores and this experiment are separate endpoints. With two scripts, any conclusion is conditional on these scripts. These results cannot establish real-world safety, sensor realism or deployment latency.

正式比较只使用带误差模型的框级观测。原始双目和点云路径单独验证检测、控制与反馈是否实际接通。两者的指标分表。离线精度与闭环间距分别检验。只有两类脚本，不能推断实车安全性或总体显著性。

## Before opening the matrix / 冻结

Freeze this file and the five sibling repository revisions in a signed-off SHA-256 manifest before running the matrix once. Use a new output path for every attempt. No training, model selection or post-hoc threshold adjustment. Development used seed 700, a box pilot (a 12 s horizon censored a merge while following a slower car), a raw distance probe and intervention audits. The horizon is now 15 s to allow the lead car to clear the goal. Retain all failures. On an implementation error retain the invalid attempt, document scope, freeze a correction and repeat all affected pairs as re-evaluations. Estimated CPU costs are under five minutes and 200 MiB for the box matrix, plus roughly 0.4 s per raw frame in the pilot and under 250 MiB for private audit arrays. No GPU.

开发用种子 700。正式运行前固定跨库版本和协议哈希，仅运行一次 78 格矩阵，保留全部失败。原始路径使用训练纹理及已经训练的模型，属于开发验证。对协议和代码的修订须记载，不能依结果改阈值。

## Intervention and control / 控制与干预

- Physics step 0.1 s. Rear axle initially at (0, 0), heading 0, speed 10 m/s. World x forward, y left, z up. Sensor pose known exactly. Capture, delivery and command occur together in simulated time. Speed integrates clipped acceleration [−6, 2.5] m/s² and is clamped to [0, 12] m/s. The next pose uses the bicycle model with mean interval speed, 2.7 m wheelbase, pure pursuit and steering limit ±0.45 rad. Stop at first contact, rear axle x ≥ 57 m, or 15 s. Terminal rows have no integration.
- Brake starts 20 m ahead moving at 7 m/s, decelerates at 4 m/s² from 1 to 2.5 s, holds 1 m/s until 4 s and recovers to 7 m/s by 7 s. Merge starts at (17, 14), moves at (4, −4) m/s until the centerline at 3.5 s and continues straight. Other traffic never reacts to ego. Merge is a lateral translation with constant heading. No turning or articulated actors.
- A confirmed track with a valid 1 s forecast enters the risk set if ahead with present or predicted lateral position within 1.95 m of the centerline. The smallest target speed wins. Target = clip(predicted forward displacement over 1 s + 0.65 × (estimated bumper gap − 2 − 0.9 × ego speed), 0, 10). When no valid forecast is available, use 6 m/s. If valid tracks exist but none threaten the route, use 10 m/s. Predicted lateral position and gap also shift two path points away by at most 0.3 m. Acceleration gain 1.6 s⁻¹.
- Audit brake/F/normal/700 for frames 0–30. Compare ordinary control to a single acceleration override +2.5 m/s² at frame 16. Require identical prefix, identical external actor, changed applied control and at least one later frame with changes in ego state, relative position, observations, raw array hashes when applicable and acceleration command. For the negative control keep the override but feed the reference relative positions to sensing. It must fail this check. Require both camera and LiDAR observations supporting confirmed tracks chosen by the planner on the reference path.

逐帧记录自车、外车、相对位置、传感器输出、融合更新、预测、风险、路径、速度与实际执行量。第 16 帧插入一次加速。负控只切断自车运动对下一帧传感器的影响。检查必须能识别这次断开。无可用预测时目标速度退至 6 m/s，仍有碰撞风险。

## Sensor paths / 观测层级

- **Matrix**. Seeds 101, 202, 303 per scene. O uses exact current position and velocity of the simulated actor and constant velocity extrapolation without reading its future. O has one nominal cell per seed and scene. V, F, QI each have normal, outage, occlusion and joint. Six blocks of thirteen runs. V only consumes simulated camera estimates. F and QI use both sensors. This is a simulated box experiment, with no image detector in these cells.
- A center must be within 2.5–65 m depth and satisfy |460x/z| < 320. Seed, frame and stream address separate Gaussian draws shared across methods. Camera standard deviations in right/down/forward metres are (0.28, 0.15, 0.4 + 0.0015z²), LiDAR (0.18, 0.10, 0.35). Fixed class priors 4.2 × 1.8 × 1.5 m and boxes projected from the noisy center. Neither true actor dimensions, ID nor future trajectory are passed to fusion. Nominal per-stream dropout 3%. Quality is a noisy score clipped to [0.01, 0.99] with mean parameter 0.86 and SD 0.13.
- **Outage** removes LiDAR on [1.4, 2.9) s, **occlusion** masks both streams on [1.4, 2.4) s. **Joint** on [1, 4) s raises dropout to 35%, doubles camera and triples LiDAR standard deviations, and lowers the score mean parameter to 0.28. No outage flags or schedule enter the estimator. Score correlation with noise is imposed by design and may favor QI. Random numbers are shared. Measurements must diverge once ego motions diverge.
- **Raw development check**. Brake and merge QI/normal/700 plus the F audit. A vertical rear billboard uses BGR training crop KITTI Tracking 0003/000050.png, rows 169:303 and columns 640:820. Left/right pinholes 640×320, focal 460 px, baseline 0.54 m, height 1.73 m. Rear surface depth equals center depth minus 2 m. A range-dependent return grid with 0.012 m Cartesian noise samples the same rear surface. Geometry is approximate, with no ray-traced scene, realistic background, distractors or occluding traffic. One texture selected on development data has known missed detections. Do not distribute the source image or derived arrays.
- The COCO sibling Detector at input 640, model SHA-256 `68cde95ba7c0ffae44ea5c6b2b114d87bb7d2c632a692dee3ea9b8f662773df1`, processes left images. StereoSGBM estimates depth. The independent LiDAR detector consumes only points and calibration. The reference audit saves all three input arrays locally and checks SHA-256 against trajectory records. Raw brightness and thinning switches are outside this comparison. Timing includes array serialization in raw audits. Each run reports first frame and P50/P95 after excluding the first five frames, for sensing through tracking and for planning. These exclude model initialization, vehicle integration and the evaluator.

框级使用按种子、帧号和传感器确定的随机流。原始路径用固定训练图裁剪投影双目图像，近似采样目标后表面点云。检测、双目估深和点云聚类走实际实现。画面简单，单一纹理会随距离漏检，不能代表真实场景。仿真采用零延迟同步时钟，运行耗时另记。

## Endpoints and reporting / 统计口径

At 10 Hz evaluate signed separating-axis clearance between an ego rectangle 4.30 × 1.84 m centered 1.35 m ahead of its rear axle and a 4.00 × 1.84 m actor. The greatest separating projection is a conservative distance proxy, negative in penetration. Contact within 1e−9 m counts as collision. There is no continuous collision check. TTC is the longitudinal gap divided by closing speed when lateral projections overlap, gap is nonnegative and closing speed exceeds 1e−6 m/s. Otherwise TTC is missing. Record minimum valid value and count, completion, timeout, time below 0.2 m/s, lateral RMSE, time to goal, acceleration and finite-difference jerk RMS. CV versus hold-position ADE/FDE uses planar distances to the single actor for planner-selected tracks, with 0.5, 1 and 2 s of observed follow-up. Report eligible and used origins, avoiding right censoring and missing-track imputation.

Primary contrast = arithmetic mean of 18 paired QI minus F run-minimum clearances over degraded cells. Require ≥ +0.25 m (about one camera lateral SD), nominal six-pair mean ≥ −0.25 m, and separately in each group no more collisions or timeouts, at least one common completion and mean delay on common completions ≤ 0.5 s (five ticks). Report every pair and all non-completions, plus nominal O/V controls. Independent scripts n = 2, so no bootstrap interval or significance claim. Illustrate the first failed run in fixed loop order, else the smallest degraded paired clearance change, ties in loop order. A failed threshold is a negative result. No controller tuning after opening results.

主对照是 18 个退化配对的最小间距均值差 QI−F。要求改善至少 0.25 m，正常场景平均损失不超过 0.25 m。两组分别检查碰撞数、超时数不增加，共同完成样本至少一对且平均通行延迟不超过 0.5 s。列出所有配对和失败，不把相邻帧、重复种子或理想感知重复当独立行程。

## Commands / 复现

Use the five sibling repository folders with the frozen Python environment. From the flagship root, substitute private paths for MODEL and TEXTURE. All destinations must be new.

```text
python -m pytest -q simulation/test_loop.py
python -m simulation demo outputs/example
python -m simulation audit outputs/box-audit
python -m simulation audit outputs/raw-audit --weights MODEL --texture TEXTURE
python -m simulation raw-scenes outputs/raw-scenes --weights MODEL --texture TEXTURE
python -m simulation matrix outputs/matrix
python -m simulation.verify outputs/raw-audit
python -m simulation.verify outputs/matrix
```

Run the verifier on each output folder. Read results.json per run and the verifier output for paired comparisons. The .jsonl.gz files are sequential frame records. The verifier checks saved trajectories, sensor arrays in raw audits, control, dynamics, geometry and recomputed metrics. It does not independently reimplement either sensor detector.
