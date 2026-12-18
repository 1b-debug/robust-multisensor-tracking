# Multisensor fusion, 3D tracking and driving control under sensor degradation

[中文](README.md) · [Offline replay](talk/replay.html) · [English paper](paper/en.pdf) · [Research slides](talk/research.pdf) · [Measurements](results/tracking-v1/tracking.csv) · [Reproduction](docs/reproduce.md)

**When images darken or point clouds thin out, does downweighting suspect observations preserve car tracks?** Across 7 held-out KITTI Tracking sequences, adaptive fusion QI gained **0.157 points** over fixed fusion F in internal 3D HOTA. Only 3 sequences improved. The 95% geographic block bootstrap interval was [−0.204, +0.436]. This fell short of the registered +0.5 point threshold.

![Paired changes and intervals for 11 degradations. Low light improved while joint degradation hurt.](paper/tracking.png)

The difference was +1.003 points in low light and −0.401 under joint degradation. The first diagnostic mismatch in the registered order occurred at frame 2 of sequence 0010. Both methods accepted the same observation for track 1. QI scaled the measurement covariance by 2.244. Its 3D IoU of 0.246 and F's 0.278 landed on opposite sides of the 0.25 diagnostic threshold. HOTA itself spans 19 thresholds.

## From observations to tracks

[Stereo and LiDAR proposals](sensors.py) → [calibration and ego compensation](geometry.py) → [pairing, assignment and filtering](fusion.py) → [prediction and risk](contracts/README.md) → [scoring](evaluation/README.md). A historical six-class YOLO11n trained from random initialization on 2,400 COCO images supplies boxes for SGBM depth estimation. LiDAR clustering is independent. The [detector repository](https://github.com/1b-debug/coco2017-scratch-detector) reports the newer TinyDet study and official pretrained reference separately.

$$
R_{s,t}=R_{s,0}\,\mathrm{clip}\left(
[1+3(1-q_{s,t})^2]\,
\frac{2+\sum_{j\in W_{s,t}}\min(\mathrm{NIS}_{s,j}/3,6)}
{2+|W_{s,t}|},\,0.5,\,8\right).
$$

For each track, sensor $s$ has a baseline covariance in world coordinates and a current quality $q$. Window $W$ contains up to 8 preceding accepted 3D normalized innovation squared values. F holds the multiplier at 1, Q uses only quality, I uses only history and QI combines both. All start with the same unscaled covariance. Missing measurements trigger prediction only. Deletion follows expiry.

| Test | Paired observation | Interpretation |
|---|---|---|
| H2 Complementarity | QI−Q +0.118 points, QI−I −0.066 points | Both needed +0.25 points |
| H3 Original ID recovery | 20 frames without either stream, retention 12 → 24 frames, recovery 0 → 42 / 57 | Short retention necessarily expires. With a 5-frame gap, recovery fell from 67 to 64 / 77 |
| Point learning | Brier on 67,246 proposals fell from 0.285 to 0.065–0.067 | The 3 seeds gained +0.205, +0.274 and +0.229 tracking points, below +0.5 |
| H4 Feedback | Mean minimum clearance change was +0.00329 m across 18 degraded pairs | Below +0.25 m. Even ideal perception led to a collision at 3.1 s when the planner missed a crossing |

[Registration and stopping](docs/tracking-v1.md) · [Sequence results and intervals](results/tracking-v1/summary.json) · [Point training](point_quality/README.md) · [Proposal scores](results/tracking-v1/point.json) · [78 closed-loop runs](results/h4-v1/README.md) · [CARLA feedback check](carla_probe/README.md)

## Local run

Use a dedicated parent directory, Windows x64, Git and uv. This fetches 4 pinned sibling repositories. The box-level braking demo needs no KITTI files or weights. Choose a new output directory each time. Download the replay HTML and open it locally in a browser.

~~~powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
.venv\Scripts\python.exe components.py --fetch
.venv\Scripts\python.exe -m simulation demo runs/demo
.venv\Scripts\python.exe -m simulation.verify runs/demo
~~~

Expect `brake-700-QI-normal`, completion with minimum separation near 3.424 m and verification count 1. See [installation, raw inference and full study](docs/reproduce.md).

## Scope and attribution

The labeled KITTI split is 9 / 5 / 7 sequences for training, development and evaluation, separated by [sequence and geographic block](docs/coordinates.md). Raw drive identities remain unconfirmed. Only 5 evaluation sequences contain eligible pedestrians. TrackEval handles KITTI 2D conventions. The local 3D analysis retains 2D visibility filtering. Recorded sequences are offline. The two simulated scripts separate the formal box matrix from stereo and LiDAR feedback tests. The 294-frame CPU run without detection caching achieved about 2.74 frames/s after warm-up, below nominal 10 Hz. [Timing scope and percentiles](results/tracking-v1/benchmark.json)

The study builds on AB3DMOT, PointNet, HOTA and [related work](paper/portfolio.bib). 1b-debug selected the direction and acceptance scope. Codex implemented, ran, checked and documented the study. [Contributions and revisions](CONTRIBUTIONS.md) · [Rights and sources](LICENSE.md)
