# 相机与激光雷达退化下的跟踪 / Tracking under sensor degradation

[中文 PDF](zh.pdf) · [English PDF](en.pdf) · [Figures](figures.md) · [Slides](../talk/research.pdf) · [Replay](../talk/replay.html)

两份报告共用正文源码、公式、表格和 BibTeX。日期标示实验冻结日。图 1 是车辆序列配对差，图 2 为 24 个脚本与种子配对。图表独立重算不需要原始图像。真实感知复现实验另需许可数据和历史模型，详见[复现文档](../docs/reproduce.md)。

Both editions use shared LaTeX, equations, tables and bibliography. The report date denotes the experiment freeze. Figure 1 uses paired sequence differences. Figure 2 shows all 24 scenario-seed pairs. Plotting and checking the aggregate results require no sensor files. Follow the [reproduction guide](../docs/reproduce.md) for inference and training.

### Build / 编译

Run from the repository root with the pinned Python requirements and TeX Live 2026 including XeLaTeX, BibTeX, ctex and Fandol. These commands regenerate the figures and replace the two PDFs. 在项目根运行。脚本会覆盖同名图表和报告。

```text
python paper/recompute.py
python paper/figures.py
python paper/build.py
```

[Source tables](../results/tracking-v1/) · [Closed-loop data](../results/h4-v1/) · [Measurement code](../benchmark.py) · [Citations](portfolio.bib)

The plots read the public aggregate files. The manuscript tables are typeset from the checked values. Use the console output and source tables to compare unrounded values before revising the paper. 中英文共用数值表。修改实验后需复核表格和正文。
