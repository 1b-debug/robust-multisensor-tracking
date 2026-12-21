# 相机与激光雷达退化下的跟踪

[中文技术报告](zh.pdf) · [图表说明](figures.md) · [汇报](../talk/research.pdf) · [回放](../talk/replay.html) · [文献](portfolio.bib)

报告日期标示实验冻结日，未发表。图表只读[跟踪表](../results/tracking-v1/)和[闭环数据](../results/h4-v1/)。在 Windows 安装微软雅黑、[项目依赖](../requirements.txt)与 TeX Live 2026（XeLaTeX、BibTeX、ctex、Fandol），从仓库根运行下列命令。后两步会替换图表和报告。正文数表为手工排版，修改时核对未舍入值。重新推理另需许可数据和模型，见[复现](../docs/reproduce.md)及[计时脚本](../benchmark.py)。

```text
python paper/recompute.py
python paper/figures.py
python paper/build.py
```
