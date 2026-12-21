# 版本记录

## v1.1.0 · 融合与三维跟踪

基线为 v1.0.0，提交 `0c8884e1c6b0fd96733928de879ccd101a0a3322`。

新增公开表格复核工具、中文报告和视频，可逐序列检查固定融合与自适应融合的差异。原有跟踪表和闭环结果分开复核，沿用已登记的依赖版本。

### 离线复核

按[首页](README.md)配置环境，在仓库根目录运行以下命令。

```bash
python -B review.py
```

核对 77 个主比较配对和 32 帧离线回放。KITTI Tracking 七个留出序列的内部三维 HOTA 平均提高 0.157 点，区间跨零，未达到 0.5 点门槛。

### 报告与演示文件

下表列出仓内文件的 SHA-256。Markdown 按 UTF-8 和 LF 换行计算，二进制文件按原始字节计算。

| 文件 | SHA-256 |
|---|---|
| [docs/report.md](docs/report.md) | `b13d76c77d39a400b63ce4c575090de448290ffa9afa0de91596f04e257535e0` |
| [talk/fusion.mp4](talk/fusion.mp4) | `ea37056903ab9ecde32c79e9d80af3e3f65d82fe3db0e1299090a57cbb5172aa` |
| [paper/zh.pdf](paper/zh.pdf) | `0ba4cc5178ffb3171359747fa8206318e0dda552f1e9ee55cb82e6a0e02306b2` |
| [talk/research.pdf](talk/research.pdf) | `3bf36dfedb9400a53ebd52ab230bdf969c595bde1afba6bfecad974336dfffdd` |
| [talk/research.pptx](talk/research.pptx) | `15803653186329b2acb4f7cd20edf09b1c63b0d6de693c0f40743bb63726d1ae` |

公开展示未另授软件或数据许可。点云质量材料另见[第三方署名](point_quality/NOTICE.md)。详见[许可与来源](LICENSE.md)。
