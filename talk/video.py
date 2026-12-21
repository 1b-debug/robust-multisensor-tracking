"""用发布表和内嵌字幕生成 45 秒无声视频。"""

import csv
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
data = json.loads((ROOT / "results/tracking-v1/summary.json").read_bytes())["Car"]
primary = data["primary"]["QI-F"]
with (ROOT / "results/h4-v1/case.csv").open() as source:
    case = list(csv.DictReader(source))
ink, mint, rust, mute = "#F6F6F2", "#65E1C1", "#FFAA78", "#AAC1CB"
fonts = {n: ImageFont.truetype("msyh.ttc", n) for n in (22, 27, 31, 48, 60)}
scenes = [
    ("双目与激光雷达该怎样调权？", "固定融合 F 保持观测噪声不变，QI 依据质量和历史新息调节。"),
    ("同一观测，更新后跨过诊断阈值", "两组都接受了观测。调低位置权重后，QI 的框与真值重合更少。"),
    ("低照有改善，联合退化反而下降", "每个条件对七段序列等权平均。十一种退化的平均增益未达门槛。"),
    ("七段序列里，仅三段改善", "五个地理块重采样的区间跨过零，无法确认普遍收益。"),
    ("闭环反例：理想状态也会碰撞", "规划器只查当前和一秒后，漏掉中间的穿越。两类脚本不足以推断道路安全。"),
]


def draw_frame(i):
    page, step = divmod(i, 90)
    u = min(step / 28, 1)
    img = Image.new("RGB", (1280, 720), "#0D2331")
    d = ImageDraw.Draw(img)

    def label(x, y, s, n=27, color=ink):
        box = d.textbbox((x, y), s, font=fonts[n])
        assert box[2] <= 1260 and box[3] <= 710, s
        d.text((x, y), s, font=fonts[n], fill=color)

    label(64, 34, f"1b-debug    /    多传感器融合研究                                     {page+1:02}    /    05", 22, mint)
    label(64, 86, scenes[page][0], 48)
    if page == 0:
        label(68, 184, "KITTI Tracking    /    车辆    /    7 段留出序列    /    11 种退化", 27, mute)
        for j, (a, b) in enumerate([("双目视觉", "检测与估深"), ("激光雷达", "点云聚类")]):
            y = 270 + j * 150
            d.rounded_rectangle((68, y, 385, y+112), 12, "#1D4150")
            label(96, y+10, a, 31, mint)
            label(96, y+60, b)
            end = 382 + int(272*u)
            d.line((385, y+56, end, y+56+(1-2*j)*75*u), fill=mint, width=4)
        d.rounded_rectangle((654, 290, 1210, 513), 12, "#1D4150")
        label(698, 309, "配对、滤波与轨迹更新", 31, mint)
        label(698, 383, "F    噪声倍率恒为 1")
        label(698, 440, "QI   倍率 0.5 至 8，历史最多 8 次")
    elif page == 1:
        label(68, 180, "联合退化    /    0010 第 2 帧    /    轨迹 1    /    QI 噪声倍率 2.244", 27, mute)
        for j, (name, value) in enumerate([("F", .278), ("QI", .246)]):
            y = 300+j*98
            label(75, y, name, 31)
            end = 210 + value * 2750 * u
            d.rectangle((210, y, end, y+42), mint if not j else rust)
            label(1000, y, f"{value:.3f}", 31)
        d.line((898, 262, 898, 470), fill=ink, width=3)
        label(820, 222, "IoU = 0.25")
        label(69, 511, "这里用单阈值诊断。正式 HOTA 综合 19 个阈值。", 27, mute)
    elif page == 2:
        label(68, 180, "车辆内部三维 HOTA 差值    /    QI − F    /    点", 27, mute)
        for j, (name, value) in enumerate([("低照", data["condition"]["dark"]["mean"]),
                                          ("联合退化", data["condition"]["joint"]["mean"]),
                                          ("退化均值", primary["mean"]), ("预设门槛", .5)]):
            y = 257+j*79
            label(70, y, name, 31)
            x = 550 + 410*value*u
            d.rectangle((min(x,550), y, max(x,550), y+39), mute if j==3 else mint if value>0 else rust)
            label(1010, y, f"{value:+.3f}", 31)
        d.line((550,240,550,552), fill=ink, width=2)
    elif page == 3:
        label(68, 177, "每段序列的 11 条件平均差    /    HOTA 点", 27, mute)
        for j, (name, value) in enumerate(primary["sequences"].items()):
            y = 240 + j*47
            label(73, y, name)
            x = 337 + value*240*u
            d.rectangle((min(337,x), y+6, max(337,x), y+29), mint if value>0 else rust)
            label(653, y, f"{value:+.3f}")
        label(850, 252, "平均差", 27, mute)
        label(850, 298, f"{primary['mean']:+.3f}", 60, mint)
        label(850, 419, "95% 重采样区间", 27, mute)
        label(850, 473, "[−0.204, +0.436]", 31)
    else:
        label(68, 178, "自建并线仿真    /    merge-101-O-normal    /    有符号间距（米）", 27, mute)
        k = min(31, step//2)
        pts = [(90+22*j, 493-20*float(r["clearance"])) for j,r in enumerate(case)]
        d.line((80,493,792,493), fill=mute, width=2)
        if k:
            d.line(pts[:k+1], fill=mint, width=5)
        x,y = pts[k]
        d.ellipse((x-9,y-9,x+9,y+9), fill=rust)
        label(79,515,"0 秒")
        label(705,515,"3.1 秒")
        label(838,260,f"第 {k} 帧    {case[k]['seconds']} 秒",31)
        label(838,321,f"{float(case[k]['clearance']):+.3f} m",48, rust if k==31 else mint)
        label(838,426,"第 30 帧指令 +2.5 m/s²")
        label(838,477,"第 31 帧车身重叠",27,rust)
    d.rectangle((0,595,1280,720), "#071822")
    label(63,613,scenes[page][1])
    label(65,666, "来源    KITTI Tracking 聚合结果与自建闭环仿真    /    仅作离线研究",22,mute)
    d.rectangle((0,714,1280*(i+1)/450,719),mint)
    return img


if __name__ == "__main__":
    command = [sys.argv[1], "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", "10", "-i", "-", "-c:v", "libx264", "-threads", "1",
               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(HERE / "fusion.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for index in range(450):
            proc.stdin.write(draw_frame(index).tobytes())
    sys.exit(proc.returncode)
