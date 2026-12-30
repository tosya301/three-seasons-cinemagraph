"""素材和中间文件放在哪，都写在这里。

assets/   随仓库提供的图和图层
work/     渲染时生成的逐帧数据，一帧约 19 MB，全套约 200 GB，不进仓库。想放到别的盘：先设好环境变量 HARBOR_WORK
"""

import os
from pathlib import Path

import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
WORK = Path(os.environ.get("HARBOR_WORK", ROOT / "work"))
AUTUMN, WINTER, TO_WINTER, SPRING, TO_SPRING = (
    WORK / n for n in ("autumn", "winter", "to_winter", "spring", "to_spring")
)
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba"))

# 人物图层：代码里叫什么 → 文件名。贴图都是 2416×2576：人物区 604 像素宽，放大 4 倍来画，边缘才细
LAYER = {
    "左上": "hair_left_upper", "左下": "hair_left_lower", "右": "hair_right", "中": "hair_back", "丝": "hair_fine",
    "主体": "body", "衣摆": "coat_flap", "摆后": "behind_flap", "身": "body", "围巾": "scarf", "侧发": "side_lock",
    "衣": "clothes", "头": "head", "右后发": "back_right", "左后发": "back_left"
}
FIGURE = {
    "秋": ("autumn/figure", ("左上", "左下", "右", "中", "丝", "主体", "衣摆", "摆后")),
    "冬浅": ("winter/figure_light", ("身", "围巾", "侧发")), "冬深": ("winter/figure_dark", ("身", "围巾", "侧发")),
    "春": ("spring/figure", ("衣", "右后发", "左后发", "头", "侧发"))
}

# 镜头前虚焦的樱花，一簇一张
BLOSSOM = {
    "片": "patch", "左一": "left_1", "左二": "left_2", "左三": "left_3", "左四": "left_4", "左五": "left_5", "右一": "right_1",
    "右二": "right_2", "右三": "right_3"
}


def read(p, flag=cv2.IMREAD_COLOR):
    """读图。中文路径在 Windows 上也能读。"""
    v = cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
    if v is None:
        raise SystemExit(f"读不出这张图：{p}")
    return v


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix, v)[1].tofile(str(p))


def figure(name, only=None):
    """人物的几层贴图，{层名: BGRA}。颜色已经乘过透明度，叠的时候直接「新的 + 旧的 ×（1 − 透明度）」。"""
    d, names = FIGURE[name]
    return {n: read(ASSETS / d / f"{LAYER[n]}.png", cv2.IMREAD_UNCHANGED) for n in ([only] if only else names)}


def save_figure(name, layers):
    for n, v in layers.items():
        write(ASSETS / FIGURE[name][0] / f"{LAYER[n]}.png", v)
