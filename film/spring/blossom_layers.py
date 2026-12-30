"""镜头前虚焦的樱花：把 blossoms_blender.py 渲好的几层叠进画面（不会动的那一版，会动的见 blossoms.py）。

镜头前的叶子和花要好看，靠五件事：离镜头近、虚得开；透光；一簇一簇零碎地垂下来，中间漏出远山；右上角连成一大片，把画面框住；里面有边缘干净的光斑。
从后往前：冬天那几根树枝（bare_branches.py，再虚一倍，位置不动）→ 右上角那一大片 → 光斑 → 一簇一簇的近花 → 太阳的光漫过来。

用法：Blossom().draw(画面)      画面是 2880×2168 的 BGR，直接画在上面
"""

import cv2, numpy as np
from film.to_winter.bare_branches import bare
from film.common.files import ASSETS, BLOSSOM

F = np.float32
W, TOP = 2880, 900
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
rgb = lambda *c: F(c[::-1])


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


SUN = (2470, 250)
NAMES = ("左一", "左二", "左三", "左四", "左五", "右一", "右二", "右三")
CREAM, GOLD, PALE = rgb(255, 244, 228), rgb(255, 218, 170), rgb(255, 226, 226)
SPOTS = [
    (2665, 76, 50, 0.78, CREAM), (2740, 4, 44, 0.72, CREAM), (2783, 262, 40, 0.70, CREAM),
    (2786, 388, 36, 0.74, CREAM), (2131, 63, 46, 0.62, GOLD), (1964, 165, 35, 0.46, GOLD),
    (1175, 171, 30, 0.50, CREAM), (1752, 180, 52, 0.34, PALE), (1456, 152, 33, 0.40, PALE),
    (1918, 76, 52, 0.26, GOLD), (2246, 30, 34, 0.34, GOLD)
]  # 光斑：位置和秋天、冬天那几颗一样；亮的四颗，其余淡


def read(n):
    """渲出来的图 → 成片位置上的一层，预乘透明度，0–255。透明度那一层渲染时不降噪，虚边上有细颗粒，这里再抹 3 个像素（本来就虚了近四十像素，看不出差别）。"""
    p = cv2.imdecode(np.fromfile(str(ASSETS / f"spring/blossoms/{BLOSSOM[n]}.png"), np.uint8), -1).astype(F) / 257
    a = p[..., 3:] / 255
    p = G(np.dstack([p[..., :3] * a, p[..., 3]]), 3.0)
    return (
        cv2.resize(p, (3040, 1040), interpolation=cv2.INTER_CUBIC)[120 : 120 + TOP, 80 : 80 + W].clip(0, 255)
        if p.shape[1] != 3040
        else p[120 : 120 + TOP, 80 : 80 + W]
    )


def lift(t, g=0.80, s=1.06):
    """右上那一大片花叠花，里面压得发灰：提亮一点，颜色不跟着变淡。"""
    a = np.maximum(t[..., 3:] / 255, 1e-3)
    c = np.clip(t[..., :3] / a / 255, 0, 1) ** g
    m = c.mean(2, keepdims=True)
    return np.dstack([np.clip(m + (c - m) * s, 0, 1) * 255 * a, t[..., 3]])


class Blossom:
    def __init__(s):
        w = np.zeros((TOP, W), F)
        b = bare()[0]
        w[: b.shape[0]] = b
        s.wood = sm(0.04, 0.96, G(w, 10)) * 0.84
        s.mass = lift(read("片"))
        s.near = {n: read(n) for n in NAMES}
        Y, X = np.mgrid[:TOP, :W].astype(F)
        s.XY = X, Y
        d = (X - SUN[0]) ** 2 + (Y - SUN[1]) ** 2
        s.glow = (0.44 * np.exp(-d / (2 * 150**2)) + 0.20 * np.exp(-d / (2 * 430**2)))[..., None] * F(
            [0.70, 0.89, 1.0]
        )

    def draw(s, im):
        v = im[:TOP].astype(F)
        X, Y = s.XY
        w = s.wood[..., None]
        v = v * (1 - w) + rgb(112, 80, 90) * w
        on = w.copy()

        def put(t):
            v[:] = v * (1 - t[..., 3:] / 255) + t[..., :3]
            on[:] = on + (1 - on) * t[..., 3:] / 255

        put(s.mass)
        for x, y, r, k, c in SPOTS:
            z = np.s_[max(y - r - 5, 0) : y + r + 6, max(x - r - 5, 0) : x + r + 6]
            e = np.hypot(X[z] - x, (Y[z] - y) * 1.05)
            a = (np.clip((r - e) / 5 + 0.5, 0, 1) * k * (0.84 + 0.16 * sm(r * 0.55, r, e)))[..., None]
            v[z] = v[z] * (1 - a) + c * a
        for n in NAMES:
            put(s.near[n])
        im[:TOP] = np.clip(np.rint(v + (255 - v) * s.glow * on), 0, 255).astype(np.uint8)
        return im
