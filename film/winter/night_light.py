"""把白天画的人物放进深夜：整体偏蓝、压暗一点，右边路灯照到的地方发琥珀色，脸最暖最亮；鼻头冻得微红。

全部做成每个像素一个倍数（颜色 × 倍数），脸上的眼睛、嘴每帧重画以后照样乘，不会忽明忽暗。颜色顺序是 BGR。
"""

import cv2, numpy as np
from film.common.face import ZONE, HAIR, TX0, TY0

F = np.float32
K = 2416 / 2048
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
bgr = lambda r, g, b: F([b, g, r])
AMB, HAIRC, SKIN = bgr(0.76, 0.84, 0.95), bgr(0.80, 0.83, 0.92), bgr(0.93, 0.885, 0.905)  # 夜色、头发、脸
LAMP, DIM = bgr(0.97, 0.855, 0.68), bgr(0.80, 0.79, 0.80)  # 右边灯照到的、左边只有一点余光的
NOSE = (1262, 758)  # 鼻头正中（贴图像素）


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def poly(shape, *ps, k=K):
    m = np.zeros(shape, np.uint8)
    for p in ps:
        cv2.fillPoly(m, [np.int32(np.rint(np.array(p, float) * k * 16))], 1, cv2.LINE_8, 4)
    return m.astype(F)


FACE = [
    (1150, 640), (1150, 790), (1172, 832), (1222, 868), (1272, 888), (1330, 872), (1392, 838), (1412, 800),
    (1440, 772), (1470, 772), (1535, 760), (1535, 664), (1480, 650), (1430, 560), (1200, 560)
]  # 脸和耳朵的大致范围，里面再按颜色认皮肤


def gain(tex, body=False):
    """每个像素的倍数。tex 是预乘透明度的 BGRA。"""
    a = tex[..., 3].astype(F) / 255
    c = tex[..., :3].astype(F) / np.maximum(a, 0.05)[..., None]
    h, w = a.shape
    V = c.max(2)
    warm = c[..., 2] - c[..., 0]
    x = np.arange(w, dtype=F)[None]
    y = np.arange(h, dtype=F)[:, None]
    hair = (
        sm(14, 24, warm)
        * (1 - sm(52, 66, warm))
        * sm(4, 14, c[..., 2] - c[..., 1])
        * (1 - sm(168, 186, V))
        * (1 - sm(1360, 1420, y))
    )
    M = AMB + (HAIRC - AMB) * G(hair, 1.2)[..., None]
    side = sm(1080, 1560, x + 0.18 * (y - 1000))
    leaf = 1 - sm(58, 84, c[..., 1] - c[..., 0])
    near = sm(1290, 1500, x + 0.18 * (y - 600))
    lit = np.maximum(sm(186, 212, V) * near * 0.86, sm(196, 216, V) * sm(20, 40, warm) * np.maximum(near, (y > 1072)))
    lit = G(np.maximum(lit * leaf, sm(182, 200, V) * sm(46, 66, warm) * (y > 900)), 0.9)
    L = DIM + (LAMP - DIM) * side[..., None]  # 白的、米色的东西只要在靠灯的一侧就整个偏暖，亮暗关系不变
    if body:
        f = poly(a.shape, FACE, k=1)
        skin = f * sm(172, 190, V) * sm(44, 62, warm)
        hr = poly(a.shape, *HAIR)
        eye = poly(a.shape, *ZONE) * (1 - hr)
        skin = G(np.maximum(cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), eye), 1.4)
        lit = lit * (1 - G(f, 2))
    M = M + (L - M) * lit[..., None]
    M = (
        M * (1 + 0.06 * side[..., None] * bgr(1.2, 0.7, 0)) * (1 - 0.10 * sm(1900, 2416, y))[..., None]
    )  # 靠灯的一侧暖一点，裙子往下暗一点
    if body:
        M = M + (SKIN - M) * skin[..., None]
    return M.astype(F)


def shade(tex, M):
    v = tex.astype(F)
    v[..., :3] *= M
    return np.clip(np.rint(np.minimum(v, v[..., 3:])), 0, 255).astype(np.uint8)


def palette(P):
    """现画的左边头发用的颜色，同样的倍数。"""
    q = {}
    for n, c in P.items():
        m = {"lit": DIM * bgr(1.06, 1.0, 0.9), "hot": LAMP, "ink": F([1, 1, 1])}.get(n, HAIRC)
        q[n] = tuple(float(v) for v in F(c) * m)
    return q


def nose(im, x0=TX0, y0=TY0):
    """冻红的鼻头，画在打好光的脸上（贴图里 x0,y0 起的一小块，BGR）：先把白天那颗大白点抹成皮肤色，再铺一层柔的红，最后留一点很小的亮。"""
    v = im.astype(F)
    h, w = v.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=F) + x0, np.arange(h, dtype=F) + y0)
    cx, cy = NOSE
    e = lambda ax, ay, dx=0, dy=0: np.sqrt(((X - cx - dx) / ax) ** 2 + ((Y - cy - dy) / ay) ** 2)
    sk = np.median(v[cy - y0 - 26 : cy - y0 - 18, cx - x0 - 10 : cx - x0 + 11].reshape(-1, 3), 0)
    m = (1 - sm(0.92, 1.12, e(15, 12, 0, -3)))[..., None]
    v = v * (1 - m) + sk * m
    a = (np.exp(-(e(24, 13.5, -1, 2) ** 2.6)) * 0.62)[..., None]
    v = v * (1 - a * bgr(0.015, 0.27, 0.235) / 0.62 * 0.9)
    a = ((1 - sm(0.7, 1.15, e(5.2, 3.6, 1.5, -4.5))) * 0.7)[..., None]
    v = v * (1 - a) + bgr(246, 216, 202) * a
    return v
