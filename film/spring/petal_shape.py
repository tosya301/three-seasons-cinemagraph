"""一片樱花瓣：根部尖、上半最宽、顶上一个小缺口；平涂两块颜色加一道细墨线，和人物同一种画法。单位是成片像素。"""

import cv2, numpy as np
from scipy.interpolate import CubicSpline

F = np.float32
BASE, SHADE, INK = (232, 226, 250), (198, 186, 240), (104, 84, 150)  # BGR
SIDE = [
    (0, 0), (0.13, 0.10), (0.31, 0.28), (0.45, 0.50), (0.485, 0.70), (0.41, 0.87), (0.27, 0.975), (0.14, 1.0)
]  # 右半边：根在下，最宽在三分之二处，顶上两个圆角夹一个小缺口（长、宽都按 1 算）


def petal(L=34, W=27, notch=0.12, bend=0.0, n=26):
    """轮廓点，根在 (0,0)，朝 +y 长；bend 是往一边弯多少。"""
    p = np.float64(SIDE)
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    r = CubicSpline(u, p)(np.linspace(0, u[-1], n))
    r[:, 0] = np.maximum(r[:, 0], 0)
    q = np.r_[r, [[0, 1 - notch]], (r * [-1, 1])[::-1][:-1]] * [W, L]
    q[:, 0] += bend * (q[:, 1] / L) ** 2 * W
    return q


def place(p, x, y, ang, flip=1.0, squash=1.0):
    """摆到 (x, y)、转 ang 度；squash < 1 是侧过来贴着头发，看起来窄一点。"""
    a = np.radians(ang)
    q = p * [flip * squash, 1]
    q = q - q.mean(0)
    return np.stack([x + q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), y + q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1)


def draw(im, q, base=BASE, shade=SHADE, ink=INK, lw=2.0, S=8):
    """画到 im 上（8 倍超采样）。q 是 place() 给的点。"""
    x0, y0 = np.floor(q.min(0) - 6).astype(int)
    x1, y1 = np.ceil(q.max(0) + 6).astype(int)
    h, w = y1 - y0, x1 - x0
    if x1 <= 0 or y1 <= 0 or x0 >= im.shape[1] or y0 >= im.shape[0]:
        return  # 整片在画面外
    at = lambda p: np.int32(np.rint((np.float64(p) - [x0, y0]) * S))
    m = lambda f: (
        cv2.resize(f(np.zeros((h * S, w * S), np.uint8)), (w, h), interpolation=cv2.INTER_AREA).astype(F) / 255
    )
    a = m(lambda b: cv2.fillPoly(b, [at(q)], 255))
    l = m(lambda b: cv2.polylines(b, [at(q)], True, 255, int(lw * S)))
    s = m(lambda b: cv2.fillPoly(b, [at(q[len(q) // 2 :].tolist() + [q[0].tolist()])], 255))
    H, W = im.shape[:2]
    c = np.s_[max(-y0, 0) : h - max(y1 - H, 0), max(-x0, 0) : w - max(x1 - W, 0)]
    a, l, s = a[c], l[c], s[c]
    y0, x0, y1, x1 = max(y0, 0), max(x0, 0), min(y1, H), min(x1, W)
    h, w = a.shape
    z = im[y0:y1, x0:x1].astype(F)
    f = np.ones((h, w, 3), F) * base
    f = f + (F(shade) - f) * (s * 0.75)[..., None]
    z = z * (1 - a[..., None]) + f * a[..., None]
    z = z + (F(ink) - z) * (l * 0.92)[..., None]
    im[y0:y1, x0:x1] = np.clip(np.rint(z), 0, 255).astype(np.uint8)
