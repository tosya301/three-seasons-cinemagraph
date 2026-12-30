"""从生成的图里去掉镜头前那几枝画得太清楚的樱花，露出后面的天、山和对岸。不重画，不再花钱生图。

同一个机位的白天底图里本来就没有树枝。两张图在每个小窗里拟合「白天的颜色 → 清晨的颜色」，换色后和生图比：差得多、又挨着树枝的就是花和叶子，换成换过色的白天底图。
她身后的背景（behind）分两截补：下面裙子两边的栏杆用换过色的白天底图接，线是连着的；上面头和头发旁边用最近的背景颜色补，那里白天底图是糊的，换过来会留一圈色带。

用法：clear(整张 2880×2168 的 BGR)      只改上面 800 行；behind(整张, 她的蒙版 0–1)
"""

import cv2, numpy as np
from film.to_winter.bare_branches import bare
from film.common.files import ASSETS, read

F = np.float32
W, TOP = 2880, 800
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def fit(A, B, w, s=46, eps=60.0):
    """每个颜色通道局部线性：A = k·B + c，只拿 w 里的像素算。"""
    h_, w_ = w.shape
    q = 0.25
    dn = lambda v: cv2.resize(v, (w_ // 4, h_ // 4), interpolation=cv2.INTER_AREA)
    up = lambda v: cv2.resize(v.astype(F), (w_, h_), interpolation=cv2.INTER_CUBIC)
    Q = dn(w)
    r = s * q
    f = lambda v: G(v, r) + 2e-3 * G(v, r * 3) + 1e-6 * G(v, r * 9)
    n = f(Q)
    o = []
    for c in range(3):
        b, x = dn(B[..., c] * w) / np.maximum(Q, 1e-3), dn(A[..., c] * w) / np.maximum(Q, 1e-3)
        mb, mx = f(b * Q) / n, f(x * Q) / n
        vb, cv = f(b * b * Q) / n - mb * mb, f(b * x * Q) / n - mb * mx
        k = np.clip((cv + 0.75 * eps) / (vb + eps), 0, 1.6)
        o.append(up(k) * B[..., c] + up(mx - k * mb))
    return np.dstack(o)


def holes(m):
    p = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(p, None, (0, TOP + 1), 2)
    return (p != 2)[1:-1, 1:-1].astype(np.uint8)


base = lambda: read(ASSETS / "spring/generated/base_empty.webp").astype(F)


def clear(im):
    A = im[:TOP].astype(F)
    B = base()[:TOP]
    b = np.zeros((TOP, W), F)
    a = bare()[0]
    b[: a.shape[0]] = a
    wood = (b > 0.3).astype(np.uint8)
    near = cv2.dilate(wood, el(12))
    d = cv2.distanceTransform(1 - wood, cv2.DIST_L2, 5)
    X = np.arange(W)[None].repeat(TOP, 0)
    far = np.where(X < 640, 66, np.where(X < 1300, 80, 104))
    w = (1 - near).astype(F)  # 左边近处就是对岸的樱花树，圈小一点，别把它们也去掉
    for _ in range(6):
        r = np.abs(G(A, 1.5) - G(fit(A, B, w), 1.5)).max(2)
        m = cv2.morphologyEx(((r > 17) & (d < far)).astype(np.uint8), cv2.MORPH_OPEN, el(2)) | near
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(5))
        _, lb, st, _ = cv2.connectedComponentsWithStats(m)
        on = st[:, 4] > 400
        on[0] = False
        m = holes(on[lb].astype(np.uint8))
        w = (1 - cv2.dilate(m, el(7))).astype(F)
    e = G(cv2.dilate(m, el(10)).astype(F), 4.0)[..., None]
    o = im.copy()
    o[:TOP] = np.clip(np.rint(A * (1 - e) + fit(A, B, w) * e), 0, 255).astype(np.uint8)
    return o


def near(v, ok):
    """没有的地方用最近的颜色补，越远越糊。"""
    n = d = 0
    for g, k in ((3, 1), (9, 0.02), (30, 0.0004), (90, 1e-6)):
        n = n + k * G(v * ok[..., None], g)
        d = d + k * G(ok, g)
    return n / np.maximum(d, 1e-12)[..., None]


def behind(im, m):
    """m：她盖住的地方，已经往外放宽过。"""
    z = np.s_[904:2168, 440:2480]
    A, B, k = im[z].astype(F), base()[z], m[z].astype(F)
    f = fit(A, B, 1 - k, 30)
    g = near(A, 1 - k)
    y = np.arange(904, 2168, dtype=F)[:, None, None]
    t = np.clip((y - 1930) / 60, 0, 1)
    f = g * (1 - t) + f * t
    e = G(k, 1.2)[..., None]
    o = im.copy()
    o[z] = np.clip(np.rint(A * (1 - e) + f * e), 0, 255).astype(np.uint8)
    return o
