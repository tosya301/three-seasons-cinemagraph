"""会飞的枫叶：尖尖的七瓣、每瓣沿叶脉分成一明一暗两半、细黑边。在空中绕三个轴翻，侧过来会变窄。

leaf() 把一片叶子画进一小块颜色乘过透明度的 BGRA。快的叶子在一帧里多画几次再平均，就是动态模糊；虚焦的先画小图再放大、揉匀。
"""

import cv2, numpy as np
from film.common.strands import paint

F = np.float32
LOBES = [
    (0, 1.0, 0.150), (40, 0.93, 0.142), (-41, 0.95, 0.142), (82, 0.76, 0.125), (-80, 0.73, 0.125),
    (124, 0.44, 0.095), (-126, 0.46, 0.095)
]  # 每瓣：朝哪边（度，0 是叶尖）、多长、半宽
# 颜色（BGR）：亮半、暗半、叶脉和边
INKS = {
    "橙": ((58, 128, 222), (44, 98, 190), (26, 44, 92)), "红": ((62, 86, 188), (48, 64, 150), (26, 28, 74)),
    "黄": ((74, 176, 236), (54, 142, 212), (28, 66, 120)), "褐": ((66, 92, 150), (50, 70, 122), (28, 34, 64)),
    "金": ((60, 152, 232), (46, 116, 204), (26, 52, 104))
}


def shape(seed=0):
    """一片叶子的零件：[(多边形, 0 亮 1 暗)]、外轮廓、叶柄。单位是叶尖到中心 = 1，y 朝上是叶尖。"""
    r = np.random.default_rng(seed)
    L = sorted((a + r.uniform(-4, 4), l * r.uniform(0.92, 1.06), w * r.uniform(0.92, 1.1)) for a, l, w in LOBES)
    u = lambda a, d: np.array([np.sin(np.radians(a)), -np.cos(np.radians(a))]) * d
    n = len(L)
    notch = [u((L[i][0] + L[i + 1][0]) / 2, 0.30 * min(L[i][1], L[i + 1][1]) + 0.06) for i in range(n - 1)]
    base = u(180, 0.10)
    parts = []
    out = []
    for i, (a, l, w) in enumerate(L):
        lo = notch[i - 1] if i else base
        hi = notch[i] if i < n - 1 else base
        tip = u(a, l)
        side = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        A = [lo, u(a, l * 0.42) - side * w, u(a, l * 0.72) - side * w * 0.55, tip]
        B = [tip, u(a, l * 0.72) + side * w * 0.55, u(a, l * 0.42) + side * w, hi]
        o = np.zeros(2)
        parts += [(np.array([o] + A), 0 if i % 2 == 0 else 1), (np.array([o] + B), 1 if i % 2 == 0 else 0)]
        out += A + B[1:]
    b = r.uniform(-0.16, 0.16)
    s = np.linspace(0, 1, 9)
    stem = np.stack([b * s**2, 0.10 + 0.62 * s], 1)
    w = (0.022 - 0.008 * s)[:, None] * [1, 0]
    return parts, np.array(out), np.r_[stem - w, (stem + w)[::-1]], [(np.zeros(2), u(a, l * 0.9)) for a, l, _ in L]


SHAPES = [shape(i) for i in range(6)]


def spin(a, b, c, thin=0.17):
    """绕竖轴转 a、绕横轴转 b、在画面里转 c：返回 2×2 的投影，和正面朝哪（1 正对，-1 背面）。正好侧过来时也留一点厚度 thin，不然只剩一条细线。"""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    ca, cb = (np.copysign(max(abs(v), thin), v) for v in (ca, cb))
    R = np.array([[cc, -sc], [sc, cc]]) @ np.array([[ca, sa * sb], [0, cb]])
    return R, ca * cb


def draw(im, x, y, size, R, face, ink, k, light, edge=1.0):
    """把第 k 种形状画进 im，中心 (x, y)，叶尖到中心 size 像素。"""
    parts, out, stem, veins = SHAPES[k % len(SHAPES)]
    at = lambda p: (np.asarray(p) @ R.T) * size + [x, y]
    hi, lo, dk = (F(c) for c in INKS[ink])
    f = 0.86 + 0.2 * abs(face)
    pale = 0 if face > 0 else 0.16
    col = lambda c: (
        tuple(float(v) for v in np.minimum((c * (1 - pale) + F([96, 150, 196]) * pale) * f * light, 255)) + (255.0,)
    )
    ol = at(out)
    paint(im, at(stem), col(dk))
    if edge > 0:  # 细黑边：四个方向各错开一点画一遍，比描线省，粗细也均匀
        for dx, dy in ((edge, 0), (-edge, 0), (0, edge), (0, -edge)):
            paint(im, ol + [dx, dy], col(dk))
    for p, t in parts:
        paint(im, at(p), col(lo if t else hi))
    if size > 26:
        for a, b in veins:
            a, b = at(a), at(b)
            n = np.array([a[1] - b[1], b[0] - a[0]])
            n = n / max(np.hypot(*n), 1e-6) * max(0.55 * edge, 0.5)
            paint(im, np.array([a + n, b, a - n]), col(lo * 0.86))


def tile(poses, size, ink, k, light, blur=0.0, edge=1.0):
    """一片叶子的一小块图：poses 是这一帧里前后几个时刻的 (x, y, 投影, 朝向)。返回 (左上角, 预乘 BGRA float32)。"""
    q = 1 if blur < 5 else 2 if blur < 11 else 4
    X = np.array([p[:2] for p in poses])
    e = size * 1.12 + blur * 2.6 + 3
    x0, y0 = np.floor((X.min(0) - e) / q).astype(int) * q
    x1, y1 = np.ceil((X.max(0) + e) / q).astype(int) * q
    w, h = (x1 - x0) // q, (y1 - y0) // q
    acc = np.zeros((h, w, 4), F)
    for x, y, R, f in poses:
        im = np.zeros((h, w, 4), F)
        draw(im, (x - x0) / q, (y - y0) / q, size / q, R, f, ink, k, light, edge / q if q > 1 else edge)
        acc += im
    acc /= len(poses)
    if blur > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), blur / q)
    if q > 1:
        acc = cv2.resize(acc, (w * q, h * q), interpolation=cv2.INTER_LINEAR)
    return (x0, y0), acc


def over(c, at, t, gain=1.0):
    """贴到 c（float32 BGR，整幅或一块）上。返回这一片盖住了哪里。"""
    x, y = at
    h, w = t.shape[:2]
    H, W = c.shape[:2]
    a0, b0, a1, b1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if a1 <= a0 or b1 <= b0:
        return None
    v = t[b0 - y : b1 - y, a0 - x : a1 - x] * gain
    z = np.s_[b0:b1, a0:a1]
    c[z] = c[z] * (1 - v[..., 3:] / 255) + v[..., :3]
    return z, v[..., 3] / 255


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit(__doc__)
    c = np.full((760, 1500, 3), F([150, 140, 120]), F)
    r = np.random.default_rng(4)
    keys = list(INKS)
    for i in range(10):
        R, f = spin(
            *((0, 0, r.uniform(-1, 1)) if i < 5 else (r.uniform(-1.3, 1.3), r.uniform(-1.2, 1.2), r.uniform(-3, 3)))
        )
        over(c, *tile([(150 + (i % 5) * 290, 150 + (i // 5) * 230, R, f)], 104, keys[i % 5], i, 1.0, 0, 1.6))
    for i in range(5):
        R, f = spin(r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-3, 3))
        over(
            c,
            *tile(
                [(150 + i * 290 - j * 7, 620, R, f) for j in range(5)] if i < 2 else [(150 + i * 290, 620, R, f)],
                (60, 34, 90, 120, 120)[i],
                keys[i],
                i,
                1.0,
                (0, 0, 5, 12, 20)[i],
            ),
        )
    cv2.imencode(".png", np.clip(c, 0, 255).astype(np.uint8))[1].tofile(sys.argv[1])
