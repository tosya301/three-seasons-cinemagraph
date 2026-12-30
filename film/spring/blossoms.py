"""镜头前虚焦的樱花随风晃：一簇一簇像挂着一样荡，先后不同，风停了再晃两下才稳；树枝整根跟着弯；光斑跟着枝叶挪，一会儿亮一会儿灭。

幅度是秋天那片枫叶的六成（枫叶平时 16–43 像素，起风最远 100–280）。用的是花瓣的那阵风，右边先动，左边晚一点。

用法：Boughs(风).draw(画面, t)
"""

from film.spring.blossom_layers import *
from film.spring.trees import ode, power
import cv2, numpy as np

N = 840
T2 = 2 * np.pi
OX, OY = 80, 120


def wide(n):
    """整张渲出来的图（左右各多 80、上面多 120），晃动时边上不会空。"""
    p = cv2.imdecode(np.fromfile(str(ASSETS / f"spring/blossoms/{BLOSSOM[n]}.png"), np.uint8), -1).astype(F) / 257
    a = p[..., 3:] / 255
    p = G(np.dstack([p[..., :3] * a, p[..., 3]]), 3.0)
    return cv2.resize(p, (3040, 1040), interpolation=cv2.INTER_CUBIC).clip(0, 255) if p.shape[1] != 3040 else p


SWING = {
    "片": (1.5, 118), "左一": (6.0, 92), "左二": (8.4, 98), "左三": (9.0, 106), "左四": (8.6, 100), "左五": (9.6, 94),
    "右一": (12.4, 104), "右二": (7.0, 96), "右三": (4.6, 110)
}  # 风最大时歪几度、荡一个来回几帧


def swing(v, A, size, o):
    """把一层花歪过去。贴着画面右边的那几层只多画了 80 像素，画到头的地方照镜子再接 160，歪多了也不露边。"""
    if o["edge"]:
        v = cv2.copyMakeBorder(v, 0, 0, 0, 160, cv2.BORDER_REFLECT_101)
    return cv2.warpAffine(v, A.astype(F), size, flags=cv2.INTER_LINEAR)


class Boughs:
    def __init__(s, wind):
        s.w = np.asarray(wind)
        s.pw = power(wind)
        peak = s.w.max()
        l = ode(s.w / peak, T2 / 98, 0.34)
        s.top = np.abs(l).max()
        s.lean = l / s.top
        b = bare()[0]
        h = b.shape[0]
        w = np.zeros((TOP, W), F)
        w[:h] = b
        s.wood = sm(0.04, 0.96, G(w, 10)) * 0.84
        X, Y = np.meshgrid(np.arange(W, dtype=F), np.arange(TOP, dtype=F))
        s.X, s.Y = X, Y
        s.bw = s.reach(X, Y).astype(F)
        d = (X - SUN[0]) ** 2 + (Y - SUN[1]) ** 2
        s.glow = (0.44 * np.exp(-d / (2 * 150**2)) + 0.20 * np.exp(-d / (2 * 430**2)))[..., None] * F(
            [0.70, 0.89, 1.0]
        )
        s.it = []
        r = np.random.default_rng(4)
        for n in ("片",) + NAMES:
            t = wide(n)
            t = lift(t) if n == "片" else t
            ys, xs = np.where(t[..., 3] > 0.6)
            y0, y1, x0, x1 = (
                max(ys.min() - 6, 0),
                min(ys.max() + 7, 1040),
                max(xs.min() - 6, 0),
                min(xs.max() + 7, 3040),
            )
            top = t[y0 : y0 + max((y1 - y0) // 4, 8), :, 3].sum(0)
            cx = float((top * np.arange(3040)).sum() / top.sum()) - OX
            cy = float(y0 - OY) - 60
            s.it.append(
                dict(
                    n=n,
                    edge=x1 >= 3040,
                    v=t[y0:y1, x0:x1].copy(),
                    at=(x0 - OX, y0 - OY),
                    piv=(cx, cy),
                    mid=((x0 + x1) / 2 - OX, (y0 + y1) / 2 - OY),
                    ph=r.uniform(0, T2, 3),
                    late=int(r.integers(2, 12)),
                    k=0.30 if n == "片" else r.uniform(0.85, 1.2),
                )
            )
        for o in s.it:
            l = ode(s.w / peak, T2 / SWING[o["n"]][1], 0.25)
            o["lean"] = l / np.abs(l).max()

    def reach(s, X, Y):
        r = sm(1500, 1950, X)
        return (1 - r) * np.clip(Y / 330, 0, 1.3) ** 1.2 + r * np.clip(
            np.hypot(X - 2720, Y + 40) / 900, 0, 1.3
        ) ** 1.3 * np.clip(Y / 60, 0, 1)

    def look(s, v, t):
        return np.interp(np.asarray(t) % N, np.arange(N + 1), np.r_[v, v[0]])

    def shift(s, X, Y, t, bw):
        p = T2 * t / N
        x1 = X[0] if np.ndim(X) == 2 else X
        d = 4 + (W - x1) / W * 24
        f, g = s.look(s.lean, t - d).astype(F), 0.6 + 1.2 * np.clip(s.look(s.pw, t - d) - 0.24, 0, 1).astype(F)
        return bw * (-56 * f + 2.7 * np.sin(5 * p + X * 0.0035) + 1.4 * np.sin(11 * p + X * 0.008 + 1.0) * g), bw * (
            11 * f + 2.0 * np.sin(4 * p + X * 0.003 + 1.3) + 1.2 * np.sin(9 * p - X * 0.006 + 0.4) * g
        )

    def turn(s, o, t):
        """这一簇花歪多少（弧度，正的往左）。"""
        p = T2 * t / N
        d = 4 + (W - o["mid"][0]) / W * 24 + o["late"]
        f, g = float(s.look(o["lean"], t - d)), float(np.clip(s.look(s.pw, t - d) - 0.24, 0, 1))
        a, b, c = o["ph"]
        return np.radians(
            SWING[o["n"]][0] * f
            + o["k"]
            * (
                0.68 * np.sin(5 * p + a)
                + 0.38 * np.sin(8 * p + b) * (0.7 + 1.2 * g)
                + 0.24 * np.sin(14 * p + c) * (0.5 + 1.8 * g)
            )
        )

    def bokeh(s, i, t):
        """第 i 颗光斑在哪、亮几成。"""
        x, y = SPOTS[i][:2]
        p = T2 * t / N
        f = float(s.look(s.lean, t - 4 - (W - x) / W * 24))
        return (
            x - 36 * f + 4 * np.sin(5 * p + i * 1.3),
            y + 7 * f + 3 * np.sin(4 * p + i * 2.1),
            0.16 + 0.98 * float(sm(0.12, 0.82, 0.5 + 0.5 * np.sin((5, 7, 6, 8, 9)[i % 5] * p + i * 1.7))),
        )

    def sun(s, t):
        p = T2 * t / N
        return (
            1 + 0.09 * np.sin(6 * p + 0.5) + 0.07 * np.sin(10 * p + 2.0) + 0.16 * (float(s.look(s.pw, t - 6)) - 0.3)
        )  # 花枝一晃，漏过来的太阳忽明忽暗

    def cover(s, ts):
        """这几帧里每一处至少被花枝挡住多少（0–1）。"""
        c = None
        for t in ts:
            s.draw(np.zeros((TOP, W, 3), np.uint8), t)
            c = s.on.copy() if c is None else np.minimum(c, s.on)
        return c

    def draw(s, im, t):
        v = im[:TOP].astype(F)
        dx, dy = s.shift(s.X, s.Y, t, s.bw)
        w = cv2.remap(
            s.wood, (s.X - dx).astype(F), (s.Y - dy).astype(F), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )[..., None]
        v = v * (1 - w) + rgb(112, 80, 90) * w
        on = w.copy()
        T2 * t / N

        def put(o):
            mx = o["mid"][0]
            th = s.turn(o, t)
            X, Y = np.array(mx), np.array(np.clip(o["piv"][1] + 60, 0, 700))
            sx, sy = s.shift(X, Y, t, s.reach(X, Y))
            q = 0.5 if o["n"] == "片" else 1.0
            cs, sn = np.cos(th), np.sin(th)
            px, py = o["piv"]
            x0, y0 = o["at"]
            h, w_ = o["v"].shape[:2]
            m = 210
            X0, Y0, X1, Y1 = (
                max(int(x0) - m, 0),
                max(int(y0) - m, 0),
                min(int(x0) + w_ + m, W),
                min(int(y0) + h + m, TOP),
            )
            if X1 <= X0 or Y1 <= Y0:
                return
            A = np.array(
                [[cs, -sn, px + q * sx - cs * px + sn * py], [sn, cs, py + q * sy - sn * px - cs * py]]
            ) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
            A[:, 2] -= [X0, Y0]
            u = swing(o["v"], A, (X1 - X0, Y1 - Y0), o)
            z = np.s_[Y0:Y1, X0:X1]
            a_ = u[..., 3:] / 255
            v[z] = v[z] * (1 - a_) + u[..., :3]
            on[z] = on[z] + (1 - on[z]) * a_

        put(s.it[0])
        for i, (x, y, r, k, c) in enumerate(SPOTS):
            x, y, q = s.bokeh(i, t)
            y0, y1, x0, x1 = max(int(y - r - 6), 0), int(y + r + 7), max(int(x - r - 6), 0), min(int(x + r + 7), W)
            if y1 <= y0 or x1 <= x0:
                continue
            z = np.s_[y0:y1, x0:x1]
            e = np.hypot(s.X[z] - x, (s.Y[z] - y) * 1.05)
            a = (np.clip((r - e) / 5 + 0.5, 0, 1) * k * q * (0.84 + 0.16 * sm(r * 0.55, r, e)))[..., None]
            v[z] = v[z] * (1 - a) + c * a
        for o in s.it[1:]:
            put(o)
        s.on = on[..., 0]
        im[:TOP] = np.clip(np.rint(v + (255 - v) * np.clip(s.glow * s.sun(t), 0, 1) * on), 0, 255).astype(np.uint8)
        return im
