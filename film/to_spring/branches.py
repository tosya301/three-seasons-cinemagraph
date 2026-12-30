"""镜头前虚焦的树枝：雪往枝条上缩、缩没了，枝条慢慢虚开，花苞从右到左鼓起来、打开，最后和春天那几枝一模一样。

冬天的枝和雪虚 4.2 像素，春天的枝和花虚 10 像素，木头是同一份。花打开的几档由 opening_blender.py 渲。
怎么晃：前一半照冬天，后一半照春天，中间慢慢换过去，风是同一条式子。
"""

import os
from pathlib import Path

import cv2, numba, numpy as np
from film.spring.blossoms import *  # Boughs、lift、sm、SPOTS、bare……
from film.to_spring.light import level, sunup, clock
from film.to_spring.wind import gust, puff, calm
from film.to_spring.snowy_branches import clean, extra, EL
from film.winter import bokeh as 灯斑
from film.common.files import BLOSSOM

T2 = 2 * np.pi
N = 840
H = 2168
STAGES = 13
TOPW = 664
FALL = [
    (112, 922, 238, 62, 40, 36), (127, 1826, 496, 82, 50, -38), (146, 2196, 222, 70, 46, -45),
    (158, 1952, 294, 54, 36, -8), (171, 2474, 164, 84, 40, -17)
]  # 整块滑下来的雪：第几帧松开、中心、长短半轴、斜多少度。都是枝上画着的那一块


def stage(path, n, box):
    """花开到某一档的那一层，和 spring/blossoms.py 读同一层的做法一样，裁成同一块。"""
    p = cv2.imdecode(np.fromfile(str(path / f"{BLOSSOM[n]}.png"), np.uint8), -1).astype(F) / 257
    a = p[..., 3:] / 255
    p = G(np.dstack([p[..., :3] * a, p[..., 3]]), 3.0)
    p = (
        cv2.resize(p, (3040, 1040), interpolation=cv2.INTER_CUBIC).clip(0, 255)
        if p.shape[1] != 3040
        else p.clip(0, 255)
    )
    p = lift(p) if n == "片" else p
    x0, y0, w, h = box
    return p[y0 : y0 + h, x0 : x0 + w]


@numba.njit(cache=True, fastmath=True)
def between(st, q, out):
    """st 是几档图，q 是每个像素开到第几档（0 = 还没有，1 = 第一档……）。"""
    n = st.shape[0]
    for y in range(q.shape[0]):
        for x in range(q.shape[1]):
            v = q[y, x]
            if v <= 0:
                for c in range(4):
                    out[y, x, c] = 0
                continue
            i = min(int(v), n)
            f = v - i
            for c in range(4):
                a = np.float32(st[i - 1, y, x, c]) if i > 0 else np.float32(0.0)
                b = np.float32(st[i, y, x, c]) if i < n else a
                out[y, x, c] = (a + (b - a) * f) * np.float32(1 / 256)


def order(wood, snow, ins):
    """雪从外往里化：离枝条多远（像素）。化到一半和枝条断开的小块，断开的时候就化掉，不悬在半空；冬天画里悬着的几团，前后错开。"""
    a = G(cv2.distanceTransform((wood < 0.45).astype(np.uint8), cv2.DIST_L2, 5), 4.0)
    rim = 26 * (1 - ins) ** 2
    tie = wood > 0.35
    done = np.zeros(wood.shape, bool)
    rng = np.random.default_rng(4)
    for e in range(106, 3, -3):
        on = (e - a - rim > 3) & (snow > 0.3) & ~done
        n, lb = cv2.connectedComponents((on | tie).astype(np.uint8))
        hold = np.zeros(n, bool)
        hold[np.unique(lb[tie])] = True
        cut = on & ~hold[lb]
        for i in np.unique(lb[cut]):
            k = cv2.dilate((cut & (lb == i)).astype(np.uint8), EL(7)) > 0
            k &= ~tie
            a[k] = np.maximum(a[k], (e if e < 100 else rng.uniform(34, 88)) - 4 - rim[k])
            done |= k
    return a.astype(F)


class Lump:
    """枝上的一块雪，松开以后往下掉。松开的那一刻和它在枝上的样子分毫不差，所以不会凭空冒出来一团；随即散成几团，各落各的，边落边变小、变圆，后面跟着碎粒。"""

    FALL = 0.46  # 落得多快（像素/帧²的一半）

    def __init__(s, tw, t0, x, y, a, b, deg):
        e = max(a, b) + 34
        X0, Y0, X1, Y1 = max(x - e, 0), max(y - e, 0), min(x + e, W), min(y + e, TOPW)
        z = s.z = np.s_[Y0:Y1, X0:X1]
        X, Y = np.meshgrid(np.arange(X0, X1, dtype=F), np.arange(Y0, Y1, dtype=F))
        c_, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        u, v = (X - x) * c_ + (Y - y) * s_, (Y - y) * c_ - (X - x) * s_
        d = np.hypot(u / a, v / b)
        s.w = np.zeros((TOPW, W), F)
        s.w[z] = sm(0, 1, (1 - d) * min(a, b) / 16 + 0.5)  # 从整条雪上断开的地方，边是虚的
        s.t0, s.at = t0, (X0, Y0)
        k = [tw.shift(X, Y, 360 + t, tw.bw[z]) for t in (t0 - 1, t0)]
        dx, dy = k[1]
        s.v = [float(np.mean(q - p)) for p, q in zip(*k)]
        r = lambda q: cv2.remap(
            q, (X - dx).astype(F), (Y - dy).astype(F), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        s.a = r(tw.ca) * tw.left(t0, r(tw.away), r(tw.ins), X) * r(s.w)
        s.night, s.day = r(tw.cc), r(tw.day)
        k = s.a[..., None] + 1e-6
        s.tone = [(q * k).sum((0, 1)) / k.sum() for q in (s.night, s.day)]
        g = np.random.default_rng(t0)
        ys, xs = np.nonzero(s.a > 0.55)
        P = np.stack([xs, ys], 1).astype(float)
        n = int(np.clip(s.a.sum() / 800, 5, 9))
        q = [P[g.integers(len(P))]]
        for _ in range(n - 1):
            d = np.min([np.hypot(*(P - o).T) for o in q], 0)
            q.append(P[np.argmax(d * g.uniform(0.55, 1, len(d)))])
        h, w = s.a.shape
        X, Y = np.meshgrid(np.arange(w, dtype=F), np.arange(h, dtype=F))
        D = np.stack(
            [
                np.hypot(X - o[0], Y - o[1])
                + cv2.resize(
                    g.normal(0, 8, (h // 16 + 2, w // 16 + 2)).astype(F), (w, h), interpolation=cv2.INTER_CUBIC
                )
                + g.uniform(-15, 15)
                for o in q
            ]
        )
        part = np.exp(-(D - D.min(0)) / 2.2)
        part /= part.sum(0)
        s.bit = []
        lo, hi = np.percentile(P[:, 0], [2, 98])
        way = g.choice([-1, 1])  # 大小不一；从一头先断，另一头跟着
        for o in part * s.a:
            m = float(o.sum())
            if m < 40:
                continue
            cx, cy = float((o * X).sum() / m), float((o * Y).sum() / m)
            k = np.clip((cx - lo) / max(hi - lo, 1), 0, 1)
            k = k if way > 0 else 1 - k
            an = np.sort((np.arange(8) + g.uniform(-0.36, 0.36, 8)) / 8 * 2 * np.pi)
            s.bit.append(
                dict(
                    a=o,
                    c=(cx, cy),
                    R=float(np.sqrt(m / np.pi)) * g.uniform(0.72, 0.98),
                    an=an,
                    e=g.uniform(0.66, 1.22, 8),
                    st=(g.uniform(0, np.pi), g.uniform(1.0, 1.42)),
                    vx=g.uniform(-0.8, 0.8),
                    g=g.uniform(0.86, 1.16),
                    late=7.5 * k + g.uniform(0, 2.5),
                    sp=g.uniform(-0.05, 0.05),
                    end=g.uniform(30, 48),
                )
            )
        first = min(o["late"] for o in s.bit)
        for o in s.bit:
            o["late"] -= first
        s.dust = [
            (
                o,
                g.uniform(-14, 14, 2),
                g.uniform(2.4, 6.4),
                g.uniform(3, 24),
                g.uniform(-0.8, 0.8),
                g.uniform(0.50, 0.76),
                g.uniform(24, 42),
            )
            for o in s.bit
            for _ in range(5)
        ]  # 从每一团上掉下来的碎粒，轻，落得慢，先没

    def draw(s, c, t, L, bg, on):
        """bg 是还没画雪的那张，on 是枝上剩的雪盖了多少：断开的两边加起来还是断开前那么多。"""
        u = t - s.t0
        if u < 0 or u > 76:
            return
        f = s.FALL
        g_w = float(gust(t))
        flat = np.exp(np.log(s.tone[0]) * (1 - L) + np.log(s.tone[1] * 0.35 + F([252, 248, 246]) * 0.65) * L)
        low = flat * F([0.93, 0.90, 0.88])
        h, w = s.a.shape
        pad = 40 + int(0.9 * u + g_w * 0.14 * u * u)
        H2, W2 = h + 2 * pad + int(f * u * u * 1.18), w + 2 * pad
        bx, by = s.at[0] + s.v[0] * u - pad, s.at[1] + s.v[1] * u - pad
        x0, y0 = int(np.floor(bx)), int(np.floor(by))
        fx, fy = pad + bx - x0, pad + by - y0
        H2 = min(H2, H - y0 + 60)
        A = np.zeros((H2, W2), F)
        C = np.zeros((H2, W2, 3), F)
        col = None  # 几团加在一起：刚松开时加起来就是整块

        def put(a, q, a0, b0, v):
            """一小块（透明度 a，颜色 q）加到纸上，左上角 (a0, b0)，v 是这一刻落得多快：快门开着的那一会儿糊一点。"""
            n = int(v * 0.22 / 2 + 1)
            if n > 1:
                a = np.pad(a, ((n, n), (0, 0)))
                q = np.pad(q, ((n, n), (0, 0), (0, 0)), mode="edge")
                k = (1, 2 * n - 1)
                m = cv2.blur(a, k)
                q = cv2.blur(q * a[..., None], k) / np.maximum(m, 1e-4)[..., None]
                a = m
                b0 -= n
            z0, z1, y1, x1 = max(-b0, 0), max(-a0, 0), min(b0 + a.shape[0], H2), min(a0 + a.shape[1], W2)
            if y1 <= max(b0, 0) or x1 <= max(a0, 0):
                return
            a = a[z0 : y1 - b0, z1 : x1 - a0]
            q = q[z0 : y1 - b0, z1 : x1 - a0]
            z = np.s_[max(b0, 0) : y1, max(a0, 0) : x1]
            A[z] += a
            C[z] += q * a[..., None]

        for o in s.bit:
            v = max(u - o["late"], 0)
            m = float(sm(1, 10, v))
            dx, dy = o["vx"] * v - 0.055 * g_w * v * v, f * o["g"] * v * v
            k = float(np.clip((o["end"] - v) / 22, 0, 1))
            sp = 2 * f * v
            if m < 1:
                if col is None:
                    col = np.exp(np.log(np.maximum(s.night, 1.5)) * (1 - L) + np.log(np.maximum(s.day, 1.5)) * L)
                ix, iy = int(np.floor(fx + dx)), int(np.floor(fy + dy))
                M = F([[1, 0, fx + dx - ix], [0, 1, fy + dy - iy]])
                put(
                    cv2.warpAffine(o["a"], M, (w + 1, h + 1), flags=cv2.INTER_LINEAR) * (1 - m),
                    cv2.warpAffine(col, M, (w + 1, h + 1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                    ix,
                    iy,
                    sp,
                )
            if m > 0 and k > 0:
                R = o["R"] * (0.36 + 0.64 * k**0.8)
                x, y = fx + o["c"][0] + dx, fy + o["c"][1] + dy
                e = int(R * 2 + 10)
                a0, b0 = int(x) - e, int(y) - e
                X, Y = (
                    np.arange(2 * e, dtype=F)[None] + a0 + 0.5 - x,
                    np.arange(2 * e, dtype=F)[:, None] + b0 + 0.5 - y,
                )
                w_, r_ = o["st"]
                w_ += o["sp"] * v
                cs, sn = np.cos(w_), np.sin(w_)
                p, q = (X * cs + Y * sn) / r_**0.5, (Y * cs - X * sn) * r_**0.5
                th = np.arctan2(q, p)
                rim = (
                    np.interp(
                        th.ravel() % (2 * np.pi),
                        np.r_[o["an"] - 2 * np.pi, o["an"], o["an"] + 2 * np.pi],
                        np.tile(o["e"], 3),
                    )
                    .reshape(th.shape)
                    .astype(F)
                )
                a = (1 - sm(0.58, 1.26, np.hypot(p, q) / (R * rim))) * m * min(1.0, k * 1.6)
                put(
                    a.astype(F),
                    (flat + (low - flat) * np.clip(0.3 + Y / R * 0.7, 0, 1)[..., None]).astype(F),
                    a0,
                    b0,
                    sp,
                )
        for o, (jx, jy), r, late, vx, g_, end in s.dust:
            v = u - o["late"]
            q = v - late
            if q <= 0 or q > end:
                continue
            y = fy + o["c"][1] + jy + f * o["g"] * late * late + 2 * f * late * q * 0.72 + f * g_ * q * q
            x = fx + o["c"][0] + jx + o["vx"] * late + vx * q - g_w * (0.055 * late * (late + 2 * q) + 0.13 * q * q)
            e = int(r * 3 + 6)
            a0, b0 = int(x) - e, int(y) - e
            a = (
                (
                    1
                    - sm(
                        r * 0.35,
                        r * 1.8,
                        np.hypot(
                            np.arange(2 * e, dtype=F)[None] + a0 + 0.5 - x,
                            np.arange(2 * e, dtype=F)[:, None] + b0 + 0.5 - y,
                        ),
                    )
                )
                * float(sm(0, 5, q) * (1 - sm(end - 16, end, q)))
                * 0.9
            )
            put(a.astype(F), np.broadcast_to(flat, (2 * e, 2 * e, 3)).astype(F), a0, b0, 2 * f * g_ * q)
        C /= np.maximum(A, 1e-4)[..., None]
        A = np.minimum(A, 1)
        z = np.s_[max(-y0, 0) : max(H2 - max(y0 + H2 - H, 0), 0), max(-x0, 0) : W2 - max(x0 + W2 - W, 0)]
        A, C = A[z], C[z]
        y0, x0 = max(y0, 0), max(x0, 0)
        y1, x1 = y0 + A.shape[0], x0 + A.shape[1]
        if y1 <= y0 or x1 <= x0:
            return
        g = c[y0:y1, x0:x1].copy()
        k = max(min(y1, TOPW) - y0, 0)
        near = 1 - float(sm(9, 16, u))  # 还没全断开时和枝上剩的雪拼在一起，离开以后就挡在前面
        if k and bg is not None and near > 0:
            g[:k] += (bg[y0 : y0 + k, x0:x1] - g[:k]) * near
            A[:k] = np.minimum(A[:k], 1 - on[y0 : y0 + k, x0:x1, 0] * near)
        c[y0:y1, x0:x1] += (C - g) * A[..., None]


class Twigs(Boughs):
    def __init__(s, spring, winter, w, stages):
        """spring、winter 两季的风（各 840 帧）；w 是冬天的底图（用它的 ba、bc、ba0、bc0、bw）；stages 放花开几档的目录。"""
        super().__init__(spring)
        s.ww = winter
        g = puff(np.arange(N))
        g = np.where(np.arange(N) < 400, g, 0)
        blow = lambda T_, z: (lambda v: v / np.abs(v).max())(ode(g, T2 / T_, z))
        s.blow = blow(98, 0.34)
        for o in s.it:
            o["blow"] = blow(SWING[o["n"]][1], 0.25)
        s.w0 = w
        wood, away, spot = bare()
        s.spot = spot
        full = np.zeros((TOP, W), F)
        full[:TOPW] = np.maximum(wood, extra(TOPW, W))
        s.ca, s.cc, s.ins, _ = clean(w.ba0, w.bc0, w.P[:TOPW].astype(F), full[:TOPW])
        s.away = order(full[:TOPW], s.ca, s.ins)  # 冬天多出来的几根细枝也留着，和别的枝一起越来越虚，花开时才让开
        s.steps = [full] + [G(full, v) for v in (3.2, 5.6, 7.9)]
        s.steps = [np.clip(v * (1 + 0.05 * i), 0, 1) for i, v in enumerate(s.steps)] + [s.wood.copy()]
        s.end = s.wood
        k = s.cc.max(2)
        r = lambda v, *q: np.stack(
            [np.interp(v, [p[0] for p in q], [p[1][c] for p in q]) for c in (2, 1, 0)], -1
        ).astype(F)
        s.day = r(
            k, (20, (96, 74, 86)), (52, (132, 116, 146)), (96, (186, 180, 212)), (150, (228, 220, 236)),
            (215, (255, 244, 238))
        )  # 冬天的雪枝在清晨的颜色
        for i, o in enumerate(s.it):
            h, w_ = o["v"].shape[:2]
            x0, y0 = int(o["at"][0] + OX), int(o["at"][1] + OY)
            q = Path(stages).parent / f"存/枝_{i}_{o['n']}.npy"
            new = max((Path(stages) / str(j) / f"{BLOSSOM[o['n']]}.png").stat().st_mtime for j in range(STAGES))
            if not q.exists() or q.stat().st_mtime < new:
                v = [stage(Path(stages) / str(j), o["n"], (x0, y0, w_, h)) for j in range(STAGES)] + [o["v"]]
                q.parent.mkdir(exist_ok=True)
                t_ = q.with_suffix(f".{os.getpid()}.npy")
                np.save(t_, np.stack([np.clip(np.rint(a * 256), 0, 65535).astype(np.uint16) for a in v]))
                t_.replace(q)
            o["st"] = np.load(q)
            o["buf"] = np.empty((h, w_, 4), F)
            X = np.arange(w_, dtype=F)[None] + o["at"][0]
            Y = np.arange(h, dtype=F)[:, None] + o["at"][1]
            rng = np.random.default_rng(60 + i)
            n = cv2.resize(
                rng.uniform(-1, 1, (max(h // 130, 2), max(w_ // 130, 2))).astype(F),
                (w_, h),
                interpolation=cv2.INTER_CUBIC,
            )
            o["t0"] = (
                176+ 58 * (1 - X / W)+ 0.012 * np.maximum(Y, 0)+ np.interp(Y, [330, 440, 552, 727, 900], [0, 6, 34, 50, 60]) * sm(2250, 2560, X)+ 7 * n
            ).astype(F)
            o["dur"] = 52.0  # 右边的先开
        s.lumps = [Lump(s, *q) for q in FALL]

    def left(s, t, away, ins, X=None):
        return (
            np.clip(
                (
                    np.interp(clock(t) + (0 if X is None else 20 * (X / W - 0.5)), [96, 196], [1.02, 0]).astype(F)
                    * 104
                    - away
                    - 26 * (1 - ins) ** 2
                )
                / 9,
                0,
                1,
            )
            if X is not None
            else np.clip(
                (float(np.interp(clock(t), [96, 196], [1.02, 0])) * 104 - away - 26 * (1 - ins) ** 2) / 9, 0, 1
            )
        )  # 从外往里、从边往中间缩，断口是圆的

    def shift(s, X, Y, t, bw):
        """t 是春天的帧（过渡第 t−360 帧）。"""
        a = super().shift(X, Y, t % N, bw)
        u = float(sm(196, 330, t - 360))
        if t - 360 >= 420:
            return a
        k = t - 360
        p = T2 * k / N
        f = float(np.interp((k - 4) % N, np.arange(N + 1), np.r_[s.ww, s.ww[0]]))
        b = (
            bw
            * (-15 * f + 2.0 * np.sin(5 * p + X * 0.0035) + 1.0 * np.sin(11 * p + X * 0.008 + 1.0) * (0.6 + 1.2 * f)),
            bw
            * (
                4.5 * f+ 1.5 * np.sin(4 * p + X * 0.003 + 1.3)+ 0.8 * np.sin(9 * p - X * 0.006 + 0.4) * (0.6 + 1.2 * f)
            ),
        )
        x1 = X[0] if np.ndim(X) == 2 else X
        d = 4 + (W - x1) / W * 24
        w = s.look(s.blow, np.maximum(k - d, 0)) * calm(k) * (0.50 + 0.38 * float(sm(150, 240, k)))
        st = (bw * (-56 * w), bw * (11 * w))
        return tuple(
            np.asarray(q * (1 - u) + v * u + z, F) if np.ndim(v) else q * (1 - u) + v * u + z
            for v, q, z in zip(a, b, st)
        )

    def turn(s, o, t):
        k = t - 360
        a = super().turn(o, t % N)
        return (
            a
            if k >= 420
            else a
            + np.radians(
                SWING[o["n"]][0]
                * 0.9
                * float(s.look(o["blow"], max(k - 4 - (W - o["mid"][0]) / W * 24 - o["late"], 0)))
                * float(calm(k))
            )
        )

    def paint(s, c, t):
        """画到背景 c（float32，整幅）上。t 是过渡的帧。"""
        n = TOPW
        q_ = clock(t)
        L = level(t, 0.55, 0.3)
        dx, dy = s.shift(s.X, s.Y, 360 + t, s.bw)
        m = (s.X - dx).astype(F), (s.Y - dy).astype(F)
        r = lambda v, k=TOP: cv2.remap(v, m[0][:k], m[1][:k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = float(np.interp(q_ - 10, [96, 196], [1.02, 0]))
        bright = F([44, 41, 38])
        wc = np.exp(np.log(bright) * (1 - L) + np.log(rgb(112, 80, 90)) * L)
        # 木头：从冬天那么虚，慢慢虚到春天那么虚
        u = float(np.interp(q_, [150, 268], [0, len(s.steps) - 1]))
        i = min(int(u), len(s.steps) - 2)
        wood = s.steps[i] * (1 - (u - i)) + s.steps[i + 1] * (u - i) if u < len(s.steps) - 1 else s.steps[-1]
        w = r(wood)[..., None]
        if q_ < 94:
            a = r(s.w0.ba, n)[..., None]
            old = c[:n] * (1 - a) + r(s.w0.bc, n) * a  # 还是冬天那一层
        lamps = lambda: (
            灯斑.draw(c, t, dx, dy, 灯斑.dawn(t, q_), L) if q_ < 160 else None
        )  # 冬天枝上的小灯，天亮前一颗颗暗掉
        if q_ < 28:
            c[:n] = old
            lamps()
            return c
        on = w.copy()
        c[:TOP] = c[:TOP] * (1 - w) + wc * w
        bg = a = None
        if e > 0:  # 剩下的雪
            a = r(s.ca, n) * s.left(t, r(s.away, n), r(s.ins, n), s.X[:n])
            bg = c[:n].copy() if t >= FALL[0][0] else None
            for o in s.lumps:
                a = a * (1 - r(o.w, n)) if t >= o.t0 else a
            a = a[..., None]
            col = np.exp(np.log(np.maximum(r(s.cc, n), 1.5)) * (1 - L) + np.log(np.maximum(r(s.day, n), 1.5)) * L)
            c[:n] = c[:n] * (1 - a) + col * a
            on[:n] = on[:n] * (1 - a)
        for o in s.lumps:
            o.draw(c, t, L, bg, a)
        if q_ < 94:
            c[:n] = old + (c[:n] - old) * float(
                sm(28, 94, q_)
            )  # 冬天那层换成木头、雪分开的两层。木头画得比底图粗、黑，换得太快看得出来
        lamps()
        if q_ < 172:
            return c
        T2 * (360 + t) / N
        v = c[:TOP]

        def put(o):
            q = (q_ - o["t0"]) / o["dur"] * (STAGES + 1)
            if q.max() <= 0:
                return
            if q.min() >= STAGES + 1:
                tex = o["v"]
            else:
                between(o["st"], np.minimum(q, STAGES + 1).astype(F), o["buf"])
                tex = o["buf"]
            th = s.turn(o, 360 + t)
            mx, my = o["mid"]
            X, Y = np.array(mx), np.array(np.clip(o["piv"][1] + 60, 0, 700))
            sx, sy = s.shift(X, Y, 360 + t, s.reach(X, Y))
            k = 0.5 if o["n"] == "片" else 1.0
            cs, sn = np.cos(th), np.sin(th)
            px, py = o["piv"]
            x0, y0 = o["at"]
            h, w_ = tex.shape[:2]
            e_ = 210
            X0, Y0, X1, Y1 = (
                max(int(x0) - e_, 0),
                max(int(y0) - e_, 0),
                min(int(x0) + w_ + e_, W),
                min(int(y0) + h + e_, TOP),
            )
            if X1 <= X0 or Y1 <= Y0:
                return
            A = np.array(
                [[cs, -sn, px + k * sx - cs * px + sn * py], [sn, cs, py + k * sy - sn * px - cs * py]]
            ) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
            A[:, 2] -= [X0, Y0]
            g = swing(tex, A, (X1 - X0, Y1 - Y0), o)
            z = np.s_[Y0:Y1, X0:X1]
            a_ = g[..., 3:] / 255
            lit = np.exp(np.log(F([0.46, 0.36, 0.27])) * (1 - L))
            v[z] = v[z] * (1 - a_) + g[..., :3] * lit
            on[z] = on[z] + (1 - on[z]) * a_

        put(s.it[0])
        for i, (x, y, q, k, col) in enumerate(SPOTS):
            up = float(sm(0, 26, q_ - (232 + 48 * ((i * 0.618) % 1) + 22 * (1 - x / W))))
            if up <= 0:
                continue
            x, y, b = s.bokeh(i, 360 + t)
            y0, y1, x0, x1 = max(int(y - q - 6), 0), int(y + q + 7), max(int(x - q - 6), 0), min(int(x + q + 7), W)
            if y1 <= y0 or x1 <= x0:
                continue
            z = np.s_[y0:y1, x0:x1]
            e_ = np.hypot(s.X[z] - x, (s.Y[z] - y) * 1.05)
            a = (np.clip((q - e_) / 5 + 0.5, 0, 1) * k * b * (0.84 + 0.16 * sm(q * 0.55, q, e_)))[..., None] * up
            v[z] = v[z] * (1 - a) + col * a
        for o in s.it[1:]:
            put(o)
        c[:TOP] = np.clip(v + (255 - v) * np.clip(s.glow * s.sun(360 + t), 0, 1) * on * sunup(t), 0, 255)
        return c
