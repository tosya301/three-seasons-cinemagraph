"""春天清晨的动作，840 帧一圈。坐标同 common/motion.py。

花瓣落到鼻尖，痒痒的，仰一点头停住，打个小喷嚏，头往下点一下；接着眯眼笑，头轻轻歪向一边，睁开眼看镜头，歪着头笑两秒多；再闭一下眼，笑和歪头一起慢慢收回，接回开头。

头是一整块，只平移和转动，脸一点都不变形。脖子的上沿跟着头，领口跟着身体。
头发、发饰、耳坠不和头同步：每一样都当成挂在头上的东西，由头的加速度带着动，所以晚几帧，停下来以后还会晃一两下。
看镜头时眼珠完全不动；往鼻尖看、再闭上，都藏在眨眼里。
"""

import cv2, numba, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from film.common.motion import GX, GY, STEP, smooth
from film.winter.motion import Winter, N, T2, k, soft, late, wave, SHUT
from film.common.strands import NS, s as SS, resample

F = np.float32
NOSE = 352  # 最后一片落到鼻尖的那一帧
TILT = 6.0
REST = 704  # 笑的时候头歪几度（正数是头顶往画面右边倒）；从第几帧开始收回
PIV = (720.0, 727.0)  # 头转动的支点：脖子根
BOW = {"左": (682.5, 703.3), "右": (788.7, 703.3)}  # 两边蝴蝶结的结（原片像素）


def cosine(q):
    """在几个停点之间来回：两头慢、中间快。"""
    q = np.float64(q)
    i = np.clip(np.searchsorted(q[:, 0], k, "right") - 1, 0, len(q) - 2)
    u = np.clip((k - q[i, 0]) / (q[i + 1, 0] - q[i, 0]), 0, 1)
    return q[i, 1] + (q[i + 1, 1] - q[i, 1]) * (1 - np.cos(np.pi * u)) / 2


def ease(*q):
    q = np.float64(q)
    return PchipInterpolator(q[:, 0], q[:, 1], extrapolate=False)(np.clip(k, q[0, 0], q[-1, 0]))


@numba.njit(cache=True)
def pend(acc, w, z, sub=8):
    """挂在头上的小东西：acc 是带它动的加速度（每帧²），w 自己晃的快慢（弧度每帧），z 阻尼。走两圈，第二圈首尾接得上。"""
    n = len(acc)
    o = np.zeros(n)
    a = v = 0.0
    h = 1 / sub
    for p in range(2 * n):
        i = p % n
        j = (i + 1) % n
        for q in range(sub):
            u = q * h
            f = acc[i] * (1 - u) + acc[j] * u
            v += h * (-w * w * a - 2 * z * w * v - f)
            a += h * v
        o[j] = a
    return o


@numba.njit(cache=True)
def follow(v, w, z, sub=8):
    """跟着 v 走，有一点惯性：起步慢，到了稍稍过头一点再回来。走两圈，首尾接得上。"""
    n = len(v)
    o = np.zeros(n)
    a = v[0]
    u = 0.0
    h = 1 / sub
    for p in range(2 * n):
        i = p % n
        j = (i + 1) % n
        for q in range(sub):
            f = v[i] * (1 - q * h) + v[j] * q * h
            u += h * (w * w * (f - a) - 2 * z * w * u)
            a += h * u
        o[j] = a
    return o


@numba.njit(cache=True)
def rope(d, L, c0, gam, kk, nu, taper, sub=12, n=NS):
    """一缕头发当成一根软绳：根部横着动 d（像素，每帧一个数），波往梢部传，越到梢越软、甩得越开。返回每帧每一段横着偏多少。"""
    T = len(d)
    y = np.zeros(n)
    v = np.zeros(n)
    o = np.zeros((T, n), np.float32)
    h = 1 / sub
    dx = L / (n - 1)
    c2 = np.array([c0 * c0 * (1 - taper * (i + 0.5) / (n - 1)) for i in range(n)])
    a = np.zeros(n)
    for p in range(2 * T):
        i = p % T
        j = (i + 1) % T
        for q in range(sub):
            u = (q + 1) * h
            y[0] = d[i] * (1 - u) + d[j] * u
            for m in range(1, n):
                l = c2[m - 1] * (y[m] - y[m - 1])
                r = c2[m] * (y[m + 1] - y[m]) if m < n - 1 else 0.0
                lv = v[m] - v[m - 1]
                rv = v[m + 1] - v[m] if m < n - 1 else 0.0
                a[m] = (r - l) / (dx * dx) - gam * v[m] - kk * y[m] + nu * (rv - lv) / (dx * dx)
            for m in range(1, n):
                v[m] += h * a[m]
                y[m] += h * v[m]
        o[j] = y
    return o


def whip(P, D, gain=1.0, c0=25.0, gam=0.07, kk=0.010, nu=30.0, taper=0.8, lim=0.44):
    """P 是一缕的中心线（人物区像素），D[帧, 2] 是根部被带着走了多少。返回每帧每一段多转的弧度：沿着这缕抹匀，不在一处打折，最多 lim。"""
    d = np.diff(P, axis=0)
    L = float(np.hypot(*d.T).sum())
    t = P[4] - P[0]
    t = t / np.hypot(*t)
    n = np.array([-t[1], t[0]])
    y = rope((D @ n).astype(np.float64), L, c0, gam, kk, nu, taper)
    g = gaussian_filter1d(gain * np.gradient(y, L / (NS - 1), axis=1), 5.0, axis=1, mode="nearest")
    return (lim * np.tanh(g / lim)).astype(F)


class Spring(Winter):
    def __init__(s):
        super().__init__()
        hump = lambda c, a, b: np.where(
            (d := (k - c + N / 2) % N - N / 2) < 0, np.exp(-0.5 * (d / a) ** 2), np.exp(-0.5 * (d / b) ** 2)
        )
        s.风 = soft(
            0.66 * hump(284, 56, 50)+ 0.30 * hump(774, 36, 40)+ 0.045 * wave(2, 0.4)+ 0.04 * wave(3, 1.7)+ 0.03 * wave(5, 2.6),
            5.0
        )
        s.wind = f = s.风
        o = NOSE
        # 眼睛
        c = np.zeros(N)
        for b in (58, 176, 286, o + 3):
            c = np.maximum(c, np.interp((k - b) % N, *np.float64(SHUT + [(N, 0)]).T))
        shut = o + 40
        rest = s.rest = REST
        c = np.where(
            k >= shut,
            np.interp(
                k,
                [shut, shut + 1, shut + 2, shut + 3, shut + 4] + [rest + v for v in (12, 13, 14, 15, 16, 17, 19)],
                [0, 0.30, 0.70, 1, 1, 1, 0.84, 0.55, 0.3, 0.17, 0.08, 0],
            ),
            c,
        )
        s.eye = c
        s.g2 = np.zeros((N, 2, 2))
        on = (k >= o + 9) & (k < shut + 8)
        s.g2[on] = [[3.3, 4.3], [-4.0, 4.3]]  # 两只眼睛各往鼻尖看；闭上以后就回到看镜头，再睁开时已经在看镜头
        s.gaze = np.zeros((N, 2))
        s.wide = np.zeros(N)
        # 时间点
        go = o + 44
        s.go = go
        end = go + 44
        laugh = end + 22
        s.laugh = laugh
        op = laugh + 56
        s.op = op
        # 笑：眼睛弯起来 → 睁开 → 中间笑着眨一下 → 收的时候慢慢闭一下，线弯回去，睁开就是平常的眼睛
        done = [(rest + 3, 1), (rest + 11, 0)]
        s.arc = ease(
            (go + 26, 0), (go + 29, 0.55), (go + 34, 0.5), (go + 46, 0), (laugh, 0), (laugh + 8, 1), *done
        )
        s.wink = w = op + 100
        s.lid = ease((op, 0), (op + 9, 1), (rest, 1), (rest + 4, 0)) * (
            1 - np.interp((k - w) % N, *np.float64(SHUT + [(N, 0)]).T)
        )
        s.lips = ease((laugh - 2, 0), (laugh + 16, 1), (rest - 10, 1), (rest + 46, 0))
        s.red = ease((laugh - 2, 0), (laugh + 24, 1), (rest - 6, 1), (rest + 84, 0))
        s.omouth = np.zeros(N)
        s.smile = np.zeros(N)
        breath = s.breath = soft((0.5 - 0.5 * np.cos(T2 * 4 * k / N - 0.55 * np.sin(T2 * 4 * k / N) + 0.6)), 4.0)
        # 头：左右、上下（原片像素）、转角（度）。先是平时的小动，再加上这一下
        x = -0.6 * late(f, 5) + 0.15 * wave(3, 0.5)
        y = -0.32 * late(breath, 4)
        a = -0.7 * late(f, 7) + 0.16 * wave(2, 1.9)
        nod = ease((o + 8, 0), (o + 24, 1), (go - 8, 1), (go + 6, 0))
        y = y + 0.9 * nod
        s.omouth = ease(
            (go - 2, 0), (go + 8, 0.5), (go + 20, 0.72), (go + 26, 0.78), (go + 28, 0.30), (go + 30, 0)
        )
        b = go + 26
        a = a + ease(
            (go - 6, 0), (go + 18, -1.5), (b, -1.7), (b + 4, 2.2), (b + 10, 1.3), (b + 20, 0.3), (b + 34, 0)
        )
        x = x + ease((go - 6, 0), (go + 18, 0.6), (b, 0.7), (b + 4, -1.2), (b + 12, -0.5), (b + 30, 0))
        y = y + ease(
            (go - 6, 0),
            (go + 16, -2.6),
            (b, -3.1),
            (b + 4, 7.6),
            (b + 8, 6.4),
            (b + 16, 2.4),
            (b + 26, 0.8),
            (b + 40, 0),
        )
        s.hunch = ease((b, 0), (b + 4, 1), (b + 12, 0.5), (b + 30, 0))
        s.b = b
        # 歪头：先笑，头晚一点才歪过去；收的时候慢
        g = s.tilt = follow(ease((laugh + 3, 0), (laugh + 17, 1), (rest - 8, 1), (rest + 52, 0)), T2 * 1.5 / 60, 0.68)
        a = a + TILT * g
        y = y - 0.5 * g
        x = x + 0.4 * g
        s.head = np.stack([x, y, np.radians(a), np.zeros(N), np.zeros(N)], 1)
        # 挂在头上的小东西
        th = s.head[:, 2]
        acc = lambda v: np.roll(v, -1) - 2 * v + np.roll(v, 1)
        at, ax, ay = acc(th), acc(s.head[:, 0]), acc(s.head[:, 1])
        hz = lambda v: T2 * v / 60
        g = lambda q, d: late(f, d) * q
        P = lambda v, z, g_: pend(at * g_, hz(v), z)
        s.ang = {
            "呆毛": -g(0.10, 3)+ 0.02 * wave(5, 0.4)+ 0.01 * wave(8, 1.0)+ P(3.6, 0.16, 1.25)+ pend((-ay) * 0.010, hz(3.6), 0.16),
            "左羽": -g(0.12, 9) + 0.010 * wave(5, 1.0) + P(6.5, 0.22, 0.55),
            "右羽": -g(0.12, 2) + 0.010 * wave(5, 2.4) + P(7.1, 0.22, 0.55),
            "左枝": -g(0.17, 8) + 0.022 * wave(7, 0.2) + P(4.4, 0.16, 1.1),
            "右枝": -g(0.17, 1) + 0.022 * wave(7, 1.7) + P(4.9, 0.16, 1.1),
            "左垂": g(0.08, 10) + 0.024 * wave(6, 2.0) + P(3.6, 0.15, 1.0) + pend(ax * 0.02, hz(3.6), 0.15),
            "右垂": g(0.08, 3) + 0.024 * wave(6, 0.9) + P(3.9, 0.15, 1.0) + pend(ax * 0.02, hz(3.9), 0.15),
            "耳坠": g(0.18, 6) + 0.03 * wave(8, 0.3) + P(3.0, 0.13, 0.9) + pend(ax * 0.035, hz(3.0), 0.13)
        }
        for n in s.ang:
            s.ang[n] = np.clip(s.ang[n], -0.42, 0.42)
        s.setup()

    def body_maps(s):
        super().body_maps()
        tx, ty = s.tx, s.ty
        # 开衫和裙子：开衫下摆、裙角、袖子的位置和外套不同（贴图像素）
        hem = np.interp(tx, [790, 840, 1000, 1180, 1290, 1480, 1700], [2085, 2130, 2170, 2160, 2110, 2250, 2160])
        s.wskirt = smooth(20, 260, ty - hem) * smooth(560, 800, tx) * (1 - smooth(1640, 1790, tx))
        s.wleft = smooth(10, 240, 850 - tx) * smooth(2110, 2200, ty)
        s.wright = smooth(0, 150, tx - 1600) * smooth(2190, 2300, ty)
        s.wneck = (
            (1 - smooth(872, 985, ty)) * smooth(1160, 1254, tx) * (1 - smooth(1400, 1480, tx))
        )  # 脖子：下巴底下跟着头，往下到领口就跟着身体；左右放得宽，脖子的线不会被拉粗或压没

    # ── 头
    def pose(s, t):
        x, y, th = s.head[t][:3]
        return x, y, np.cos(th), np.sin(th), th

    def rigid(s, t, X, Y):
        x, y, c, sn, _ = s.pose(t)
        u, v = X - PIV[0], Y - PIV[1]
        return PIV[0] + x + c * u - sn * v, PIV[1] + y + sn * u + c * v

    def headmap(s, t):
        """头那一层：先是发饰自己的小摆动，再整块平移、转动。"""
        X, Y = s.X.copy(), s.Y.copy()
        for n, a, w in s.acc:
            q = s.ang[n][t]
            c, sn = np.cos(q) - 1, np.sin(q)
            x, y = s.X - a[0], s.Y - a[1]
            X += w * (c * x - sn * y)
            Y += w * (sn * x + c * y)
        X, Y = s.rigid(t, X, Y)
        return np.stack([X - s.X, Y - s.Y], -1).astype(F)

    def on_head(s, t, x, y, part=None):
        """头上一点（成片像素）第 t 帧在哪、转了多少。part 是挂在哪件发饰上。"""
        X, Y, r = x / 2, y / 2, 0.0
        if part:
            for n, a, w in s.acc:
                if n == part:
                    i, j = (Y - GY[0]) / STEP, (X - GX[0]) / STEP
                    w0 = (
                        float(w[int(np.clip(round(i), 0, w.shape[0] - 1)), int(np.clip(round(j), 0, w.shape[1] - 1))])
                        or 1.0
                    )
                    q = s.ang[n][t]
                    c, sn = np.cos(q) - 1, np.sin(q)
                    u, v = X - a[0], Y - a[1]
                    X, Y, r = X + w0 * (c * u - sn * v), Y + w0 * (sn * u + c * v), q * w0
        X, Y = s.rigid(t, X, Y)
        return 2 * X, 2 * Y, r + s.head[t][2]

    # ── 身体
    def body(s, t):
        b = s.torso(t).astype(np.float64)
        h = s.hunch[t]
        b[..., 1] += 1.3 * h * s.up
        b[..., 1] -= 0.9 * s.tilt[t] * s.up
        H = np.stack(s.rigid(t, s.X, s.Y), -1) - np.stack([s.X, s.Y], -1)
        return (b + (H - b) * s.wneck[..., None]).astype(F)

    def at_grid(s, D, x, y):
        return cv2.remap(D.astype(F), F([[(x - GX[0]) / STEP]]), F([[(y - GY[0]) / STEP]]), cv2.INTER_LINEAR)[0, 0]

    # ── 头发
    def setup(s):
        """每一缕根部被头带着走多少（人物区像素），先算好整圈。"""
        bow = {n: np.stack([np.array(s.rigid(t, *BOW[n])) - BOW[n] for t in range(N)]) * 2 for n in BOW}
        s.bow = bow
        q = 0.74
        s.axR, _ = resample(
            [(902, 418), (936, 452), (985, 500), (1012, 547), (1040, 598), (1062, 645), (1076, 690), (1078, 735), (1066, 780), (1034, 828)]
        )
        s.phR = whip(s.axR, s.bow["右"], 2.9 * q, lim=0.52)
        s.uR = s.along(s.axR)
        s.axS, _ = resample(
            [(835, 412), (824.5, 433), (815.5, 458), (805.5, 488), (792, 518), (780, 542), (759, 581), (748, 603), (747, 631)]
        )
        T = lambda x, y: ((x * 2 - 256) / 4 + 400, (y * 2 + 64) / 4 + 480)
        r0 = np.stack([np.array(s.rigid(t, *T(*s.axS[0]))) - T(*s.axS[0]) for t in range(N)]) * 2
        s.rtS = r0
        s.phS = whip(s.axS, r0, 2.0 * q, c0=25.0, lim=0.40)
        s.uS = s.along(s.axS)

    def along(s, C):
        """每个网格点挨着这条线的哪一段（0–1）。"""
        X, Y = np.meshgrid(GX * 2 - 672, GY * 2 - 992)
        P = np.stack([X, Y], -1)
        d = ((P[:, :, None] - C) ** 2).sum(-1)
        w = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * 20.0**2))
        return ((w * SS).sum(-1) / w.sum(-1)).astype(F)

    def chain(s, C, ph, root, th0, X, u, hold=0.22):
        """沿 C 这条线弯：根部先照头的角度走，往下越来越由甩动决定。X 是人物区像素的位置（可以已经被风弯过）。"""
        w = 1 - smooth(0, hold, SS)
        th = ph * (1 - w) + th0 * w
        d = np.diff(C, axis=0)
        a = (th[1:] + th[:-1]) / 2
        c, sn = np.cos(a), np.sin(a)
        G = np.r_[
            C[:1] + root,
            C[0] + root + np.cumsum(np.stack([d[:, 0] * c - d[:, 1] * sn, d[:, 0] * sn + d[:, 1] * c], 1), 0),
        ]
        ip = lambda v: np.interp(u, SS, v)
        a = ip(th)
        x, y = X[..., 0] - ip(C[:, 0]), X[..., 1] - ip(C[:, 1])
        c, sn = np.cos(a), np.sin(a)
        return np.stack([ip(G[:, 0]) + c * x - sn * y, ip(G[:, 1]) + sn * x + c * y], -1)


from film.common.strands import Strands, sm


class Tail(Strands):
    """左边现画的长头发，根部跟着左边蝴蝶结走，再把那一下往梢部传。"""

    def __init__(h, M):
        super().__init__(M)
        h.M = M
        b = BOW["左"][0] * 2 - 672, BOW["左"][1] * 2 - 992
        for o in h.items:
            r = o["root"]
            up = r[1] < b[1] - 20
            d = float(np.hypot(r[0] - b[0], r[1] - b[1]))
            w = 1.0 if up else float(np.clip(1.06 - d / 210, 0.30, 1))
            x, y = (r[0] + 672) / 2, (r[1] + 992) / 2
            D = np.stack([np.array(M.rigid(t, x, y)) - (x, y) for t in range(N)]) * 2 if up else M.bow["左"]
            D = np.stack([late(D[:, i], 0 if up else d / 26) for i in (0, 1)], 1) * w
            o["D"], o["loose"] = D, 1 - w
            P = np.r_[r[None], r + np.cumsum(np.stack([np.cos(o["th"]), np.sin(o["th"])], 1) * o["seg"], 0)]
            o["whip"] = whip(
                P,
                D,
                (3.3 if not o["thin"] else 3.8) * 0.74,
                c0=27.0 if not o["thin"] else 22.0,
                lim=0.60,
            )

    def curve(h, o, t, D):
        m = h.m
        lag = 3 + 13 * m + o["late"]
        q = m**0.8
        f = h.at(h.f, t + 7 - lag) * (1 - q) + h.at(o["slow"], t + 13 - lag * 0.6) * q
        to = np.radians(o["to"] + (0 if o["thin"] else 12 * np.sin(5.3 * m + o["ph"])))
        k0, k1 = o.get("k", (0.12, 0.64))
        w = k0 + (k1 - k0) * sm(0, 0.75, m)
        dn = np.radians(96)
        df = to - o["th"]
        th = o["th"] + np.where(f > 0, w * f * np.clip(df, -1.2, 1.2), -w * f * 0.5 * np.clip(dn - o["th"], -1, 1))
        amp = 1.35 if o["thin"] else 1
        for ph, a, kp in o["wave"]:
            th = th + amp * h.at(a, t) * m**0.85 * np.sin(h.phase(ph, t) - kp * m)
        g = o["whip"][t % N]
        th = th + (g[1:] + g[:-1]) / 2
        r = o["root"] + D(*o["root"]) * o["loose"] + o["D"][t % N]
        return np.r_[r[None], r + np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * o["seg"], 0)]
