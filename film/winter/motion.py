"""冬夜的动作。头、眼睛、身体、围巾、裙摆都是重新排的，14 秒一圈，每条曲线首尾都接得上。

  0–3 秒       看着镜头，眨一次眼
  3–5.4 秒     眼睛跟着左边一片雪花慢慢往下，头晚一点跟过去；眨眼，回到镜头
  8.5–11.7 秒  抬头看落下来的雪，嘴角轻轻提起来；眨眼，回到镜头
看镜头的时候眼珠完全不动，转开和转回来都藏在眨眼里。风很轻，起两阵；外套是厚的，几乎不随风动，头发、围巾先后不同。坐标见 common/motion.py。
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from film.common.motion import *

N = 840
T2 = 2 * np.pi
k = np.arange(N)
KT = 2416 / 2048


def loop(*q):
    q = np.float64(q)
    t = np.r_[q[:, 0] - N, q[:, 0], q[:, 0] + N]
    return PchipInterpolator(t, np.r_[q[:, 1], q[:, 1], q[:, 1]])(k)


def soft(v, a):
    return np.real(np.fft.ifft(np.fft.fft(v) * np.exp(-0.5 * (T2 * np.fft.fftfreq(N) * a) ** 2)))


def late(v, d):
    return np.interp((k - d) % N, np.arange(N + 1), np.r_[v, v[0]])


def wave(n, ph=0.0):
    return np.sin(T2 * n * k / N + ph)


SHUT = [
    (0, 0), (1, 0.08), (2, 0.38), (3, 1), (8, 1), (9, 0.84), (10, 0.55), (11, 0.3), (12, 0.17), (13, 0.08), (14, 0)
]  # 眨一次眼，开合的快慢是原片量的
BLINKS = [58, 174, 322, 430, 504, 700]
LEFT_LOOK, LEFT_BACK, UP_LOOK, UP_JUMP, UP_BACK = 179, 327, 509, 592, 705


def tex(x, y):
    return x / 4 + 400, y / 4 + 480  # 贴图像素 → 原片像素


class Winter(Motion):
    def __init__(s):
        super().__init__()
        hump = lambda c, a, b: np.where(
            (d := (k - c + N / 2) % N - N / 2) < 0, np.exp(-0.5 * (d / a) ** 2), np.exp(-0.5 * (d / b) ** 2)
        )
        s.风 = soft(
            0.60 * hump(222, 42, 62)+ 0.48 * hump(612, 50, 72)+ 0.05 * wave(2, 1.0)+ 0.045 * wave(3, 2.2)+ 0.03 * wave(5, 0.4),
            5.0
        )
        f = s.风
        s.wind = f
        # 眼睛
        c = np.zeros(N)
        for b in BLINKS:
            c = np.maximum(c, np.interp((k - b) % N, *np.float64(SHUT + [(N, 0)]).T))
        s.eye = c
        g = np.zeros((N, 2))
        a = np.s_[LEFT_LOOK:LEFT_BACK]
        g[a, 0] = PchipInterpolator([179, 192, 236, 280, 327], [-4.3, -4.5, -5.7, -6.6, -6.9])(k[a])
        g[a, 1] = PchipInterpolator([179, 192, 236, 280, 327], [-6.2, -5.9, -3.7, -1.3, 0.5])(k[a])
        a = np.s_[UP_LOOK:UP_JUMP]
        g[a, 0] = PchipInterpolator([509, 525, 592], [0.8, 0.7, -1.0])(k[a])
        g[a, 1] = PchipInterpolator([509, 525, 592], [-8.4, -8.3, -6.9])(k[a])
        b = np.s_[UP_JUMP:UP_BACK]
        u = np.clip((k[b] - UP_JUMP) / 5, 0, 1)
        e = np.sin(np.pi / 2 * u) ** 1.6
        to = np.stack([np.interp(k[b], [597, 705], [2.6, 1.1]), np.interp(k[b], [597, 705], [-8.2, -6.2])], 1)
        g[b] = np.array([-1.0, -6.9]) + (to - np.array([-1.0, -6.9])) * e[:, None]
        s.gaze = g
        s.wide = np.where(
            (k >= LEFT_LOOK) & (k < LEFT_BACK),
            np.interp(k, [179, 230, 270], [0.45, 0.2, 0]),
            np.where((k >= UP_LOOK) & (k < UP_BACK), np.interp(k, [509, 520, 660, 705], [0.75, 1, 0.95, 0.8]), 0.0),
        )
        s.omouth = np.zeros(N)
        s.smile = smooth(0, 1, np.interp(k, [548, 584, 728, 766], [0, 1, 1, 0]))
        # 头：左右、上下（原片像素）、转角（度）、脸朝左右、朝上下
        breath = s.breath = soft((0.5 - 0.5 * np.cos(T2 * 4 * k / N - 0.55 * np.sin(T2 * 4 * k / N) + 0.6)), 4.0)
        s.head = np.stack(
            [loop((0, 0), (150, 0), (222, -1.3), (300, -1.9), (345, -1.6), (425, 0.1), (500, 0.3), (560, 0.9), (660, 1.15), (722, 0.6), (800, 0))- 0.7 * late(f, 5)+ 0.16 * wave(3, 0.5), loop((0, 0), (160, 0), (212, -0.7), (300, 0.75), (350, 0.5), (430, 0), (502, -0.1), (552, -1.8), (625, -2.2), (692, -2.0), (762, -0.3), (822, 0))- 0.34 * late(breath, 4), np.radians(loop((0, 0), (150, 0.1), (224, -1.0), (305, -2.0), (350, -1.5), (432, 0), (510, 0.2), (572, 1.2), (660, 1.6), (722, 0.9), (792, 0))- 0.7 * late(f, 7)+ 0.16 * wave(2, 1.9)), loop((0, 0), (165, 0), (224, -0.8), (312, -1.05), (362, -0.4), (425, 0), (520, 0), (582, 0.4), (680, 0.5), (742, 0.1), (802, 0)), loop((0, 0), (170, 0), (210, -0.9), (302, 0.5), (352, 0.35), (424, 0), (505, 0), (547, -1.5), (640, -1.7), (700, -1.4), (762, -0.1), (822, 0))],
            1
        )
        h = s.head[:, 0]
        da = soft(np.gradient(h), 3) * 9
        g = lambda a, d: late(f, d) * a
        s.ang = {
            "呆毛": -g(0.10, 3) - 0.05 * np.clip(da, -1, 1) + 0.02 * wave(5, 0.4) + 0.01 * wave(8, 1.0),
            "左羽": -g(0.12, 9) + 0.010 * wave(5, 1.0), "右羽": -g(0.12, 2) + 0.010 * wave(5, 2.4),
            "左枝": -g(0.17, 8) + 0.022 * wave(7, 0.2), "右枝": -g(0.17, 1) + 0.022 * wave(7, 1.7),
            "左垂": g(0.08, 10) + 0.024 * wave(6, 2.0), "右垂": g(0.08, 3) + 0.024 * wave(6, 0.9),
            "耳坠": g(0.18, 6) + 0.03 * wave(8, 0.3) - 0.05 * np.clip(late(da, 6), -1, 1)
        }
        s.body_maps()

    def body_maps(s):
        """身体各处动多少的权重图。"""
        X, Y = s.X, s.Y
        tx, ty = (X - 400) * 4, (Y - 480) * 4
        s.up = 1 - smooth(1100, 2300, ty)
        s.wide_ = (X - tex(1300, 0)[0]) / 170
        hem = np.interp(tx, [520, 820, 1090, 1240, 1620, 1800], [2090, 2110, 2230, 2255, 2195, 2180])
        d = ty - hem
        s.wskirt = smooth(0, 150, d)
        s.wleft = smooth(20, 260, 830 - tx) * smooth(2080, 2170, ty)
        s.wright = smooth(0, 170, tx - 1620) * smooth(2185, 2300, ty)
        s.wbag = (
            smooth(0, 170, (tx - 1650) - np.clip((2000 - ty) * 0.55, 0, 190))
            * smooth(1775, 1830, ty)
            * (1 - smooth(2150, 2200, ty))
        )
        s.tx, s.ty = tx, ty
        # 围巾尾：沿正中一条轴弯；流苏另外再各晃各的
        from film.common.strands import resample

        C, _ = resample(
            [(1345, 950), (1262, 1062), (1204, 1180), (1163, 1320), (1132, 1450), (1112, 1530), (1098, 1625)]
        )
        s.C = C
        P = np.stack([tx, ty], -1)
        d = ((P[:, :, None] - C) ** 2).sum(-1)
        w = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * 42.0**2))
        m = np.linspace(0, 1, len(C))
        s.um = ((w * m).sum(-1) / w.sum(-1)).astype(np.float32)
        s.m = m
        s.P = P

    def torso(s, t):
        f, b = late(s.风, 8)[t], s.breath[t]
        dx = (
            -(0.35 + 0.75 * s.up) * f * 1.15
            + 0.32 * s.up * np.sin(T2 * t / N + 0.3)
            + 0.14 * s.up * np.sin(T2 * 2 * t / N + 1.1)
            + s.wide_ * 0.13 * b * s.up
        )
        dy = -0.46 * b * (0.25 + 0.75 * s.up) + 0.05 * f
        D = np.stack([dx, dy], -1)
        g = max(late(s.风, 14)[t], 0)
        p = T2 * t / N
        w = s.wskirt
        a = 0.35 + 2.4 * g
        D[..., 0] += w * (-2.6 * g + a * 0.55 * np.sin(9 * p - s.ty * 0.012 + s.tx * 0.004))
        D[..., 1] += w * a * 0.35 * np.sin(9 * p + 1.2 - s.tx * 0.009)
        for q, sg, ph in ((s.wleft, 1, 0.0), (s.wright, 0.7, 1.7)):
            D[..., 0] += q * sg * (-3.4 * g + a * 0.6 * np.sin(8 * p + ph - s.tx * 0.010))
            D[..., 1] += q * sg * (-2.2 * g + a * 0.9 * np.sin(8 * p + ph + 0.9 - s.tx * 0.013))
        bag = 0.22 * np.sin(4 * p + 2.1) - 0.9 * late(s.风, 20)[t]
        D[..., 0] += s.wbag * bag
        D[..., 1] += s.wbag * 0.25 * bag
        return D.astype(np.float32)

    def scarf(s, t, body):
        """围巾尾在身体动作之上再弯多少：上头跟着脖子，越往下弯得越多、越晚。"""
        m = s.m
        fl = np.array([np.interp((t - 6 - 22 * u) % N, np.arange(N + 1), np.r_[s.风, s.风[0]]) for u in m])
        p = T2 * t / N
        gu = np.clip(fl, 0, 1)
        th = np.radians(
            6.2 * fl * smooth(0.05, 0.75, m)
            + (0.75 + 2.4 * gu) * smooth(0.1, 0.5, m) * m**0.7 * np.sin(7 * p - 3.1 * m + 0.4)
            + (0.3 + 1.5 * gu) * m * np.sin(12 * p - 5.4 * m + 2.0)
        )
        C = s.C
        d = np.diff(C, axis=0)
        a = (th[1:] + th[:-1]) / 2
        c, q = np.cos(a), np.sin(a)
        G = np.r_[C[:1], C[0] + np.cumsum(np.stack([d[:, 0] * c - d[:, 1] * q, d[:, 0] * q + d[:, 1] * c], 1), 0)]
        ip = lambda v: np.interp(s.um, m, v)
        a = ip(th)
        x, y = s.P[..., 0] - ip(C[:, 0]), s.P[..., 1] - ip(C[:, 1])
        c, q = np.cos(a), np.sin(a)
        D = np.stack([ip(G[:, 0]) + c * x - q * y, ip(G[:, 1]) + q * x + c * y], -1) - s.P
        w = smooth(1512, 1620, s.ty)
        g = 0.9 + 3.6 * max(gu[-1], 0)
        D[..., 0] += w * g * (np.sin(10 * p - s.tx * 0.05) + 0.5 * np.sin(17 * p + s.tx * 0.08 + 1.0))
        return body + (D / 4).astype(np.float32)

    def fields(s, t):
        b = s.torso(t)
        m = s.whole(b, t)
        mix = lambda a, c, w: a + (c - a) * w[..., None]
        o = {"右": mix(b, m, s.wr)}
        o["丝"] = o["中"] = o["右"]
        o["围巾"] = s.scarf(t, m)
        m = m.copy()
        for n, a, w in s.acc:
            th = s.ang[n][t]
            c, sn = np.cos(th) - 1, np.sin(th)
            x, y = s.X - a[0], s.Y - a[1]
            m[..., 0] += w * (c * x - sn * y)
            m[..., 1] += w * (sn * x + c * y)
        o["主体"] = m
        return o
