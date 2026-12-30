"""入冬这 8 秒（480 帧）里人物的动作：前半用秋天自己的第一阵大风，后半慢慢落到冬夜的动作上。

第 0 帧接秋天的第 0 帧（秋天首尾相接，第 840 帧就是第 0 帧），第 479 帧是冬夜的第 839 帧，再往后就是冬夜从头开始。
  0–110    看着镜头，眨一次眼
  132–137  风最大，闭上眼
  284–296  慢慢睁开，已经是冬夜；之后一直看镜头，第 398 帧再眨一次
看镜头的时候眼珠完全不动。头发是同一批发束，把「秋天 840 + 过渡 480 + 冬夜 840」排成一条长时间线来算，两头都接得上。
"""

import numpy as np, cv2

from film.common import strands as 发丝
from film.winter import night_light as 夜光
from film.common.motion import *
from film.winter.motion import Winter, late, soft, wave, SHUT
from film.common.strands import Strands, LEFT, N, NS, T2, resample
from film.common.locks import Locks, LOCKS, ORDER, split
from film.common.face import Face, TX0, TY0, TX1, TY1
from film.common.files import figure

T = 480
OFF = 360
F = np.float32
W2, H2 = (RX1 - RX0) * 2, (RY1 - RY0) * 2
HAIR = (*ORDER, "中", "丝")
FACE = np.s_[TY0:TY1, TX0:TX1]
CLOSE, OPEN, WINK = 132, 284, 398
tau = np.arange(T)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def eyes():
    np.zeros(T)
    k = tau
    own = np.interp(
        k, [38, 39, 40, 41, 46, 47, 48, 49, 50, 51, 52], [0, 0.08, 0.38, 1, 1, 0.84, 0.55, 0.3, 0.17, 0.08, 0]
    )
    hold = np.interp(
        k,
        [CLOSE, CLOSE + 2, CLOSE + 4, CLOSE + 5, OPEN, OPEN + 2, OPEN + 4, OPEN + 6, OPEN + 8, OPEN + 10, OPEN + 13],
        [0, 0.1, 0.45, 1, 1, 0.84, 0.55, 0.3, 0.17, 0.08, 0],
    )
    w = np.interp(k - WINK, *np.float64(SHUT).T, right=0)
    return np.maximum(np.maximum(own, hold), w)


def blend_wind(fa, fw):
    w = sm(236, 304, tau)
    return fa[:T] * (1 - w) + fw[OFF : OFF + T] * w


class Long(Strands):
    """左边的头发：和两支片子同一批发束、同一组随机数，只是时间线拉长。t 是长时间线上的帧（过渡的第 0 帧 = 840）。"""

    def __init__(h, A, W, fb):
        a, w = Strands(A), Strands(W)
        h.n = 2 * N + T
        h.t = np.arange(h.n)
        h.f = f = np.r_[a.f, fb, w.f]
        h.gust = np.clip(f, 0, 1)
        h.m, h.tone = a.m, a.tone
        h.items = []
        h.sw = (a.f, w.f)
        r = np.random.default_rng(7)
        for q, o in zip(LEFT, a.items):
            o = dict(o)
            w0, z = T2 * r.uniform(0.75, 1.05), r.uniform(0.5, 0.62)
            o["slow"] = h.lag(w0, z)
            r.uniform(-3, 3)
            o["wave"] = h.waves(r, q["ph"], o["thin"])
            [(r.uniform(0, T2), r.uniform(0.8, 1.25)) for _ in q.get("peel", ())]
            h.items.append(o)

    def lag(h, w0, z):
        """发梢像挂在弹簧上：风过去以后还会晃一下。两头换成各自片子里的值，接缝处才严丝合缝。"""
        g = lambda f: np.real(
            np.fft.ifft(
                np.fft.fft(f) * w0**2 / (w0**2 - (w := T2 * np.fft.fftfreq(len(f)) * 60) ** 2 + 2j * z * w0 * w)
            )
        )
        s = g(h.f)
        a, b = g(h.sw[0]), g(h.sw[1])
        s[:N] = a
        k = sm(392, 470, tau)
        s[N : N + T] = s[N : N + T] * (1 - k) + b[OFF:] * k
        s[N + T :] = b
        return s

    def waves(h, r, ph0, thin):
        out = []
        for n0, n1, amp, gu, kp in (
            (0.34, 0.35, 2.6, 2.2, 1.9),
            (0.62, 0.95, 4.6, 7.4, 5.2),
            (1.15, 1.3, 1.7 if thin else 0.7, 3.6 if thin else 1.5, 9.0),
        ):
            u = r.uniform(0.94, 1.06)
            e = r.uniform(-0.35, 0.35)
            ps, base = [], 0
            for g in (h.gust[:N], h.gust[N : N + T], h.gust[N + T :]):
                ph = np.cumsum(n0 * u + n1 * g) / 60
                tot = max(round(ph[-1]), 1)
                ps.append(base + ph * tot / ph[-1])
                base += tot
            out.append(
                (T2 * np.concatenate(ps) + ph0 * (1 if n1 < 1 else 1.4) + e, np.radians(amp + gu * h.gust), kp)
            )
        return out

    def at(h, v, t):
        return np.interp(t, h.t, v)

    def phase(h, ph, t):
        return np.interp(t, h.t, ph)


class LongLocks(Locks):
    """右边的头发，同样拉长。"""

    def __init__(h, M, wind):
        Locks.__init__(h, M, wind) if False else None
        h.w = wind
        X, Y = np.meshgrid(GX * 2 - 672, GY * 2 - 992)
        h.P = np.stack([X, Y], -1).astype(F)
        h.it = {}
        r = np.random.default_rng(21)
        m = np.linspace(0, 1, NS)
        for n, q in LOCKS.items():
            C, _ = resample(q["g"])
            o = dict(q)
            d = ((h.P[:, :, None] - C) ** 2).sum(-1)
            k = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * 20.0**2))
            o["u"] = ((k * m).sum(-1) / k.sum(-1)).astype(F)
            o["C"] = C
            w0, z = T2 * r.uniform(0.8, 1.05), r.uniform(0.5, 0.62)
            o["slow"] = wind.lag(w0, z)
            o["late"] = r.uniform(-2, 4)
            o["wave"] = wind.waves(r, q["ph"], False)
            h.it[n] = o


def bridge():
    """两套动作：A 给秋天的外套用，V 给冬天的外套用。头、眼睛、头饰完全相同，换衣服时才不会跳。"""
    A, W, V = Motion(), Winter(), Winter()
    fb = blend_wind(Strands(A).f, W.风)
    f = W.风.copy()
    f[OFF:] = fb
    V.风 = V.wind = f
    w = sm(236, 344, tau)[:, None]
    br = V.breath
    rest = np.stack(
        [
            -0.7 * late(f, 5) + 0.16 * wave(3, 0.5),
            -0.34 * late(br, 4),
            np.radians(-0.7 * late(f, 7) + 0.16 * wave(2, 1.9)),
            np.zeros(N),
            np.zeros(N),
        ],
        1,
    )
    H = V.head.copy()
    H[OFF:] = A.head[:T] * (1 - w) + rest[OFF:] * w
    V.head = H
    A.head = A.head.copy()
    A.head[:T] = H[OFF:]
    da = soft(np.gradient(H[:, 0]), 3) * 9
    g = lambda a, d: late(f, d) * a
    u = w[:, 0]
    an = {
        "呆毛": -g(0.10, 3) - 0.05 * np.clip(da, -1, 1) + 0.02 * wave(5, 0.4) + 0.01 * wave(8, 1.0),
        "左羽": -g(0.12, 9) + 0.010 * wave(5, 1.0), "右羽": -g(0.12, 2) + 0.010 * wave(5, 2.4),
        "左枝": -g(0.17, 8) + 0.022 * wave(7, 0.2), "右枝": -g(0.17, 1) + 0.022 * wave(7, 1.7),
        "左垂": g(0.08, 10) + 0.024 * wave(6, 2.0), "右垂": g(0.08, 3) + 0.024 * wave(6, 0.9),
        "耳坠": g(0.18, 6) + 0.03 * wave(8, 0.3) - 0.05 * np.clip(late(da, 6), -1, 1)
    }
    for n in an:
        v = A.ang[n].copy()
        v[:T] = v[:T] * (1 - u) + an[n][OFF:] * u
        A.ang[n] = v
        q = V.ang[n].copy()
        q[OFF:] = v[:T]
        V.ang[n] = q
    return A, W, V, fb


def tip(z):
    """鼻尖那颗白天的大白点：夜里跟着脸暖起来，不然换了光会变成一颗发蓝的点。直接改 z（脸那一块，BGR）。"""
    x, y = 夜光.NOSE[0] - TX0, 夜光.NOSE[1] - TY0
    sk = np.median(z[y - 26 : y - 18, x - 10 : x + 11].reshape(-1, 3), 0)
    q = z[y - 18 : y + 12, x - 18 : x + 19]
    r = sk[0] / sk[2]
    w = np.clip((q[..., 0] / np.maximum(q[..., 2], 1) - r) / (1 - r) * 1.15, 0, 1)[..., None]
    q[:] = q * (1 - w) + (sk * 0.3 + F([202, 216, 246]) * 0.7) * w


def box_of(a, pad):
    y, x = np.where(a > 0)
    q = x.min() / 4 + 400 - pad[0], y.min() / 4 + 480 - pad[2], x.max() / 4 + 400 + pad[1], y.max() / 4 + 480 + pad[3]
    return max(RX0, int(q[0])), max(RY0, int(q[1])), min(RX1, int(np.ceil(q[2]))), min(RY1, int(np.ceil(q[3])))


class Girl:
    """人物。每一层同时备着白天和夜里两份颜色；frame() 按当时的光混成一份，返回预乘透明度的 BGRA（人物区，2 倍图）。"""

    def __init__(s, q=4):
        s.q = q
        s.A, s.W, s.V, fb = bridge()
        s.eye = eyes()
        s.hair = Long(s.A, s.W, fb)
        s.locks = LongLocks(s.A, s.hair)
        s.F = Face()
        a = figure("秋")
        b = figure("冬深")
        r = split(a["右"])
        r["中"], r["丝"] = a["中"], a["丝"]
        t = {n: r[n] for n in HAIR}
        t["摆后"] = a["摆后"]
        t["秋身"] = 发丝.trim(a["主体"])
        t["衣摆"] = 发丝.shoulder(a["衣摆"])
        t["冬身"] = b["身"]
        t["围巾"] = b["围巾"]
        t["侧发"] = b["侧发"]
        g = {n: 夜光.gain(v, n in ("秋身", "冬身")) for n, v in t.items()}
        s.day = {n: v.copy() for n, v in t.items()}
        s.ngt = {n: 夜光.shade(v, g[n]) for n, v in t.items()}
        s.fg = {n: g[n][FACE].copy() for n in ("秋身", "冬身")}
        s.fa = {n: t[n][FACE][..., 3:].copy() for n in ("秋身", "冬身")}
        pad = {
            **{n: (36, 14, 14, 16) for n in HAIR},
            "秋身": (22, 12, 18, 14),
            "衣摆": (38, 8, 28, 12),
            "摆后": (38, 8, 28, 12),
            "冬身": (20, 12, 14, 12),
            "围巾": (34, 18, 12, 14),
            "侧发": (12, 12, 12, 12),
        }
        s.box = {n: box_of(v[..., 3], pad[n]) for n, v in t.items()}
        s.P0 = dict(发丝.PAL)
        s.P1 = 夜光.palette(s.P0)
        s.memo = {}

    def put(s, c, n, m, L):
        """把一层（白天、夜里各一份）叠到 c = [白天, 夜里] 上。"""
        q, b = s.q, s.box[n]
        z = np.s_[(b[1] - RY0) * 2 : (b[3] - RY0) * 2, (b[0] - RX0) * 2 : (b[2] - RX0) * 2]
        for i, tx in enumerate((s.day[n], s.ngt[n])):
            if (i == 0 and L >= 1) or (i == 1 and L <= 0):
                continue
            v = cv2.remap(
                tx, *m, cv2.INTER_LINEAR if q > 2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
            if q > 2:
                v = cv2.resize(v, None, fx=2 / q, fy=2 / q, interpolation=cv2.INTER_AREA)
            v = v.astype(F)
            v[..., :3] = np.minimum(v[..., :3], v[..., 3:])
            c[i][z] = c[i][z] * (1 - v[..., 3:] / 255) + v

    def face(s, n, k, red):
        """把这一帧的眼睛、嘴画进身体那一层。red：鼻头冻红多少。"""
        key = (n, round(k, 4), round(red, 3))
        if s.memo.get("key") == key:
            return
        v = s.F.draw(k, 0.0, 0.0, 0.0, 0.0, 0.0)
        on = s.fa[n] > 250 if n == "冬身" else np.ones_like(s.fa[n], bool)
        d = np.clip(np.rint(v), 0, 255).astype(np.uint8)
        z = 夜光.shade(np.dstack([v, np.full(d.shape[:2], 255, np.uint8)]), s.fg[n])[..., :3].astype(F)
        tip(z)
        z = z + (夜光.nose(z) - z) * red
        v.astype(F)
        s.day[n][FACE][..., :3] = np.where(on, d, s.day[n][FACE][..., :3])
        s.ngt[n][FACE][..., :3] = np.where(on, np.clip(np.rint(z), 0, 255).astype(np.uint8), s.ngt[n][FACE][..., :3])
        s.memo["key"] = key

    def frame(s, t, L, red, coat=None):
        """coat：每个像素换成冬天外套了没有（0–1，人物区大小；None = 还没开始换，1 = 全换了）。"""
        A, V = s.A, s.V
        fa = A.fields(t)
        fv = V.fields(OFF + t)
        lk = s.locks.fields(N + t)
        w = float(sm(250, 344, t))
        mix = lambda n: fa[n] * (1 - w) + fv[n] * w
        old = coat is None or not np.isscalar(coat)
        new = coat is not None
        mv = {n: mix("右") + lk[n] for n in ORDER}
        mv["丝"] = mix("丝") + lk["丝"]
        mv["中"] = mv["丝"] + (mv["主"] - mv["丝"]) * A.wm[..., None]
        if old:
            mv["秋身"], mv["衣摆"] = fa["主体"], fa["衣摆"]
        if new:
            mv["冬身"], mv["围巾"] = fv["主体"], fv["围巾"]
        inv = {n: invert(v) for n, v in mv.items()}
        if old:
            inv["摆后"] = inv["衣摆"]
        if new:
            inv["侧发"] = inv["冬身"]
        mp = {n: maps(v, *s.box[n], s.q, 400, 480, 4) for n, v in inv.items()}
        B = fa["主体"] * (1 - w) + fv["主体"] * w
        root = lambda x, y: (
            2
            * cv2.remap(
                B, F([[((672 + x) / 2 - GX[0]) / STEP]]), F([[((992 + y) / 2 - GY[0]) / STEP]]), cv2.INTER_LINEAR
            )[0, 0]
        )
        发丝.PAL = {
            n: tuple(float(v) for v in np.power(np.maximum(s.P0[n], 1), 1 - L) * np.power(np.maximum(s.P1[n], 1), L))
            for n in s.P0
        }
        lh = s.hair.draw(N + t, root)
        lh[..., :3] = np.minimum(lh[..., :3], lh[..., 3:])
        base = [np.zeros((H2, W2, 4), F), np.zeros((H2, W2, 4), F)]
        out = []
        e = float(s.eye[t])
        for n in HAIR:
            s.put(base, n, mp[n], L)

        def left(c):
            for v in c:
                v[:] = v * (1 - lh[..., 3:] / 255) + lh

        if old:
            c = [v.copy() for v in base] if new else base
            s.face("秋身", e, red)
            s.put(c, "摆后", mp["摆后"], L)
            left(c)
            s.put(c, "秋身", mp["秋身"], L)
            s.put(c, "衣摆", mp["衣摆"], L)
            out.append(s.lit(c, L))
        if new:
            c = base
            s.face("冬身", e, red)
            left(c)
            s.put(c, "冬身", mp["冬身"], L)
            s.put(c, "围巾", mp["围巾"], L)
            s.put(c, "侧发", mp["侧发"], L)
            out.append(s.lit(c, L))
        return out[0] if len(out) == 1 else out[0] + (out[1] - out[0]) * coat[..., None]

    def lit(s, c, L):
        if L <= 0:
            return c[0]
        if L >= 1:
            return c[1]
        a, b = np.maximum(c[0], 1e-3), np.maximum(c[1], 1e-3)
        v = np.exp(np.log(a) * (1 - L) + np.log(b) * L)
        v[..., 3] = c[0][..., 3]
        return v


if __name__ == "__main__":
    A, W, V, fb = bridge()
    k = range(0, T, 20)
    p = lambda n, v: print(f"{n:6s}", " ".join(f"{x:6.2f}" for x in v))
    p("帧", k)
    p("风", fb[::20])
    H = V.head[OFF:]
    [p(n, H[::20, i] * (57.3 if i == 2 else 1)) for i, n in enumerate(("左右", "上下", "转", "朝左右", "朝上下"))]
    [p(n, V.ang[n][OFF:][::20] * 57.3) for n in V.ang]

    d = np.array(
        [np.abs(A.fields(t)["主体"] - V.fields(OFF + t)["主体"]).max(-1)[60:, :].max() for t in range(190, 241, 10)]
    )
    p("身体两套差", d)
