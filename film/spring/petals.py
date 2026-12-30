"""所有会动的花瓣。

  落到她身上的九片：各有各的落点和到的时间；落下来、停住、跟着头走，最后被抖飞。路线都绕开眼睛，鼻尖那片从两眼中间下来。笑的时候又有一片落到头顶，最后那阵小风把它吹走。
  每片的路都从画面外算到画面外，第 0 帧以前的部分接在上一圈的末尾，所以首尾接得上。
  飘着的：远、中、近三层，往左下飘，14 秒一圈接得上；起风那一阵另有一批被吹过来。她脸前面不飘，近处那几片大的绕开她整个人。
坐标是成片像素（2880×2168），花瓣的形状在 petal_shape.py。
"""

import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
from film.spring.petal_shape import petal, place, draw, BASE, SHADE, INK

F = np.float32
W, H, N = 2880, 2168, 840
T2 = 2 * np.pi
A, Z = -640, N + 520  # 每片的路从第 A 帧算到第 Z 帧


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


soft = lambda t, a: np.sqrt(t * t + a * a) - a  # 快到的时候慢下来
# 落点 at、转角、翻不翻、侧过来多少、大小、挂在哪、第几帧到；从哪边来 v（每帧左右、上下）、左右晃多少、翻得多快
SEATS = [
    dict(n="左肩", at=(1318, 1538), a=62, f=1, q=0.86, z=1.05, on="身", t=70, sp=0.050, pace=4.0, way=[(1318, 1538), (1352, 1524), (1420, 1490), (1520, 1446), (1640, 1392), (1770, 1306), (1900, 1180), (2030, 1010), (2160, 800), (2290, 560), (2420, 300), (2540, 60), (2620, -100)], sw=14),
    dict(n="呆毛", at=(1445, 1055), a=104, f=1, q=0.82, z=0.92, on="呆毛", t=150, v=(3.6, 3.3), sw=22, sp=0.045),
    dict(n="头顶左", at=(1413, 1180), a=128, f=1, q=0.92, z=1.0, on="头", t=206, v=(3.9, 3.6), sw=24, sp=0.055),
    dict(n="头顶右", at=(1503, 1172), a=-118, f=-1, q=0.95, z=1.0, on="头", t=232, v=(4.4, 3.5), sw=20, sp=0.048),
    dict(n="刘海", at=(1452, 1212), a=38, f=1, q=0.90, z=0.95, on="头", t=262, v=(3.7, 4.0), sw=26, sp=0.058),
    dict(n="右肩", at=(1609, 1514), a=-48, f=1, q=0.90, z=1.05, on="身", t=284, v=(3.4, 4.1), sw=28, sp=0.050),
    dict(n="左鬓", at=(1340, 1322), a=-24, f=1, q=0.88, z=0.95, on="头", t=306, v=(0.5, 4.0), sw=20, sp=0.052),
    dict(n="右鬓", at=(1592, 1300), a=160, f=-1, q=0.88, z=0.95, on="头", t=328, v=(3.9, 3.8), sw=22, sp=0.050),
    dict(n="鼻尖", at=(1430, 1339), a=100, f=1, q=0.95, z=0.80, on="头", t=352, sp=0.060, way=[(1430, 1339), (1432, 1322), (1437, 1292), (1450, 1250), (1480, 1186), (1532, 1100), (1606, 996), (1706, 866), (1830, 716), (1980, 540), (2140, 360), (2320, 130), (2480, -100)], sw=0),
    dict(n="又一片", at=(1447, 1056), a=78, f=1, q=0.86, z=0.92, on="呆毛", t=606, out=776, v=(3.5, 3.2), sw=24, sp=0.047)
]
# 怎么走：第几帧松开（从动作开始算）、飞出去的速度、翻多快、每帧转几度
LEAVE = {"鼻尖": (27, (-6.0, 6.0), 0.20, 5.0), "呆毛": (28, (1.5, -11.0), 0.17, -5.0), "头顶左": (28, (-6.0, -10.5), 0.19, 5.0), "头顶右": (28, (6.5, -10.0), 0.16, -4.0), "刘海": (29, (5.5, -11.5), 0.21, 4.0), "右鬓": (29, (8.5, -6.5), 0.15, -6.0), "左鬓": (29, (-8.5, -6.0), 0.18, 5.0), "左肩": (30, (-6.0, -7.0), 0.14, 4.0), "右肩": (31, (6.0, -7.5), 0.13, -4.0)}
LEAVE["又一片"] = (0, (-4.4, -3.4), 0.12, 4.0)


class Fall:
    """落到她身上的九片。M 是 motion.Spring。先把整条路算好。"""

    def __init__(s, M, it=None):
        s.M, s.it = M, it if it is not None else []
        r = np.random.default_rng(9)
        wind = M.风
        n = Z - A
        if s.it:
            return
        for q in SEATS:
            o = dict(q)
            L, w = 34 * q["z"], 27 * q["z"]
            o["p"] = petal(L, w, bend=0.12)
            p0 = np.arccos(q["q"])
            at = np.zeros((n, 2))
            ang = np.zeros(n)
            psi = np.zeros(n)
            off, v0, spin, turn = LEAVE[q["n"]]
            out = q.get("out", M.go + off)
            seat = {t: s.seat(o, t) for t in range(q["t"], out + 1)}
            P0, R0 = np.array(seat[q["t"]][:2]), np.degrees(seat[q["t"]][2])
            ph = r.uniform(0, T2)
            om = r.uniform(0.055, 0.075)
            sd = r.choice([-1, 1])
            o["out"] = out
            if "way" in q:
                W_ = np.float64(q["way"])
                u = np.r_[0, np.cumsum(np.hypot(*np.diff(W_, axis=0).T))]
                way = PchipInterpolator(u, W_)
            for t in range(A, Z):
                i, tau = t - A, q["t"] - t
                if tau >= 0:
                    g = float(sm(0, 34, tau))
                    sway = np.array(
                        [
                            g * q["sw"] * (np.sin(om * tau + ph) - np.sin(ph) * np.exp(-tau / 30)),
                            g * q["sw"] * 0.25 * np.cos(2 * om * tau + ph),
                        ]
                    )
                    if "way" in q:
                        at[i] = P0 + way(min(q.get("pace", 4.3) * soft(tau, 14), u[-1])) - W_[0] + sway
                    else:
                        e = soft(tau, 13)
                        at[i] = P0 + [q["v"][0] * e, -q["v"][1] * e] + sway
                    e = soft(tau, 20)
                    psi[i] = p0 + sd * q["sp"] * e
                    ang[i] = q["a"] + R0 + sd * 0.42 * e + 16 * np.sin(om * tau + ph) * sm(4, 40, tau)
                elif t < out:
                    x, y, k = seat[t]
                    at[i] = x, y
                    ang[i] = q["a"] + np.degrees(k) + (5 * np.exp(0.10 * tau) * np.sin(-0.34 * tau))
                    psi[i] = p0
                else:
                    if t == out:
                        x = np.array(seat[t][:2])
                        v = np.array(v0) + 0.5 * (x - np.array(seat[t - 1][:2]))
                        a_, b_ = q["a"] + np.degrees(seat[t][2]), p0
                        q2 = r.uniform(0, T2)
                    at[i], ang[i], psi[i] = x, a_, b_
                    m = t - out
                    low = sm(1400, 1600, x[1]) if v0[0] > 0 or q["n"] == "刘海" else 1.0
                    aw = np.array(
                        [
                            (-3.4 - 4.2 * wind[t % N]) * low
                            + (1 - low) * 0.9 * np.sign(v0[0] or 1)
                            + 1.5 * np.sin(0.085 * m + q2),
                            3.1 + 0.7 * np.cos(0.17 * m + q2),
                        ]
                    )  # 往右飞的先在她右边落下去，过了脸的高度才被风带向左
                    v = v + (aw - v) * 0.052
                    x = x + v
                    k = 0.35 + 0.65 * np.exp(-m / 34)
                    a_ += turn * k
                    b_ += spin * (0.55 + 0.45 * np.exp(-m / 40))
            o.update(at=at, ang=ang, psi=psi)
            s.it.append(o)

    def seat(s, o, t):
        M = s.M
        x, y = o["at"]
        if o["on"] == "身":
            d = M.at_grid(s.body(t), x / 2, y / 2)
            return x + 2 * d[0], y + 2 * d[1], 0.0
        return M.on_head(t, x, y, "呆毛" if o["on"] == "呆毛" else None)

    def body(s, t):
        if getattr(s, "bt", None) != t:
            s.bt, s.bv = t, s.M.body(t)
        return s.bv

    def draw(s, im, t0):
        for o in s.it:
            for t in (t0 - N, t0, t0 + N):  # 上一圈没飞完的、下一圈已经在路上的
                if not A <= t < Z:
                    continue
                i = t - A
                x, y = o["at"][i]
                if not (-60 < x < W + 60 and -60 < y < H + 60):
                    continue
                c = np.cos(o["psi"][i])
                c = np.sign(c) * max(abs(c), 0.14) if c else 0.14
                q = place(o["p"], x, y, o["ang"][i], o["f"], c)
                near = o["t"] - t
                d = sm(0, 14, near) if near >= 0 else sm(0, 5, t - o["out"])  # 停在身上时底下有一点影子
                if d < 1:
                    shadow(im, q + [-2.2, 3.4], 0.30 * (1 - d))
                draw(im, q, base=BASE if c * o["f"] > 0 else BACK, shade=SHADE if c * o["f"] > 0 else BACK2)


BACK, BACK2 = (224, 214, 246), (204, 190, 240)  # 背面深一点点


def shadow(im, q, a):
    x0, y0 = np.floor(q.min(0) - 5).astype(int)
    x1, y1 = np.ceil(q.max(0) + 5).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.int32(np.rint((q - [x0, y0]) * 16))], 255, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), 1.7).astype(F)[..., None] / 255 * a
    z = im[y0:y1, x0:x1]
    z[:] = np.rint(z * (1 - m) + F([48, 44, 62]) * m).astype(np.uint8)


# ── 飘着的
FACE = (1300, 1130, 1580, 1420)
BODY = (1010, 1010, 1860, 2168)  # 她的脸；她整个人
KIND = {  # 片数、长、往左斜多少、跟风漂多少、左右晃多少、一圈走几趟 (m, K)、虚多少
    "远": dict(n=54, L=(9, 14), lean=(0.40, 0.75), wind=5.0, sway=(6, 16), go=((2, 3), (1, 1), (4, 3)), blur=0),
    "中": dict(n=20, L=(19, 27), lean=(0.45, 0.8), wind=8.5, sway=(14, 32), go=((3, 2), (2, 1), (5, 2)), blur=0),
    "前": dict(n=5, L=(26, 33), lean=(0.45, 0.8), wind=10.0, sway=(16, 34), go=((2, 1), (5, 2)), blur=0),
    "近": dict(n=4, L=(84, 118), lean=(0.5, 0.8), wind=15.0, sway=(26, 50), go=((4, 1), (5, 1)), blur=7.0),
}
HAZE = F([222, 214, 236])  # 远的罩着一层晨雾


class Drift:
    def __init__(s, wind, cover=None, gust=None, seed=23, own=None):
        r = np.random.default_rng(seed)
        g = np.cumsum(wind - wind.mean())
        s.g = g - g.mean()
        s.wind = wind
        w = np.tile(np.clip(wind, 0, 1), 3)
        s.G = np.cumsum(0.55 + 2.4 * w) * 0.62
        s.Fall = np.cumsum(1 - 0.65 * np.clip(w / 0.7, 0, 1))
        s.it = {n: [] for n in KIND}
        t = np.arange(N)
        u = lambda v: float(r.uniform(*v))
        if own is not None:
            s.it, s.gust = own, gust
            return  # 排好的，直接用
        for n, q in KIND.items():
            i = 0
            while i < q["n"]:
                m, K = q["go"][r.integers(len(q["go"]))]
                L = u(q["L"])
                R = H + u((160, 520))
                o = dict(
                    L=L,
                    p=petal(L, L * 0.8, bend=0.12),
                    y0=-L - 20 - u((0, R - H - 2 * L - 20)),
                    R=R,
                    rate=m / K / N,
                    wind=q["wind"] * u((0.85, 1.15)),
                    lean=u(q["lean"]),
                    sw=u(q["sway"]),
                    nw=R / u((420, 860)),
                    pw=u((0, T2)),
                    x0=u((-100, W + 0.75 * R)),
                    ph=u((0, 1)),
                    a0=u((0, 360)),
                    an=u((-1.2, 1.2)) * 360,
                    ps=u((0, T2)),
                    pn=u((2.2, 5.0)) * T2 * (1 if r.uniform() < 0.5 else -1),
                    blur=q["blur"] * u((0.8, 1.2)),
                )
                grp = [dict(o, ph=(o["ph"] + j / K) % 1) for j in range(K)]
                if n in ("前", "近") and any(s.hits(p, t, FACE if n == "前" else BODY) for p in grp):
                    continue
                s.it[n] += grp
                i += K
        s.gust = gust if gust is not None else s.shed(r, cover)

    def shed(s, r, cover, n=170):
        """起风那一阵吹过来的。cover 是花枝挡住多少：在画面里出现的，只从挡得严的地方出来。"""
        g = []
        u = lambda v: float(r.uniform(*v))
        k = cv2.erode((cover > 0.90).astype(np.uint8), np.ones((31, 31), np.uint8))
        ys, xs = np.where(k)
        while len(g) < n:
            far = r.uniform() < 0.66
            L = u((11, 18)) if far else u((21, 34))
            w = r.uniform()
            i = r.integers(len(xs))
            x0, y0 = (
                (float(xs[i]), float(ys[i]))
                if w < 0.42
                else (u((200, W + 700)), u((-260, -30)))
                if w < 0.64
                else (u((W + 30, W + 1000)), u((-60, 1000)))
            )
            q = dict(
                L=L,
                p=petal(L, L * 0.8, bend=0.12),
                t0=int(np.clip(r.normal(232, 48), 126, 360)),
                x0=x0,
                y0=y0,
                v=(u((3.6, 5.2)) if far else u((5.4, 7.6))) * np.array([-1, u((0.42, 0.72))]),
                fall=u((3.3, 4.6)) if far else u((4.6, 6.2)),
                sw=u((8, 20)) if far else u((14, 34)),
                om=u((0.05, 0.085)),
                pw=u((0, T2)),
                a0=u((0, 360)),
                an=u((-2.4, 2.4)),
                ps=u((0, T2)),
                pn=u((0.05, 0.10)) * (1 if r.uniform() < 0.5 else -1),
                far=far,
            )
            t = np.arange(q["t0"], 3 * N - 1)
            x, y = s.blown(q, t)
            gone = (x < -60) | (y > H + 60)
            q["end"] = int(t[np.argmax(gone)]) if gone.any() else 3 * N - 1
            if not far and s.crosses(q):
                continue
            g.append(q)
        return g

    def at(s, o, t):
        p = (o["ph"] + o["rate"] * t) % 1
        return (
            o["x0"]
            - o["lean"] * p * o["R"]
            - o["wind"] * s.g[np.asarray(t) % N]
            + o["sw"] * np.sin(T2 * o["nw"] * p + o["pw"]),
            o["y0"] + p * o["R"],
            p,
        )

    def blown(s, o, t):
        m = t - o["t0"]
        g = s.G[t] - s.G[o["t0"]]
        f = s.Fall[t] - s.Fall[o["t0"]]
        return o["x0"] + o["v"][0] * g + o["sw"] * (np.sin(o["om"] * m + o["pw"]) - np.sin(o["pw"])), o["y0"] + o[
            "v"
        ][1] * 0.72 * g + o["fall"] * f + 0.3 * o["sw"] * (np.cos(2 * o["om"] * m + o["pw"]) - np.cos(o["pw"]))

    def crosses(s, o):
        t = np.arange(o["t0"], o["end"])
        x, y = s.blown(o, t)
        b = FACE
        return bool(((x > b[0] - 20) & (x < b[2] + 34) & (y > b[1] - 20) & (y < b[3] + 20)).any())

    def hits(s, o, t, b):
        x, y, _ = s.at(o, t)
        d = o["L"] * 0.6 + o["blur"] * 2
        return bool(((x > b[0] - d) & (x < b[2] + d) & (y > b[1] - d) & (y < b[3] + d)).any())

    def one(s, im, p, x, y, a, psi, L, far, blur=0.0):
        if not (-L * 2 < x < W + L * 2 and -L * 2 < y < H + L * 2):
            return
        c = np.cos(psi)
        c = np.sign(c) * max(abs(c), 0.16) if c else 0.16
        q = place(p, x, y, a, 1, c)
        b, d = (BASE, SHADE) if c > 0 else (BACK, BACK2)
        if blur:
            e = int(blur * 3 + 4)
            x0, y0 = np.floor(q.min(0) - e).astype(int)
            x1, y1 = np.ceil(q.max(0) + e).astype(int)
            h, w = y1 - y0, x1 - x0
            if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
                return
            f = lambda pts: (
                cv2.resize(
                    cv2.fillPoly(
                        np.zeros((h * 3, w * 3), np.uint8), [np.int32(np.rint((np.float64(pts) - [x0, y0]) * 3))], 255
                    ),
                    (w, h),
                    interpolation=cv2.INTER_AREA,
                ).astype(F)
                / 255
            )
            m = f(q)
            k = f(np.r_[q[len(q) // 2 :], q[:1]])
            v = np.dstack([(F(b) * (1 - k[..., None]) + F(d) * k[..., None]) * m[..., None], m])
            v = cv2.GaussianBlur(v, (0, 0), blur) * 0.90
            c = np.s_[max(-y0, 0) : h - max(y1 - H, 0), max(-x0, 0) : w - max(x1 - W, 0)]
            v = v[c]
            z = im[max(y0, 0) : min(y1, H), max(x0, 0) : min(x1, W)]
            if v.size:
                z[:] = np.clip(np.rint(z * (1 - v[..., 3:]) + v[..., :3]), 0, 255).astype(np.uint8)
        elif far:
            b, d = (tuple(float(e) for e in F(e_) * 0.72 + HAZE * 0.28) for e_ in (b, d))
            draw(im, q, base=b, shade=d, ink=tuple(float(e) for e in F(INK) * 0.45 + F(d) * 0.55), lw=0.9, S=6)
        else:
            draw(im, q, base=b, shade=d, lw=1.3 if L < 24 else 1.7, S=6)

    def draw(s, im, t, kinds, gust=None):
        """gust：'远' 画风吹来的远的那些，'中' 画大一点的。"""
        for n in kinds:
            for o in s.it[n]:
                x, y, p = s.at(o, t)
                s.one(im, o["p"], x, y, o["a0"] + o["an"] * p, o["ps"] + o["pn"] * p, o["L"], n == "远", o["blur"])
        if gust:
            for o in s.gust:
                if o["far"] != (gust == "远"):
                    continue
                for v in (t, t + N):
                    if o["t0"] <= v < o["end"]:
                        x, y = s.blown(o, v)
                        m = v - o["t0"]
                        s.one(im, o["p"], x, y, o["a0"] + o["an"] * m, o["ps"] + o["pn"] * m, o["L"], o["far"])
