"""天上飘的东西，全跟着 wind.py 那一阵风走，从右往左。

  雪     冬天那批雪花。风一起就不再有新的落进来，剩下的被吹出画面，一边少下去；有几十片飞着飞着变成花瓣。
  来的   春天飘着的那些花瓣。风停以前都还在上风头，跟着风从右边进来，风停了正好在春天自己的路上，所以末尾完全接得上。
  大风   吹过整个画面的花瓣，远近四层。第 30 帧起先进来几片，那时还是深夜，景还没开始变。
  扫过   换衣服用的一阵，从她身前过。怎么排存在 arranged_petals.json（arrange_petals.py 算的）：既要一路盖住新旧衣服的交界，又尽量不叠在一起。
  落下   石墙顶、栏杆上那几片：各自飘下来，落到春天底图上画着的位置。
  雪团   从墙沿掉下来的几小团雪。
脸前面一片也不许有，齐着头高的从她身后过。坐标是成片像素，画在 float32 的整幅画面上。
"""

import json
import cv2, numpy as np
from pathlib import Path
from film.spring.petal_shape import petal, place, draw as petal_draw, BASE, SHADE, INK
from film.spring.petals import BACK, BACK2, HAZE
from film.winter.snow import LAMPS, COOL, WARM
from film.to_winter.maple import over
from film.to_spring.light import sm, level
from film.to_spring.wind import gust, travel
from film.to_spring.petal_mesh import tile as blade, shape, mesh, turn, NIGHT

F = np.float32
W, H, N, T = 2880, 2168, 840, 480
T2 = 2 * np.pi
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
FACE = (1300, 1130, 1580, 1420)
BODY = (1010, 1010, 1860, 2168)
WHITE = F([252, 247, 246])
PX = 25.0
K_ = np.arange(T)
BLOWN = PX * travel(0, K_)
REST = PX * travel(K_, T - 1)
CALM = 26  # PX：风最大的时候，最近那层一帧走多少像素；CALM 以前画面里还没有花瓣


def seen(X, m):
    return (X[:, 0] > -m) & (X[:, 0] < W + m) & (X[:, 1] > -m) & (X[:, 1] < H + m)


def within(X, b, d):
    return bool(((X[:, 0] > b[0] - d) & (X[:, 0] < b[2] + d) & (X[:, 1] > b[1] - d) & (X[:, 1] < b[3] + d)).any())


def arrive(X, p0, m, bad=None, a=0, e=T, d=None):
    """X 是一片花瓣在春天那段里的路（第 a 到 e 帧）。加上“风还没吹完的那一段”，挑吹多远、从多高来：起风以前在画面外，中途换趟的时候也在画面外，路上不碰 bad 这个框。挑不出来返回 None。"""
    u = np.arange(a, e)
    r = REST[u]
    for dy in (-0.12, -0.20, -0.05, -0.30, 0.04, -0.42):
        for p in p0 * np.array([1.0, 1.2, 1.45, 1.8, 2.3, 3.0]):
            Y = X[u] + np.stack([p * r, dy * p * r], 1)
            on = seen(Y, m)
            if (
                on[u <= CALM].any()
                or (e < T and on[-1])
                or bad is not None
                and within(Y[on], bad, m * 0.8 if d is None else d)
            ):
                continue
            Z = np.full((T, 2), -9999.0)
            Z[u] = Y
            return Z


def light(t, x=None, y=None, lamp=None):
    """花瓣这一刻被照成什么颜色（BGR 各乘多少）。灯还亮着的时候，挨着路灯的暖一点。"""
    L = level(t, 0.45, 0.2)
    k = np.exp(np.log(NIGHT) * (1 - L))
    if lamp is None or lamp.max() <= 0:
        return k
    w = float((np.exp(-((LAMPS - F([x, y])) ** 2).sum(1) / (2 * 170.0**2)) * lamp).max())
    return k + (F([0.70, 0.92, 1.04]) - k) * 0.85 * w


def dot(c, x, y, r, f, a, col, cover=None):
    """一片雪花：中间实、边缘软的小圆点。"""
    e = int(r + f + 2)
    x0, y0, x1, y1 = max(int(x) - e, 0), max(int(y) - e, 0), min(int(x) + e + 1, W), min(int(y) + e + 1, H)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return
    d = np.hypot(np.arange(x0, x1, dtype=F)[None] + 0.5 - F(x), np.arange(y0, y1, dtype=F)[:, None] + 0.5 - F(y))
    v = np.clip((r + f / 2 - d) / f, 0, 1)
    v = v * v * (3 - 2 * v) * min(a, 1.0)
    if cover is not None:
        v = v * (1 - cover[y0:y1, x0:x1])
    z = c[y0:y1, x0:x1]
    z += (col - z) * v[..., None]


def poly(c, q, base, shade, ink, lw, a, S=6, cover=None):
    """一片：平涂两块颜色加一道细墨线，和 花瓣.draw 同一种画法，只是可以半透明。"""
    x0, y0 = np.floor(q.min(0) - 5).astype(int)
    x1, y1 = np.ceil(q.max(0) + 5).astype(int)
    h, w = y1 - y0, x1 - x0
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    at = lambda p: np.int32(np.rint((np.float64(p) - [x0, y0]) * S))
    m = lambda f: (
        cv2.resize(f(np.zeros((h * S, w * S), np.uint8)), (w, h), interpolation=cv2.INTER_AREA).astype(F) / 255
    )
    al = m(lambda b: cv2.fillPoly(b, [at(q)], 255))
    l = m(lambda b: cv2.polylines(b, [at(q)], True, 255, max(int(lw * S), 1)))
    s = m(lambda b: cv2.fillPoly(b, [at(np.r_[q[len(q) // 2 :], q[:1]])], 255))
    k = np.s_[max(-y0, 0) : h - max(y1 - H, 0), max(-x0, 0) : w - max(x1 - W, 0)]
    al, l, s = al[k], l[k], s[k]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    g = a if cover is None else a * (1 - cover[y0:y1, x0:x1])
    z = c[y0:y1, x0:x1]
    f = F(base) + (F(shade) - F(base)) * (s * 0.75)[..., None]
    z += (f - z) * (al * g)[..., None]
    z += (F(ink) - z) * (l * 0.92 * g)[..., None]


class Rain:
    """雪和春天飘着的花瓣。snow 是 winter.snow.Snow，drift 是 spring.petals.Drift。"""

    P = {"远": 0.36, "中": 0.66, "前": 0.92, "近": 1.5}  # 风带得多快：最近那层的几成
    TURN = {"远": 20, "中": 13, "前": 4}  # 每层有几片雪花飞着飞着变成花瓣

    def __init__(s, snow, drift, seed=17):
        s.drift = drift
        r = np.random.default_rng(seed)
        s.lone, s.turned, s.come = {}, {}, {}
        s.miss = []
        for n, p0 in s.P.items():
            fl = snow.it[n]
            m = len(fl)
            die = 30 + 150 * (r.permutation(m) / max(m - 1, 1)) ** 1.1
            q = []
            for i, o in enumerate(fl):
                x, y = snow.at(o, K_)
                ph = (o["ph"] + o["rate"] * K_) % 1
                j = np.flatnonzero(np.diff(ph) < -0.5) + 1
                j = j[j > 22]
                p = p0 * r.uniform(0.82, 1.18)
                q.append(
                    dict(
                        f=o,
                        X=np.stack([x - p * BLOWN, y + 0.10 * p * BLOWN], 1),
                        t=float(die[i]),
                        end=int(j[0]) if len(j) else T,
                    )
                )  # 风起以后飞到底的就不再从头来
            pick = []
            for i in r.permutation(m):
                if len(pick) >= s.TURN.get(n, 0):
                    break
                tm = int(r.uniform(72, 164))
                o = q[i]
                z = o["X"][tm - 26 : min(tm + 64, T)]
                if (
                    o["end"] < tm + 64
                    or not seen(z, -20).all()
                    or o["end"] == T
                    and seen(o["X"][462:], 24).any()
                    or n == "前"
                    and within(o["X"][: o["end"]], FACE, 40)
                ):
                    continue
                L = float(np.clip(o["f"]["r"] * r.uniform(2.9, 3.6), 10, 30))
                o.update(
                    tm=tm,
                    hw=26,
                    L=L,
                    p=petal(L, L * 0.8, bend=0.12),
                    a0=r.uniform(0, 360),
                    an=r.uniform(-1.6, 1.6),
                    ps=r.uniform(0, T2),
                    pn=r.uniform(0.05, 0.12) * r.choice([-1, 1]),
                )
                pick.append(i)
            s.turned[n] = [q[i] for i in pick]
            s.lone[n] = [o for i, o in enumerate(q) if i not in set(pick)]
            s.come[n] = []
            for o in drift.it[n]:
                x, y, ph = drift.at(o, 360 + K_)
                X = np.stack([x, y], 1)
                j = np.flatnonzero(np.diff(ph) < -0.5) + 1
                c = [0, *j, T]
                for a, e in zip(c[:-1], c[1:]):  # 一趟一趟地算
                    size = o["L"] * 0.7 + o["blur"] * 3 + 6
                    Y = arrive(X, p0 * r.uniform(0.85, 1.15), size, {"前": FACE, "近": BODY}.get(n), a, e)
                    if Y is not None:
                        s.come[n].append(dict(p=o, X=Y, a=a, e=e, off=ph))
                    elif e == T:
                        s.miss.append((n, round(float(X[-1, 0])), round(float(X[-1, 1]))))
        s.count = {n: (len(s.lone[n]), len(s.turned[n]), len(s.come[n])) for n in s.lone}

    def snowy(s, t):
        L = level(t, 0.45, 0.2)
        return np.exp(np.log(COOL) * (1 - L) + np.log(WHITE) * L)

    def flake(s, c, o, x, y, a, lamp, col, cover, shrink=1.0):
        w = 0.0 if o["r"] > 12 else float((np.exp(-((LAMPS - F([x, y])) ** 2).sum(1) / (2 * 150.0**2)) * lamp).max())
        dot(c, x, y, o["r"] * shrink, o["soft"], o["a"] * (1 + 0.35 * w) * a, col + (WARM - col) * (0.9 * w), cover)

    def flat(s, c, p, x, y, a, psi, L, far, blur, k):
        """平的一片，和春天那段的画法一样；天没全亮时按 k 压暗。全亮以后直接用那段自己的画法。"""
        if k.min() > 0.999:
            return s.drift.one(c, p, x, y, a, psi, L, far, blur)
        if not (-L * 2 < x < W + L * 2 and -L * 2 < y < H + L * 2):
            return
        cs = np.cos(psi)
        cs = np.sign(cs) * max(abs(cs), 0.16) if cs else 0.16
        b, h = (BASE, SHADE) if cs > 0 else (BACK, BACK2)
        f = lambda v: (F(v) * 0.72 + HAZE * 0.28 if far else F(v)) * k
        q = place(p, x, y, a, 1, cs)
        if not blur:
            return poly(
                c,
                q,
                f(b),
                f(h),
                (F(INK) * 0.45 + (F(h) * 0.72 + HAZE * 0.28) * 0.55 if far else F(INK)) * k,
                0.9 if far else 1.3 if L < 24 else 1.7,
                1.0,
            )
        e = int(blur * 3 + 4)
        x0, y0 = np.floor(q.min(0) - e).astype(int)
        x1, y1 = np.ceil(q.max(0) + e).astype(int)
        h_, w_ = y1 - y0, x1 - x0
        g = lambda pts: (
            cv2.resize(
                cv2.fillPoly(
                    np.zeros((h_ * 3, w_ * 3), np.uint8), [np.int32(np.rint((np.float64(pts) - [x0, y0]) * 3))], 255
                ),
                (w_, h_),
                interpolation=cv2.INTER_AREA,
            ).astype(F)
            / 255
        )
        m = g(q)
        z = g(np.r_[q[len(q) // 2 :], q[:1]])
        v = np.dstack([(f(b) * (1 - z[..., None]) + f(h) * z[..., None]) * m[..., None], m * 255])
        over(c, (x0, y0), G(v.astype(F), blur) * 0.90)

    def draw(s, c, t, kinds, cover=None, lamp=1.0):
        """lamp：五盏路灯各还亮着多少（照暖旁边的雪花）。"""
        col = s.snowy(t)
        lamp = np.broadcast_to(F(lamp), (5,))
        k = light(t)
        for n in kinds:
            for q in s.lone[n]:
                a = 1 - float(sm(q["t"], q["t"] + 38, t))
                if a > 0 and t < q["end"]:
                    s.flake(c, q["f"], *q["X"][t], a**0.8, lamp, col, cover, 0.55 + 0.45 * a)
            for q in s.turned[n]:
                if t >= q["end"]:
                    continue
                u = float(sm(q["tm"] - q["hw"], q["tm"] + q["hw"], t))
                x, y = q["X"][t]
                v = t - q["tm"]
                a, psi = q["a0"] + q["an"] * v, q["ps"] + q["pn"] * v
                far = n == "远"
                f = q["f"]
                if u <= 0:
                    s.flake(c, f, x, y, 1.0, lamp, col, cover)
                    continue
                if u >= 1:
                    s.flat(c, q["p"], x, y, a, psi, q["L"], far, 0.0, k)
                    continue
                cs = np.cos(psi)
                cs = np.sign(cs) * max(abs(cs), 0.16) if cs else 0.16
                b, h = (BASE, SHADE) if cs > 0 else (BACK, BACK2)
                g = place(q["p"], 0, 0, a, 1, cs)
                d = g / np.maximum(np.hypot(*g.T), 1e-3)[:, None]
                e = float(sm(0.12, 0.95, u))
                w = float(sm(0, 0.3, u))
                mc = lambda z: (
                    col * (1 - e) + (F(z) * 0.72 + HAZE * 0.28 if far else F(z)) * k * e
                )  # 轮廓从小圆点慢慢长成花瓣，颜色从雪白变粉
                if w < 1:
                    s.flake(c, f, x, y, 1 - w, lamp, col, cover)
                poly(
                    c,
                    d * (f["r"] + 0.6) * (1 - e) + g * e + [x, y],
                    mc(b),
                    mc(h),
                    col * (1 - e) + (F(INK) * 0.45 + F(h) * 0.55 if far else F(INK)) * k * e,
                    0.9 if far else 1.3,
                    w * (f["a"] * (1 - e) + e),
                    cover=cover if u < 0.5 else None,
                )
            for q in s.come[n]:
                if q["a"] <= t < q["e"]:
                    o = q["p"]
                    s.flat(
                        c,
                        o["p"],
                        *q["X"][t],
                        o["a0"] + o["an"] * q["off"][t],
                        o["ps"] + o["pn"] * q["off"][t],
                        o["L"],
                        n == "远",
                        o["blur"],
                        k,
                    )


def streak(at, v, dx, dy):
    """顺着飞的方向糊一点点（快门开着的那一会儿）。"""
    n = float(np.hypot(dx, dy))
    if n < 1:
        return at, v
    e = int(n / 2 + 2)
    X, Y = np.meshgrid(np.arange(-e, e + 1.0), np.arange(-e, e + 1.0))
    u = np.clip((X * dx + Y * dy) / n, -n / 2, n / 2)
    k = np.clip(1.1 - np.hypot(X - u * dx / n, Y - u * dy / n), 0, 1)
    return (at[0] - e, at[1] - e), cv2.filter2D(
        np.pad(v, ((e, e), (e, e), (0, 0))), -1, (k / k.sum()).astype(F), borderType=cv2.BORDER_CONSTANT
    )


def flow(x, y, t):
    return 34 * np.sin(x / 560 + y / 1500 + 0.010 * t)  # 风里带一点起伏，挨着的几片一起上、一起下


def spin3(o, q):
    a, b, c = o["a0"]
    u, v, w = o["w"]
    return turn(a + u * q, b + v * q, c + w * q)


class Gale:
    """吹过整个画面的花瓣。"""

    KIND = {
        "远": dict(n=190, L=(12, 24), sp=(0.32, 0.48), y=(-300, 1650), blur=(0, 0)),
        "中后": dict(n=112, L=(26, 46), sp=(0.60, 0.92), y=(-340, 1850), blur=(0, 0)),
        "中前": dict(n=56, L=(46, 84), sp=(0.95, 1.30), y=(-340, 2050), blur=(0, 1.3)),
        "近": dict(n=15, L=(180, 300), sp=(1.7, 2.3), y=(-340, 2200), blur=(11, 19)),
    }

    def __init__(s, seed=21):
        r = np.random.default_rng(seed)
        s.it = {n: [] for n in s.KIND}
        sg = lambda: r.choice([-1.0, 1.0])
        inks = ["白", "白", "白", "粉", "粉", "粉", "玫", "玫", "影"]
        for n, q in s.KIND.items():
            for i in range(q["n"]):
                u = lambda v: float(r.uniform(*v))
                L = u(q["L"])
                t0 = 20 + 204 * r.beta(1.5, 1.45) if n != "近" else 64 + 160 * r.beta(2.0, 1.9)
                near = n == "近"
                o = dict(
                    shape(r, L, 0.8 if near else 1.0),
                    L=L,
                    t0=t0,
                    x0=W + L + r.uniform(0, 240),
                    y0=u(q["y"]),
                    sp=u(q["sp"]),
                    v=r.uniform(21.5, 26.5),
                    fall=r.uniform(0.9, 2.4),
                    am=r.uniform(8, 40),
                    om=r.uniform(0.04, 0.09),
                    ph=r.uniform(0, T2),
                    blur=u(q["blur"]),
                    ink=inks[r.integers(9)],
                    a0=r.uniform(-np.pi, np.pi, 3) * [1, 0.45, 1],
                    w=np.array(
                        [sg() * r.uniform(0.05, 0.15), sg() * r.uniform(0.01, 0.06), sg() * r.uniform(0.01, 0.055)]
                    ),
                    end=T,
                )
                if near:
                    o["w"] = o["w"] * [0.35, 0.4, 0.6]
                    o["a0"] = o["a0"] * [0.25, 0.5, 1]  # 又近又虚的翻快了，会从一条线突然变成一整片
                if n == "远":
                    o["end"] = int(r.uniform(262, 338))
                else:
                    while s.way(o, 330)[0] > -L * 1.2 - o["blur"] * 3:
                        o["t0"] = max(o["t0"] - 6, 22.0)
                        o["sp"] *= 1.04 if o["t0"] <= 22 else 1.0  # 风停以前都要飞出画面
                if n in ("中前", "近") and within(
                    np.stack(s.way(o, np.arange(int(o["t0"]), 336)), 1),
                    (1318, 1180, 1548, 1399) if n == "中前" else (1318, 1150, 1548, 1430),
                    L * 0.62 + o["blur"] * 1.4,
                ):
                    if n == "近":
                        continue
                    s.it["中后"].append(o)
                    continue  # 会碰到脸的从她身后过
                s.it[n].append(o)
        for v in s.it.values():
            v.sort(key=lambda o: o["L"])

    def way(s, o, t):
        u = np.asarray(t, float) - o["t0"]
        g = travel(o["t0"], t)
        d = 5.5 * u + o["v"] * g
        x = o["x0"] - o["sp"] * d
        y = (
            o["y0"]
            + o["sp"] * (o["fall"] * u + 0.13 * d)
            + o["am"] * (np.sin(o["om"] * u + o["ph"]) - np.sin(o["ph"]))
        )
        return x, y + o["sp"] * flow(x, y, t)

    def tile(s, o, t, k):
        x, y = s.way(o, t)
        x2, y2 = s.way(o, t + 0.26)
        at, v = blade(
            (float(x), float(y)),
            o["L"],
            spin3(o, 0.35 * (t - o["t0"]) + 0.8 * float(travel(o["t0"], t))),
            o,
            k,
            o["blur"],
        )
        return streak(at, v, float(x2 - x), float(y2 - y))

    def draw(s, c, t, kinds, lamp):
        n_ = 0
        for n in kinds:
            for o in s.it[n]:
                if not o["t0"] <= t < o["end"]:
                    continue
                x, y = s.way(o, t)
                e = o["L"] * 0.8 + o["blur"] * 3 + 8
                if not (-e < x < W + e and -e < y < H + e):
                    continue
                at, v = s.tile(o, t, light(t, x, y, lamp))
                over(
                    c,
                    at,
                    v,
                    (1 - float(sm(o["end"] - 22, o["end"], t))) * 0.94 if n == "远" else 0.985 if n == "近" else 1.0,
                )
                n_ += 1
        return n_


class Sweep:
    """换衣服的一阵。新旧衣服的交界每一帧由 change_clothes.py 在花瓣盖住的地方里找一条从下巴到画面底的路。"""

    TC, XC, V, SL = 207.0, 1420.0, 32.0, 0.34
    T0, T1 = 128, 292
    BOX = (1318, 1230, 1548, 1399)  # 第 TC 帧经过 XC，前沿斜着，上面在前；BOX 是脸，一片也不许碰
    JAW = np.float64(
        [(1380, 1366), (1391, 1381), (1404, 1391), (1418, 1399), (1427, 1403.6), (1435, 1404), (1450, 1401.6), (1465, 1397.6), (1480, 1392.4), (1488, 1385.6), (1496, 1376), (1499, 1350), (1500, 1290), (1380, 1290)]
    ) - [-0.56, -0.48]  # 下巴的轮廓（原画的位置）。贴着脖子过的小花瓣从下巴后面过

    def __init__(s, path=Path(__file__).with_name("arranged_petals.json")):
        s.load(json.loads(path.read_text()) if path.exists() else [])

    def load(s, it):
        s.it, s.rear = [], []
        for o in it:
            o = dict(o)
            L = o["L"]
            o["mesh"] = mesh(1.0, *o["bend"], *((9, 8) if L > 44 else (6, 6) if L > 24 else (4, 4)))
            (s.rear if o["rear"] else s.it).append(o)
        for v in (s.it, s.rear):
            v.sort(key=lambda o: o["L"] * (1 + 0.12 * o["blur"]))

    @classmethod
    def way(s, o, t):
        u = np.asarray(t, float) - s.TC
        x = (
            s.XC
            + o["off"]
            + s.SL * (o["y"] - 1750)
            - s.V * (1 + o["dv"]) * u
            + o["ax"] * np.sin(o["om"] * 1.31 * u + o["ph"] * 1.7)
        )
        y = o["y"] + o["vy"] * u + o["am"] * np.sin(o["om"] * u + o["ph"])
        return x, y + (0.25 if o["row"] else 1.0) * (flow(x, y, t) - flow(s.XC, o["y"], s.TC))

    @classmethod
    def edge(s, t, y):
        return s.XC + s.SL * (y - 1750) - s.V * (t - s.TC)  # 前沿的中线

    def tile(s, o, t, k=F([1, 1, 1])):
        x, y = s.way(o, t)
        x2, y2 = s.way(o, t + 0.26)
        at, v = blade((float(x), float(y)), o["L"], spin3(o, t - s.TC), o, k, o["blur"])
        return streak(at, v, float(x2 - x), float(y2 - y))

    def tiles(s, t, rear=False, nod=(0.0, 0.0), k=F([1, 1, 1])):
        """这一帧的每一片：(左上角, 预乘 BGRA)，从后往前。nod：这一帧下巴离原画的位置多远。"""
        if not s.T0 <= t <= s.T1:
            return
        jaw = None
        for o in s.rear if rear else s.it:
            x, y = s.way(o, t)
            e = o["L"] * 0.8 + o["blur"] * 3 + 12
            if not (-e < x < W + e and -e < y < H + e):
                continue
            (x0, y0), v = s.tile(o, t, k)
            if o["row"]:
                j0, j1, j2, j3 = 1340, 1280, 1540, 1430
                h, w = v.shape[:2]
                a0, b0, a1, b1 = max(x0, j0), max(y0, j1), min(x0 + w, j2), min(y0 + h, j3)
                if a1 > a0 and b1 > b0:
                    if jaw is None:
                        q = np.zeros((j3 - j1, j2 - j0), np.uint8)
                        cv2.fillPoly(q, [np.int32(np.rint((s.JAW + nod - [j0, j1]) * 16))], 255, cv2.LINE_AA, 4)
                        jaw = 1 - q.astype(F) / 255
                    v = v.copy()
                    v[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0] *= jaw[b0 - j1 : b1 - j1, a0 - j0 : a1 - j0, None]
            yield (x0, y0), v

    def draw(s, c, t, rear=False, nod=(0.0, 0.0)):
        for at, v in s.tiles(t, rear, nod, light(t)):
            over(c, at, v)

    def cover(s, t, nod, box):
        """box 这一块里，每个像素被身前的花瓣盖了多少（0–1）。"""
        b, a = box
        m = np.ones((b.stop - b.start, a.stop - a.start), F)
        for (x, y), v in s.tiles(t, False, nod):
            h, w = v.shape[:2]
            a0, b0, a1, b1 = max(x, a.start), max(y, b.start), min(x + w, a.stop), min(y + h, b.stop)
            if a1 > a0 and b1 > b0:
                m[b0 - b.start : b1 - b.start, a0 - a.start : a1 - a.start] *= (
                    1 - v[b0 - y : b1 - y, a0 - x : a1 - x, 3] / 255
                )
        return 1 - m


class Settle:
    """石墙顶、栏杆上的花瓣：B0 是画着花瓣的底图，B1 是抠掉的。"""

    def __init__(s, seats, B0, B1, seed=8):
        r = np.random.default_rng(seed)
        s.it = []
        k = r.permutation(len(seats))
        near = lambda z, q: np.hypot(
            (np.arange(z[1].start, z[1].stop)[None] - q[0]) / (q[2] + 6),
            (np.arange(z[0].start, z[0].stop)[:, None] - q[1]) / (q[3] + 6),
        )
        for i, (a, b, rx, ry) in enumerate(seats):
            z = np.s_[max(b - ry - 12, 0) : min(b + ry + 13, H), max(a - rx - 12, 0) : min(a + rx + 13, W)]
            own = near(z, seats[i])
            own = np.all([own <= near(z, q) + (1e-6 if j > i else 0) for j, q in enumerate(seats) if j != i], 0)
            d = (B0[z].astype(F) - B1[z].astype(F)) * own[..., None]
            L = float(np.clip(rx * 2.05, 22, 38))
            s.it.append(
                dict(
                    z=z,
                    d=d,
                    at=(a, b),
                    t=258 + 176 * (k[i] + r.uniform(0, 0.7)) / len(seats),
                    L=L,
                    p=petal(L, L * 0.8, bend=0.12),
                    v=(r.uniform(3.6, 5.4), r.uniform(2.9, 4.1)),
                    sw=r.uniform(14, 30),
                    om=r.uniform(0.055, 0.08),
                    ph=r.uniform(0, T2),
                    a_=r.uniform(60, 120),
                    sp=r.uniform(0.045, 0.07) * r.choice([-1, 1]),
                    q=np.clip(ry / rx * 1.15, 0.4, 0.9),
                )
            )
        for o in s.it:  # 往回推：没风的时候慢慢飘，有风的时候是被吹过来的，一直推到画面外面
            u = np.maximum(o["t"] - K_, 0.0)
            e = np.sqrt(u * u + 14**2) - 14
            g = sm(0, 34, u)
            b = 0.78 * PX * travel(np.minimum(K_, o["t"]), o["t"])
            x = o["at"][0] + o["v"][0] * e + b + g * o["sw"] * np.sin(o["om"] * u + o["ph"])
            y = o["at"][1] - o["v"][1] * e * 0.8 - 0.13 * b + g * 0.25 * o["sw"] * np.cos(2 * o["om"] * u + o["ph"])
            o["X"] = np.stack([x, y], 1)
            out = np.flatnonzero(~seen(o["X"], 40) & (K_ < o["t"]))
            o["a"] = int(out[-1]) + 1 if len(out) else 0
            o["rear"] = o["at"][0] < 760
            o["face"] = not o["rear"] and within(o["X"][o["a"] :], FACE, 20)

    def plate(s, c, t):
        for o in s.it:
            k = float(np.clip((t - o["t"] + 3) / 4, 0, 1))
            if k > 0:
                c[o["z"]] += o["d"] * k

    def draw(s, c, t, rear):
        """rear：落在画面左边的要横穿过来，从她身后过。"""
        k = light(t)
        for o in s.it:
            u = o["t"] - t
            if o["rear"] != rear or u < -2 or t < o["a"]:
                continue
            x, y = o["X"][t]
            e = np.sqrt(max(u, 0) ** 2 + 20**2) - 20
            psi = np.arccos(o["q"]) + o["sp"] * e
            cs = np.cos(psi)
            cs = np.sign(cs) * max(abs(cs), 0.16) if cs else 0.16
            q = place(o["p"], x, y, o["a_"] + 0.5 * e * np.sign(o["sp"]), 1, cs)
            poly(
                c,
                q,
                F(BASE if cs > 0 else BACK) * k,
                F(SHADE if cs > 0 else BACK2) * k,
                F(INK) * k,
                1.7,
                float(np.clip((u + 2) / 3, 0, 1)),
            )


class Clumps:
    """掉下来的小团雪：t0 松开的那一帧，(x, y) 从哪里掉，r 大小，blur 虚不虚（镜头前的虚）。后面跟着几粒碎的，比它慢一点。
    这里只有墙沿那几块：先藏在雪的后面，从下沿底下掉出来，所以要在画墙顶的雪之前画。枝头那几块是 branches.py 的 Lump。"""

    IT = [
        dict(t0=152, x=560, y=1670, r=13, blur=0.7),
        dict(t0=138, x=2262, y=2054, r=14, blur=0.7),
        dict(t0=184, x=326, y=1660, r=10, blur=0.7),
    ]

    def __init__(s, seed=2):
        r = np.random.default_rng(seed)
        s.sh = []
        for o in s.IT:
            q = []
            for j in range(5):
                n = 9 if j == 0 else 6
                a = np.sort((np.arange(n) + r.uniform(-0.3, 0.3, n)) / n * T2)
                m = o["r"] * (1.0 if j == 0 else r.uniform(0.13, 0.30))
                e = r.uniform(0.72, 1.12, n)
                p = np.stack([np.cos(a) * 1.22, np.sin(a) * 0.80], 1) * (m * e)[:, None]
                q.append(
                    (
                        p,
                        m,
                        r.uniform(-0.75, 0.75) * o["r"] if j else 0.0,
                        0.0 if j == 0 else r.uniform(1.5, 6),
                        r.uniform(-0.22, 0.22) * (1 + (j > 0)),
                    )
                )
            s.sh.append(q)

    def draw(s, c, t, near):
        for o, sh in zip(s.IT, s.sh):
            if (o["blur"] > 4) != near or not 0 <= t - o["t0"] <= 118:
                continue
            L = level(t, 0.5 if near else 0.1, 0.2)
            hi, lo = (
                np.exp(np.log(a) * (1 - L) + np.log(b) * L)
                for a, b in ((F([214, 200, 182]), F([246, 244, 252])), (F([170, 146, 118]), F([222, 200, 196])))
            )
            for p, rr, dx, late, vx in sh[::-1]:
                u = t - o["t0"] - late
                if u < 0:
                    continue
                cx, cy, v = (
                    o["x"] + dx + vx * u - 0.030 * float(gust(t)) * u * u,
                    o["y"] + 0.23 * u * u * (1 - 0.02 * late),
                    0.46 * u,
                )
                if cy > H + 90:
                    continue
                k = 3
                e = int(rr * 1.7 + o["blur"] * 3 + 5)
                x0, y0 = int(cx) - e, int(cy) - e
                m = np.zeros((2 * e * k, 2 * e * k), np.uint8)
                cv2.fillPoly(m, [np.int32(np.rint((p + [cx - x0, cy - y0]) * k))], 255)
                m = (
                    cv2.resize(
                        cv2.GaussianBlur(m, (0, 0), 0.20 * k * rr + 0.3), (2 * e, 2 * e), interpolation=cv2.INTER_AREA
                    ).astype(F)
                    / 255
                )
                m = np.clip((m - 0.36) * 4.5, 0, 1)
                m = G(m, o["blur"]) if o["blur"] > 1 else m
                yy = (np.arange(2 * e, dtype=F)[:, None] - e) / rr
                col = hi + (lo - hi) * np.clip(0.35 + yy * 1.1, 0, 1)[..., None]
                q = np.dstack([np.broadcast_to(col, (2 * e, 2 * e, 3)) * m[..., None], m * 255]).astype(F)
                at, q = streak((x0, y0), q, 0.0, v * 0.22)
                over(c, at, q, float(np.clip(u / 3, 0, 1)))


class Guests:
    """春天里归「落到她身上」那一组的花瓣，还有它风里剩下的几片远的。末帧时都还在半空：开头要落下来的在路上，笑完被风吹走的也没飘出画面。它们也跟着这阵风从右边来，风停了接到春天自己的路上。"""

    A = -640

    def __init__(s, fall, drift):
        s.drift = drift
        s.it, s.far, s.miss = [], [], []
        v = N - T + K_
        for o in drift.gust:
            if not (o["t0"] < N - T and o["end"] > N - 1):
                continue
            X = arrive(
                np.stack(s.drift.blown(o, v), 1),
                0.40 if o["far"] else 0.72,
                o["L"] + 6,
                None if o["far"] else FACE,
                d=20,
            )
            if X is not None:
                s.far.append((o, X))
            else:
                s.miss.append("远")
        for o in fall.it:
            j = K_ - T - s.A
            at, ang, psi = (np.float64(o[n][j]) for n in ("at", "ang", "psi"))
            if seen(at, 60)[-1] or seen(at, 60).any() and o["t"] < N:
                X = arrive(at, 0.72, 40, (1318, 1170, 1548, 1399), d=14)
                if X is None:
                    s.miss.append(o["n"])
                else:
                    s.it.append(dict(o=o, at=X, ang=ang, psi=psi))
            j = K_ + N - T - s.A
            at, ang, psi = (np.float64(o[n][j]).copy() for n in ("at", "ang", "psi"))
            out = o["out"] - (N - T)
            if not seen(at, 60)[-1] or out >= T:
                continue
            m = min(max(out + 30, 1), T - 2)
            v_ = (at[m + 1] - at[m - 1]) / 2
            u = np.arange(m, dtype=float)[::-1] + 1
            at[:m, 0] = at[m, 0] - v_[0] * u + 10 * (np.cos(0.05 * u) - 1)
            at[:m, 1] = at[m, 1] - max(v_[1], 0.6) * u
            da, dp = (ang[m + 1] - ang[m - 1]) / 2, (psi[m + 1] - psi[m - 1]) / 2
            ang[:m] = ang[m] - da * u
            psi[:m] = psi[m] - dp * u
            X = arrive(at, 0.72, 40, (1318, 1170, 1548, 1399), d=14)
            if X is None:
                s.miss.append(o["n"] + "（走）")
            else:
                s.it.append(dict(o=o, at=X, ang=ang, psi=psi))

    def draw_far(s, c, t):
        for o, X in s.far:
            m = N - T + t - o["t0"]
            k = light(t)
            a, psi = o["a0"] + o["an"] * m, o["ps"] + o["pn"] * m
            Rain.flat(s, c, o["p"], *X[t], a, psi, o["L"], o["far"], 0.0, k)

    def draw(s, c, t):
        k = light(t)
        for q in s.it:
            x, y = q["at"][t]
            o = q["o"]
            if not (-60 < x < W + 60 and -60 < y < H + 60):
                continue
            cs = np.cos(q["psi"][t])
            cs = np.sign(cs) * max(abs(cs), 0.14) if cs else 0.14
            b, h = (BASE, SHADE) if cs * o["f"] > 0 else (BACK, BACK2)
            g = place(o["p"], x, y, q["ang"][t], o["f"], cs)
            if k.min() > 0.999:
                petal_draw(c, g, base=b, shade=h)
            else:
                poly(c, g, F(b) * k, F(h) * k, F(INK) * k, 2.0, 1.0)
