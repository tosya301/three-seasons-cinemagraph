"""这阵大风带走的叶子，四种：

  枫叶    从右往左飞过整个画面，远、中、近三层；风最大的时候最多
  刷子    换外套用的一把叶子：排成一道斜线从她身前扫过，每个像素第一次被叶子盖住的那一刻换成冬天的外套，所以看不见换的那条边
  枝叶    镜头前虚焦的那片枫树：按叶子的形状一片片剪下来吹走，露出后面的天和山
  小叶    远处树上掉下来的碎叶子，树上哪一块秃了就从哪里飞出来
全部由「过渡的第几帧」直接算出位置，任何一帧都能单独画。坐标是成片像素（2880×2168）。
"""

import cv2, numpy as np
from pathlib import Path
from film.to_winter.maple import SHAPES, spin, tile, over
from film.common.strands import paint

W, H = 2880, 2168
F = np.float32
T2 = 2 * np.pi
_k = np.arange(-60, 600)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gust(t):
    return sm(100, 150, t) * (1 - sm(232, 326, t)) * (1 + 0.10 * np.sin(t * 0.13) + 0.06 * np.sin(t * 0.29 + 1))


def on_face(f, r, t0=222, box=(1150, 1440, 1270, 1540)):
    x0, x1, y0, y1 = box
    return any(x0 - r < p[0] < x1 + r and y0 - r < p[1] < y1 + r for p in map(f, range(t0, 322)))  # 会从她脸前飘过吗


FACE = (1338, 1530, 1250, 1398)  # 额头到下巴：换衣服那把叶子一片也不许盖到这里，盖到就是脸上一团黑
_G = np.cumsum(gust(_k))
travel = lambda a, b: np.interp(b, _k, _G) - np.interp(a, _k, _G)  # 从第 a 帧到第 b 帧一共刮了多少风
NIGHT = np.log(F([0.60, 0.44, 0.40]))  # 叶子到了夜里变多暗（BGR）


def tone(L, tint):
    return np.exp(NIGHT * L) * (1 + (F(tint) - 1) * 0.7)


def smear(at, v, dx, dy):
    """顺着飞的方向抹开一点：快门没关上的那一小段路。"""
    L = float(np.hypot(dx, dy))
    if L < 2.5:
        return at, v
    r = int(np.ceil(L / 2)) + 1
    k = np.zeros((2 * r + 1, 2 * r + 1), F)
    for u in np.linspace(-0.5, 0.5, int(L * 2) + 3):
        x, y = r + u * dx, r + u * dy
        i, j = int(x), int(y)
        a, b = x - i, y - j
        k[j, i] += (1 - a) * (1 - b)
        k[j, min(i + 1, 2 * r)] += a * (1 - b)
        k[min(j + 1, 2 * r), i] += (1 - a) * b
        k[min(j + 1, 2 * r), min(i + 1, 2 * r)] += a * b
    return (at[0] - r, at[1] - r), cv2.filter2D(
        cv2.copyMakeBorder(v, r, r, r, r, cv2.BORDER_CONSTANT), -1, k / k.sum(), borderType=cv2.BORDER_CONSTANT
    )


class Leaves:
    KIND = {
        "远": dict(n=120, size=(8, 17), sp=(0.34, 0.5), y=(260, 1700), blur=(0, 0)),
        "中后": dict(n=64, size=(20, 40), sp=(0.62, 0.95), y=(120, 2050), blur=(0, 0)),
        "中前": dict(n=44, size=(34, 66), sp=(0.95, 1.35), y=(60, 2200), blur=(0, 1.5)),
        "近": dict(n=20, size=(120, 200), sp=(1.7, 2.3), y=(-60, 2260), blur=(9, 19)),
    }

    def __init__(s, seed=3):
        r = np.random.default_rng(seed)
        s.it = {k: [] for k in s.KIND}
        inks = ["橙", "橙", "红", "黄", "褐", "金"]
        for k, q in s.KIND.items():
            for i in range(q["n"]):
                u = lambda v: float(r.uniform(*v))
                sz = u(q["size"])
                t0 = 104 + 134 * (r.beta(2.1, 1.7) if k != "近" else r.beta(2.6, 2.2))
                s.it[k].append(
                    dict(
                        t0=t0,
                        y=u(q["y"]) - 120,
                        x=W + sz * 1.3 + r.uniform(0, 260),
                        size=sz,
                        sp=u(q["sp"]),
                        blur=u(q["blur"]),
                        ink=inks[r.integers(6)],
                        k=int(r.integers(6)),
                        v=(5.5, r.uniform(22, 27)),
                        fall=r.uniform(0.9, 2.3),
                        am=r.uniform(14, 60) * sz**0.25 / 2,
                        om=r.uniform(0.035, 0.075),
                        ph=r.uniform(0, T2),
                        w=(r.uniform(-0.16, 0.16), r.uniform(-0.13, 0.13), r.uniform(-0.07, 0.07)),
                        a0=r.uniform(-1, 1, 3) * [1.2, 1.1, 3.1],
                        end=9999.0 if k != "远" else r.uniform(250, 340),
                    )
                )
                if k != "远":  # 都要在雪下大之前飞出画面，不在半空里淡掉
                    o = s.it[k][-1]
                    while s.pose(o, 318)[0] > -sz * 1.3 - o["blur"] * 3:
                        o["t0"] = max(o["t0"] - 6, 104.0)
                        o["sp"] *= 1.04 if o["t0"] <= 104 else 1.0
        for o in s.it["近"]:
            a, b, c = o["w"]
            o["w"] = (a * 0.3, b * 0.3, c * 0.7)
            o["a0"] = o["a0"] * [0.5, 0.5, 1]
            o["thin"] = 0.5  # 又近又大又虚的，翻快了会从一条线突然变成一整片
        for k in ("中前", "近"):
            s.it[k] = [o for o in s.it[k] if not on_face(lambda t: s.pose(o, t), o["size"] * 0.8, 104)]

    def pose(s, o, t):
        u = t - o["t0"]
        g = travel(o["t0"], t)
        d = o["v"][0] * u + o["v"][1] * g
        x = o["x"] - o["sp"] * d
        y = o["y"] + o["sp"] * (o["fall"] * u + 0.10 * d) + o["am"] * np.sin(o["om"] * u * 1.2 + o["ph"])
        q = 0.35 * u + 0.8 * g
        R, f = spin(*(a + w * q for a, w in zip(o["a0"], o["w"])), o.get("thin", 0.17))
        return x, y, R, f

    def draw(s, c, t, kinds, col, gain=1.0):
        """画进 c（float32，整幅）。"""
        n = 0
        for k in kinds:
            for o in s.it[k]:
                if not o["t0"] <= t < o["end"]:
                    continue
                p = s.pose(o, t)
                e = o["size"] * 1.2 + o["blur"] * 3
                if not (-e < p[0] < W + e and -e < p[1] < H + e):
                    continue
                q = s.pose(o, t + 0.3)
                at, v = smear(
                    *tile([p], o["size"], o["ink"], o["k"], 1.0, o["blur"], 1.0 if o["size"] < 26 else 1.6),
                    q[0] - p[0],
                    q[1] - p[1],
                )
                v[..., :3] *= col
                over(c, at, v, gain * float(1 - sm(o["end"] - 16, o["end"], t)) if k == "远" else gain)
                n += 1
        return n


class Brush:
    """换外套用的一阵叶子。前面密的一层保证把她的衣服从右到左盖过一遍，周围散着大大小小的，越远越稀。
    每片快慢不同，只在经过她身前的那一刻聚到一起。cover(x0, y0, x1, y1) 返回这一块里每个像素几时第一次被盖住。"""

    TC, XC, V = 214.0, 1400.0, 31.0
    T0, T1 = 142, 306  # 第 TC 帧经过 XC；T0–T1 之外画面里没有它们

    def __init__(s, seed=8):
        r = np.random.default_rng(seed)
        s.it = []
        inks = ["橙", "红", "黄", "褐", "金", "橙"]

        def add(off, y, size, dv, vy, blur):
            s.it.append(
                dict(
                    off=off,
                    y=y,
                    size=size,
                    blur=blur,
                    ink=inks[r.integers(6)],
                    k=int(r.integers(6)),
                    v=s.V * r.uniform(1 - dv, 1 + dv),
                    vy=r.uniform(*vy),
                    ph=r.uniform(0, T2),
                    am=r.uniform(4, 18),
                    w=(r.uniform(-0.09, 0.09), r.uniform(-0.08, 0.08), r.uniform(-0.06, 0.06)),
                    a0=r.uniform(-1, 1, 3) * [0.7, 0.7, 3.1],
                )
            )

        for i in range(58):
            z = r.beta(0.95, 1.1)
            g = 1500 * (z - 0.36)
            add(
                g,
                float(np.clip(r.normal(1640, 460), 420, 2330)),
                r.uniform(26, 92) * (1.25 if r.random() < 0.15 else 1),
                0.30,
                (-3.4, 5.6),
                0.0 if r.random() < 0.72 else r.uniform(2, 6),
            )
        for col, n in enumerate((14, 13, 14, 12)):
            for i in range(n):
                add(
                    col * 84 - 60 + r.uniform(-46, 46),
                    1300 + (i + 0.5 * (col % 2) + r.uniform(-0.2, 0.2)) * (940 / n),
                    r.uniform(80, 128),
                    0.15,
                    (-2.6, 4.2),
                    0.0 if r.random() < 0.7 else r.uniform(2, 4),
                )
        for o in s.it:
            e = o["size"] * 1.3 + o["blur"] * 3 + 14
            b = s.XC + o["off"] + 0.22 * (o["y"] - 1750)
            o["v"] = max(o["v"], (W + e - b) / (s.TC - s.T0), (b + e) / (s.T1 - s.TC))  # 从画面外进来、到画面外去
        s.it = [
            o
            for o in s.it
            if not on_face(lambda t: s.pose(o, t), o["size"] * 0.8, s.T0 if o["size"] < 74 else 222)
            and not on_face(lambda t: s.pose(o, t), o["size"] * 0.86 + o["blur"], s.T0, FACE)
        ]
        s.it.sort(key=lambda o: o["size"] * (1 + 0.1 * o["blur"]))

    def pose(s, o, t):
        u = t - s.TC
        R, f = spin(*(a + w * u for a, w in zip(o["a0"], o["w"])))
        return (
            s.XC + o["off"] + 0.22 * (o["y"] - 1750) - o["v"] * u,
            o["y"] + o["vy"] * u + o["am"] * np.sin(0.11 * u + o["ph"]),
            R,
            f,
        )

    def draw(s, c, t, col):
        for o in s.it:
            p = s.pose(o, t)
            e = o["size"] * 1.2 + o["blur"] * 3 + 12
            if -e < p[0] < W + e and -e < p[1] < H + e:
                q = s.pose(o, t + 0.3)
                at, v = smear(
                    *tile([p], o["size"], o["ink"], o["k"], 1.0, o["blur"], 1.2 if o["size"] < 40 else 1.8),
                    q[0] - p[0],
                    q[1] - p[1],
                )
                v[..., :3] *= col
                over(c, at, v)

    def cover(s, x0, y0, x1, y1):
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=F), np.arange(y0, y1, dtype=F))
        tf = s.TC + (s.XC + 0.22 * (Y - 1750) - X) / s.V
        t1 = np.full((y1 - y0, x1 - x0), 999.0, F)  # tf：最密的那一道什么时候到这里。先飞过去的零星几片不算
        for t in range(184, 262):
            a = np.zeros((y1 - y0, x1 - x0, 3), F)
            hit = np.zeros((y1 - y0, x1 - x0), bool)
            for o in s.it:
                p = s.pose(o, t)
                e = o["size"] * 1.2
                if o["size"] < 60 or not (x0 - e < p[0] < x1 + e):
                    continue
                at, v = tile([p], o["size"], o["ink"], o["k"], 1.0, 0.0, 1.8)
                z = over(a, (at[0] - x0, at[1] - y0), v)
                if z is not None:
                    hit[z[0]] |= z[1] > 0.9
            t1[hit & (t1 > t) & (t >= tf - 0.5) & (t < tf + 11)] = t
        ok = t1 < 900
        a = b = 0  # 叶子没扫到的小缝：跟着旁边的一起换，晚两帧
        for sg, m in ((10, 1), (40, 1e-3), (140, 1e-6)):
            a = a + m * cv2.GaussianBlur(np.where(ok, t1, 0).astype(F), (0, 0), sg)
            b = b + m * cv2.GaussianBlur(ok.astype(F), (0, 0), sg)
        return np.where(ok, t1, a / np.maximum(b, 1e-9) + 2.0), ok


class Canopy:
    """镜头前虚焦的枝叶。src(t) 给出秋天第 t 帧整幅（uint8）。"""

    BOT = 1180
    OUT = 240  # 贴着画面右边的叶子往外多留这么宽，往左飞的时候才没有一条直边
    # 自成一片的叶子整片走，不拆：第几帧松开、没风的时候在哪。原片里这些枝叶会被风吹得左右晃，模板跟着量到的偏移走（sway.npz，measure_sway.py 量的）
    OWN = [
        (143, [(1765, 520), (1785, 440), (1850, 398), (1930, 402), (1955, 438), (2010, 438), (2045, 385), (2110, 365), (2170, 425), (2212, 520), (2200, 595), (2150, 648), (2070, 650), (2010, 692), (1950, 680), (1860, 645), (1832, 600), (1838, 565), (1785, 570)]),
        (112, [(2712, 960), (2880, 960), (2880, 1180), (2712, 1180)]),
        (120, [(2430, 815), (2618, 815), (2622, 960), (2712, 985), (2712, 1180), (2430, 1180)]),
        (129, [(2618, 800), (2880, 800), (2880, 960), (2712, 960), (2700, 978), (2622, 960)]),
        (150, [(850, 205), (925, 185), (1000, 240), (1000, 322), (925, 318), (880, 262)]),
        (158, [(1316, 362), (1340, 235), (1480, 198), (1568, 245), (1532, 352), (1420, 416)]),
        (166, [(985, 0), (1115, 0), (1112, 60), (1062, 122), (995, 112)]),
        (178, [(1086, 80), (1150, 10), (1245, 40), (1235, 122), (1120, 138)]),
        (192, [(975, 232), (1035, 122), (1130, 138), (1232, 122), (1246, 240), (1190, 305), (1080, 345), (1040, 262)]),
        (197, [(290, 70), (380, 18), (470, 50), (486, 135), (400, 195), (310, 150)]),
        (204, [(620, 190), (695, 125), (800, 135), (880, 205), (828, 226), (798, 290), (735, 296), (665, 282)]),
        (211, [(655, 305), (735, 296), (798, 290), (828, 226), (915, 222), (940, 330), (915, 438), (790, 445), (690, 430)]),
        (217, [(418, 200), (445, 105), (520, 95), (612, 130), (632, 215), (520, 212)])
    ]

    def __init__(s, zone, sway, pic=None, seed=12):
        q = dict(np.load(sway))
        box = {
            "左簇": (780, 290), "左上": (330, 65), "左中": (540, 70), "中簇": (1140, 180), "中2": (1445, 280),
            "悬叶": (1985, 530), "光斑1": (2130, 65), "光斑2": (2400, 200), "光斑3": (2660, 75), "右叶": (2630, 1020),
            "右小": (2700, 890)
        }
        g = cv2.GaussianBlur
        s.st = q["左簇"][:, 0]
        s.sd = np.stack(
            [
                np.stack(
                    [
                        g(np.float64(q[n][:, i]).reshape(1, -1), (0, 0), 1.4, borderType=cv2.BORDER_REPLICATE)[0]
                        for i in (1, 2)
                    ],
                    1,
                )
                for n in box
            ],
            1,
        )
        gx, gy = np.meshgrid(np.arange(0, W + 64, 64), np.arange(0, s.BOT + 64, 64))
        w = np.stack([((gx - x) ** 2 + (1.6 * (gy - y)) ** 2 + 90.0**2) ** -1.5 for x, y in box.values()], -1)
        s.sw = w / w.sum(-1, keepdims=True)
        s.zone = zone[: s.BOT].astype(F)
        s.wide = np.pad(s.zone, ((0, 0), (0, s.OUT)), mode="edge")
        s.memo = {}
        s.X, s.Y = np.meshgrid(np.arange(W, dtype=F), np.arange(s.BOT, dtype=F))
        s.lo = np.where(np.arange(s.BOT) > 800, 34.0, 4.0).astype(F)[:, None]
        zone = (zone > 0.5).astype(np.uint8)
        r = np.random.default_rng(seed)
        cv2.GaussianBlur(zone[: s.BOT].astype(F), (0, 0), 14)
        pts = []
        s.it = []
        left = np.ones((s.BOT, W + s.OUT), F)
        own = []
        for tt, q in s.OWN:
            q = [(x + 150 if x == W else x, y) for x, y in q]
            m = np.zeros(left.shape, np.uint8)
            cv2.fillPoly(m, [np.int32(q)], 1)
            m = cv2.GaussianBlur(m.astype(F), (0, 0), 7)
            (a0, b0), (a1, b1) = np.maximum(np.min(q, 0) - 22, 0), np.minimum(np.max(q, 0) + 22, [W + s.OUT, s.BOT])
            z0 = np.s_[b0:b1, a0:a1]
            a = m[z0] * left[z0]
            left[z0] *= 1 - m[z0]
            k = len(own)
            ar = cv2.contourArea(np.float32(q))
            own.append(
                dict(
                    ol=(SHAPES[k % 6][1] @ spin(0.2, -0.25, 2.9 if k == 0 else 1.9 * k)[0].T)
                    * np.clip((ar / 0.8) ** 0.5, 96, 215)
                    + np.mean(q, 0),
                    box=(a0, b0, a1, b1),
                    a=(a * 255).astype(np.uint8),
                    c=np.mean(q, 0),
                    t=tt,
                    vm=r.uniform(34, 44),
                    up=r.uniform(0.05, 0.2),
                    w=r.uniform(-0.03, 0.03),
                    fl=r.uniform(0.04, 0.08),
                    ph=r.uniform(0, T2),
                )
            )
        ys, xs = np.where((zone[: s.BOT : 6, ::6] > 0) & (left[::6, :W:6] > 0.4))
        order = r.permutation(len(ys))
        for i in order:
            p = np.array([xs[i] * 6 + 3, ys[i] * 6 + 3], float)
            if all(np.hypot(*(p - q)) > 104 for q in pts):
                pts.append(p)
        for p in pts:
            sz = r.uniform(150, 215)
            R, _ = spin(r.uniform(-0.5, 0.5), r.uniform(-0.5, 0.5), r.uniform(-3.1, 3.1))
            e = int(sz + 34)
            x0, y0 = int(p[0]) - e, int(p[1]) - e
            m = np.zeros((2 * e, 2 * e), np.uint8)
            ol = (SHAPES[int(r.integers(6))][1] @ R.T) * sz + e
            cv2.fillPoly(m, [np.int32(np.rint(ol * 16))], 255, cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(cv2.dilate(m, np.ones((15, 15), np.uint8)).astype(F) / 255, (0, 0), 8)
            a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + 2 * e, W + s.OUT), min(y0 + 2 * e, s.BOT)
            m = m[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0]
            q = left[b0:b1, a0:a1]
            a = m * q
            if a[:, : W - a0].sum() < 2500:
                continue
            q *= 1 - m
            s.it.append(
                dict(
                    ol=ol - e + p,
                    box=(a0, b0, a1, b1),
                    a=(a * 255).astype(np.uint8),
                    c=p,
                    full=float(m.sum()),
                    key=0.17 * r.random() + 0.63 * (1 - p[0] / W) + 0.20 * (1 - p[1] / 700),
                    vm=r.uniform(34, 56),
                    up=r.uniform(0.12, 0.42),
                    w=r.uniform(-0.045, 0.045),
                    fl=r.uniform(0.03, 0.11),
                    ph=r.uniform(0, T2),
                )
            )
        o = np.argsort(np.argsort([q["key"] for q in s.it]))
        n = len(o)
        [q.update(t=98 + 128 * (o[i] / n) ** 0.9) for i, q in enumerate(s.it)]
        s.it += own
        s.left = left
        s.pic = {}
        if pic is None:
            return
        s.tidy(s.leafy(np.pad(pic[: s.BOT], ((0, 0), (0, s.OUT), (0, 0)), mode="reflect"), s.wide))
        left = s.left
        # 几片叶子之间漏掉的碎块：跟着最近的那一片走，不然会孤零零留在天上
        n, lb, st, ce = cv2.connectedComponentsWithStats(
            ((left[:, :W] > 0.25) & (s.leafy(pic[: s.BOT], s.zone) > 0.3)).astype(np.uint8)
        )
        old = list(s.it)
        lb = np.pad(lb, ((0, 0), (0, s.OUT)), mode="edge")  # 贴着画面右边的，往画外多带一截
        for i in range(1, n):
            x, y, w, h, k = (int(v) for v in st[i])
            if k < 160 or not (
                ce[i][1] < 330 or ce[i][0] > 2300 and ce[i][1] < 430 or ce[i][0] > 2640 and ce[i][1] < 800
            ):
                continue  # 再往下的暖色是对岸的树，不是叶子
            q = min(old, key=lambda q: np.hypot(*(q["c"] - ce[i])) - 0.25 * (q["box"][2] - q["box"][0]))
            a0, b0, a1, b1 = (
                max(x - 26, 0),
                max(y - 26, 0),
                W + s.OUT if x + w >= W - 2 else min(x + w + 26, W),
                min(y + h + 26, s.BOT),
            )
            m = cv2.GaussianBlur(
                cv2.dilate((lb[b0:b1, a0:a1] == i).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(F), (0, 0), 6
            )
            z0 = left[b0:b1, a0:a1]
            a = m * z0
            z0 *= 1 - m
            s.it.append(
                {
                    **{k: q[k] for k in ("vm", "up", "w", "fl", "ph")},
                    "box": (a0, b0, a1, b1),
                    "a": (a * 255).astype(np.uint8),
                    "c": np.array(ce[i]),
                    "t": q["t"] + r.uniform(-1, 2),
                }
            )
        s.when()

    def when(s):
        """没有归到哪片叶子的地方（叶子之间的虚边、远山）：周围的叶子几时飞走，它就几时换成后面的景。"""
        a = np.zeros((s.BOT, W + s.OUT), F)
        b = a.copy()
        for q in s.it:
            x0, y0, x1, y1 = q["box"]
            v = q["a"].astype(F) / 255
            a[y0:y1, x0:x1] += v
            b[y0:y1, x0:x1] += v * q["t"]
        a, b = (cv2.resize(v, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA) for v in (a, b))
        f = lambda v: sum(k * cv2.GaussianBlur(v, (0, 0), g) for k, g in ((1, 7), (1e-3, 20), (1e-6, 60)))
        s.tl = cv2.resize(f(b) / f(a), (W + s.OUT, s.BOT), interpolation=cv2.INTER_LINEAR)[:, :W]

    def tidy(s, lf, least=0.5, reach=52):
        """一片叠一片地剪，后剪的只剩细条和碎角。单独飞走的话，树冠里先裂出锯齿缝，半空里留着碎块。看得见的面积不到一片叶子 least 的，按远近分给旁边的整片，一起飞。"""

        def see(q):
            x0, y0, x1, y1 = q["box"]
            return float((q["a"].astype(F) / 255 * lf[y0:y1, x0:x1]).sum()) / q["full"]

        bad = [i for i, q in enumerate(s.it) if "full" in q and see(q) < least]
        near = cv2.dilate((lf > 0.1).astype(np.uint8), np.ones((19, 19), np.uint8))
        R = s.left * (s.wide > 0.02) * near  # 只收有叶子的地方，空的山不收
        for i in bad:
            x0, y0, x1, y1 = s.it[i]["box"]
            R[y0:y1, x0:x1] += s.it[i]["a"].astype(F) / 255
        s.it = [q for i, q in enumerate(s.it) if i not in set(bad)]
        s.merged = len(bad)
        tot = np.zeros(R.shape, F)
        w = []
        for q in s.it:
            x0, y0, x1, y1 = q["box"]
            a0, b0, a1, b1 = (
                max(x0 - reach, 0),
                max(y0 - reach, 0),
                min(x1 + reach, R.shape[1]),
                min(y1 + reach, R.shape[0]),
            )
            a = np.zeros((b1 - b0, a1 - a0), F)
            a[y0 - b0 : y1 - b0, x0 - a0 : x1 - a0] = q["a"].astype(F) / 255
            g = cv2.GaussianBlur(a, (0, 0), 15) ** 5
            g[g < 1e-7] = 0
            tot[b0:b1, a0:a1] += g
            w.append((a, g, (a0, b0, a1, b1)))
        for q, (a, g, b) in zip(s.it, w):
            z = np.s_[b[1] : b[3], b[0] : b[2]]
            q["a"] = np.uint8(
                np.clip(cv2.GaussianBlur(a + np.minimum(R[z], 1) * g / np.maximum(tot[z], 1e-9), (0, 0), 7), 0, 1)
                * 255
            )
            q["box"] = b  # 虚焦的叶子边是软的；大家用同一个模糊，加起来还是正好盖满
        s.left = cv2.GaussianBlur(np.maximum(R * (tot <= 0), s.left * (1 - near)), (0, 0), 7)

    def field(s, t):
        d = np.stack([[np.interp(t, s.st, s.sd[:, i, k]) for i in range(s.sd.shape[1])] for k in (0, 1)], 1)
        return (s.sw @ d).astype(F)  # 每 64 像素一个点

    def shift(s, p, t):
        f = s.field(t)
        x, y = np.clip(p[0] / 64, 0, f.shape[1] - 1.01), np.clip(p[1] / 64, 0, f.shape[0] - 1.01)
        return cv2.remap(f, F([[x]]), F([[y]]), cv2.INTER_LINEAR)[0, 0]

    def maps(s, t):
        """这一帧的画面坐标 → 没风时的坐标。"""
        if t not in s.memo:
            f = s.field(t)
            d = cv2.remap(f, s.X / 64, s.Y / 64, cv2.INTER_LINEAR)
            s.memo = {t: (s.X - d[..., 0], s.Y - d[..., 1])}
        return s.memo[t]

    def area(s, t):
        return cv2.remap(s.zone, *s.maps(t), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def leafy(s, v, zone, y0=0):
        """这一块画面里哪些是枝叶（暖色的、深褐的、逆光的圆光斑），哪些是后面的远山。"""
        v = cv2.GaussianBlur(v.astype(F), (0, 0), 2.0)
        w = v[..., 2] - v[..., 0]
        lo = s.lo[y0 : y0 + len(v)]
        return (
            np.clip(np.maximum(sm(lo, lo + 30, w), (1 - sm(92, 124, v.max(2))) * sm(-6, 4, w) * (lo < 10)), 0, 1)
            * zone
        )

    @staticmethod
    def low(t):
        return float(sm(112, 168, t))  # 太阳落下去多少

    def dull(s, v, a, rim=None):
        """太阳下去以后，叶子上不该还有逆光的白光斑和浅色的边：换成旁边叶子自己的颜色。rim：飞起来的叶子，虚边里混着身后的山，也换掉。"""
        v = v.astype(F)
        w = v[..., 2] - v[..., 0]
        t = v.max(2)
        p = sm(150, 184, t) * (1 - sm(0.55, 0.69, w / np.maximum(t, 1)))
        p = (
            p
            if rim is None
            else np.maximum(
                np.maximum(p, 1 - sm(0.55, 0.97, rim)), (1 - sm(0.32, 0.5, w / np.maximum(t, 1))) * sm(88, 120, t)
            )
        )
        h, l = v.shape[:2]
        q = lambda z: cv2.resize(z, (max(l // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
        b = lambda z, r: cv2.GaussianBlur(z, (0, 0), r / 4)

        def fill(p):
            g = (a * (1.001 - p))[..., None]
            x, y = q(v * g), q(g[..., 0])
            m = x.sum((0, 1)) / max(float(y.sum()), 1e-3)
            return cv2.resize(
                (b(x, 12) + 1e-3 * b(x, 48) + 1e-6 * m) / (b(y, 12) + 1e-3 * b(y, 48) + 1e-6)[..., None],
                (l, h),
                interpolation=cv2.INTER_LINEAR,
            )

        f = fill(p)
        for _ in range(0 if rim is None else 2):
            k = f.max(2)
            p = np.maximum(p, sm(0.02, 0.09, (f[..., 2] - f[..., 0]) / np.maximum(k, 1) - w / np.maximum(t, 1)))
            f = fill(p)  # 比旁边叶子自己的颜色浅的，也算混了背景：不换干净的话，叶子里会留一圈浅线
        p = cv2.GaussianBlur(p, (0, 0), 2)[..., None]
        return v * (1 - p) + f * p

    def gone(s, t, k=8.0):
        """已经被吹走的地方（0–1），只算画面上半截。k：几帧换完。叶子一松开就透出天来，边上会有一圈细白线，像剪纸，所以晚几帧慢慢透。"""
        g = s.left[:, :W] * sm(-2, 16, t - s.tl)
        for q in s.it:
            if t >= q["t"]:
                x0, y0, x1, y1 = q["box"]
                x1 = min(x1, W)
                g[y0:y1, x0:x1] += q["a"][:, : x1 - x0].astype(F) / 255 * float(sm(-1, k, t - q["t"]))
        g[:, -4:] = g[:, -5:-4]
        return cv2.remap(np.minimum(g * 1.08, 1), *s.maps(t), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def cutout(s, q, src):
        """一片叶子的小图。p0 是它还在枝头的样子（预乘），边上多让出一圈，刚松开的时候和周围严丝合缝；col 是它自己的颜色，铺满整块；
        d0、d1 是“离轮廓多远”，从枝头剪下来的形状和完整的枫叶轮廓，飞起来的十几帧里从前一个长成后一个。碎边没有 d1，走几步就缩没了。"""
        x0, y0, x1, y1 = q["box"]
        sx, sy = q["s"]
        v = cv2.copyMakeBorder(src(int(q["t"])), 260, 260, 260, 260, cv2.BORDER_REFLECT_101)[
            y0 + sy + 260 : y1 + sy + 260, x0 + sx + 260 : x1 + sx + 260
        ].copy()
        lf = s.leafy(v, s.wide[y0:y1, x0:x1], y0)
        own = q["a"].astype(F) / 255
        a = own * lf
        g = cv2.GaussianBlur(v.astype(F), (0, 0), 2)
        k = g.max(2)
        a = a * sm(
            0.03,
            0.16,
            cv2.GaussianBlur(
                a * np.maximum(sm(0.34, 0.5, (g[..., 2] - g[..., 0]) / np.maximum(k, 1)), 1 - sm(80, 110, k)),
                (0, 0),
                13,
            ),
        )
        d = s.dull(v, a, lf)
        lo = s.low(q["t"])
        wide = cv2.GaussianBlur(cv2.dilate((own > 0.04).astype(F), np.ones((9, 9), np.uint8)), (0, 0), 3) * lf
        p0 = np.dstack([(v * (1 - lo) + d * lo) * wide[..., None], wide * 255]).astype(F)
        dist = lambda m: (
            cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            - cv2.distanceTransform((m <= 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        )
        rim = sm(0.3, 0.9, a)
        col = s.dull(v, a, np.minimum(lf, rim))
        d0 = np.clip(dist(a), -60, 60)  # 不是它自己的地方（邻居、背景）一律换成它自己的颜色
        if "ol" not in q:
            return p0, col, d0, None
        m = np.zeros(own.shape, np.uint8)
        cv2.fillPoly(m, [np.int32(np.rint((q["ol"] - [x0, y0]) * 16))], 255, cv2.LINE_AA, 4)
        return p0, col, d0, np.clip(dist(m / 255.0) + 4, -60, 60)

    @staticmethod
    def grown(pic, u):
        """松开 u 帧以后的小图（预乘）。"""
        p0, col, d0, d1 = pic
        if d1 is None:
            if u >= 12:
                return None
            d = d0 - 46 * float(sm(0, 12, u))
        else:
            k = float(sm(1, 14, u))
            d = d0 * (1 - k) + d1 * k
        a = sm(-10, 10, d).astype(F)
        v = np.dstack([col * a[..., None], a * 255]).astype(F)
        k = float(sm(-1, 2, u))
        return v if k >= 1 else p0 * (1 - k) + v * k

    def draw(s, c, t, src, col):
        for i, q in enumerate(s.it):
            u = t - q["t"]
            if u < 0:
                continue
            if "s" not in q:
                q["s"] = np.rint(s.shift(q["c"], int(q["t"]))).astype(int)
            d = lambda u: q["vm"] * (u - 15 * (1 - np.exp(-u / 15)))
            x0, y0, x1, y1 = q["box"]
            cx, cy = q["c"] + q["s"]
            sx, sy = q["s"]
            if cx - d(u) + 260 < 0 or cy - q["up"] * d(u) + 260 < 0:
                continue
            if i not in s.pic:
                s.pic[i] = s.cutout(q, src)

            def M(u):
                e = 1 - np.exp(-u / 15)
                th = q["w"] * u * e
                k = 1 + 0.007 * u
                f = 0.64 + 0.36 * np.cos(q["fl"] * u * e + q["ph"] * e * 0.3)
                A = np.array([[np.cos(th), -np.sin(th) * f], [np.sin(th), np.cos(th) * f]]) * k
                z = np.array([cx - d(u), cy - q["up"] * d(u) + 7 * np.sin(0.09 * u + q["ph"]) * e])
                return np.c_[A, z - A @ np.array([cx - sx - x0, cy - sy - y0])]

            m0 = M(u)
            cr = np.array([[0, 0, 1], [x1 - x0, 0, 1], [0, y1 - y0, 1], [x1 - x0, y1 - y0, 1]]) @ m0.T
            a, b = np.floor(cr.min(0) - 26).astype(int)
            a2, b2 = np.ceil(cr.max(0) + 4).astype(int)
            a, b, a2, b2 = max(a, 0), max(b, 0), min(a2, W), min(b2, H)
            if a2 - a < 2 or b2 - b < 2:
                continue
            pic = s.grown(s.pic[i], min(u, 14))
            if pic is None:
                continue
            m = int(np.clip((d(u + 0.5) - d(u)) / 8, 1, 4))
            v = (
                sum(
                    cv2.warpAffine(
                        pic, M(u + 0.5 * j / m) - [[0, 0, a], [0, 0, b]], (a2 - a, b2 - b), flags=cv2.INTER_LINEAR
                    )
                    for j in range(m)
                )
                / m
            )
            v[..., :3] *= col
            over(c, (a, b), v)


class Bits:
    """树上掉下来的碎叶子。when：每个像素几时落叶；pic：秋天第 0 帧。
    1500 片各在哪、多大、怎么飘，排好以后存在 loose_leaves.npy：改别处不会让它们重新排一遍。那个位置已经不是树叶的（比如换过的灯杆）就不掉。"""

    def __init__(s, when, tree, pic):
        q = np.load(Path(__file__).with_name("loose_leaves.npy"))
        i = q[:, 1].astype(int), q[:, 0].astype(int)
        on = (tree[i] > 0) & (pic[i][:, 2].astype(int) - pic[i][:, 0] > 34)
        q, i = q[on], (i[0][on], i[1][on])
        s.x, s.y, dt, s.sz, s.sp, s.ph, s.om, s.w, s.fall, s.life = q.T
        s.t0 = when[i].astype(float) + dt
        s.c = np.clip(pic[i].astype(F) * 1.06, 0, 255)

    def draw(s, c, t, col):
        u = t - s.t0
        on = np.where((u >= 0) & (u < s.life))[0]
        k = np.array([[0, -1], [0.52, -0.25], [0.34, 0.55], [0, 0.95], [-0.34, 0.55], [-0.52, -0.25]])
        for i in on:
            g = travel(s.t0[i], t)
            x = s.x[i] - s.sp[i] * (4 * u[i] + 30 * g)
            y = (
                s.y[i]
                + s.sp[i] * s.fall[i] * (1.5 * u[i] + 2 * g)
                + 9 * np.sin(s.om[i] * u[i] + s.ph[i]) * sm(0, 20, u[i])
            )
            z = s.sz[i]
            if x < -20 or y > H + 20:
                continue
            a = s.ph[i] + s.w[i] * u[i]
            f = np.cos(s.om[i] * 2.3 * u[i] + s.ph[i])
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([0.35 + 0.65 * abs(f), 1.0])
            p = k @ R.T * z
            e = int(z + 3)
            x0, y0 = int(x) - e, int(y) - e
            im = np.zeros((2 * e + 1, 2 * e + 1, 4), F)
            paint(im, p + [x - x0, y - y0], np.r_[s.c[i] * col * (0.88 + 0.2 * f), 255.0].astype(np.float64))
            over(c, (x0, y0), im, float(sm(0, 3, u[i]) * (1 - sm(0.72, 1, u[i] / s.life[i]))))
        return len(on)
