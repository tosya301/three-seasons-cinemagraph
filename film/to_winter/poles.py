"""五根灯杆。镜头一直不动，同一根杆子从头到尾是同一个形状，换季只换光。

右边那根（3 号）在两张图里都是上细下粗、中间错开一截、两截两个颜色：重做成一条直线，均匀变粗，一个颜色到底，样子照右下那根（5 号）。
  秋天：Poles.day(画面)             就地把五根杆子换掉；飘过杆子前面的枫叶、长在杆子前面的叶子仍旧在前面
  冬天：night3(画面, 从第几行开始)  就地把 3 号换掉；别的四根不动
  过渡：Poles.draw(画面, …)         杆子单独一层：整根一起从白天的颜色走到没开灯的夜里，灯亮了整根一起换成冬天那张画

用法：python -m film.to_winter.poles      冬天那 14 秒只有 3 号杆子周围一小条要换：逐帧重新合成那一条，写 work/to_winter/冬杆.npy，join.py 贴上去
"""

import cv2, numpy as np
from pathlib import Path
from film.common.files import WORK

F = np.float32


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def line(y, q, j=1):
    return np.interp(y, [p[0] for p in q], [p[j] for p in q]).astype(F)[:, None]


# 每根杆子（画面坐标，像素 i 占 i 到 i+1）：L、R 是左右两条边，照冬天量的；S 是灯照出来的那条亮线（左、右边）
# cut 是旧杆子连同它的虚边占到哪里（左、右）：这一段扔掉，外侧的背景往里拉过来补上
POLE = [
    dict(top=808, end=1631, L=[(806, 646.2), (880, 646), (920, 645.2), (1000, 645), (1380, 645), (1440, 646), (1640, 646)], R=[(806, 660), (880, 660), (920, 661), (1000, 661.6), (1050, 662), (1640, 662)], S=[(806, 649, 657), (880, 650, 656.8), (960, 651, 655.8), (1050, 651.9, 654.7), (1210, 652.7, 653.5)], cut=[(800, 639.5, 659), (890, 639.5, 659), (925, 642, 660), (960, 643, 661), (1030, 646, 661), (1375, 646.6, 661), (1376, 646.6, 667.6), (1640, 647, 667.6)]),
    dict(top=1164, end=1631, L=[(1160, 616.8), (1184, 616.8), (1187, 620.6), (1240, 620.2), (1320, 620), (1400, 620.2), (1440, 619.5), (1500, 618.6), (1540, 618), (1580, 617), (1640, 616.6)], R=[(1160, 632.6), (1200, 632.6), (1240, 632), (1280, 631), (1320, 630), (1440, 630), (1500, 629), (1640, 629)], S=[(1164, 624.4, 629.8), (1200, 624.7, 628.5), (1240, 624.6, 627.7), (1310, 625.2, 625.9)], cut=[(1160, 630, 618), (1640, 630, 618)]),
    dict(top=1539, end=2012, L=[(1539, 2597.6), (1936, 2580.8), (1975, 2579.4), (2012, 2578)], R=[(1539, 2608.7), (1936, 2600.8), (1960, 2599.4), (2012, 2598.4)], S=None, cut=[(1539, 2593, 2611), (1560, 2592.5, 2610), (1600, 2591, 2608), (1640, 2587.5, 2607.5), (1650, 2583, 2610.5), (1690, 2582, 2610.5), (1720, 2580.5, 2610), (1760, 2580, 2608.2), (1800, 2581.5, 2606.5), (1850, 2582, 2605.6), (1885, 2583, 2604), (1902, 2584, 2604.6), (1922, 2584, 2602.4), (1936, 2584, 2599), (2012, 2584, 2596)]),
    dict(top=1597, end=1692, L=[(1597, 2112), (1692, 2112)], R=[(1597, 2119), (1692, 2119)], S=None, cut=[(1597, 2116, 2116), (1692, 2116, 2116)]),
    dict(top=1897, end=2168, L=[(1897, 2782), (1910, 2782), (1940, 2779.4), (1980, 2776.7), (2040, 2774.4), (2064, 2772.2), (2100, 2770), (2168, 2766.6)], R=[(1897, 2793), (1920, 2793), (1940, 2791.8), (1980, 2790), (2040, 2787.6), (2064, 2787.8), (2100, 2785.4), (2130, 2783.4), (2168, 2781.6)], S=None, cut=[(1897, 2782, 2794), (1960, 2777, 2792), (2080, 2770, 2789.5), (2168, 2766, 2785.5)])
]
PULL = (60, 40)  # 左、右两侧各有多宽的背景参加往里拉
# 长在杆子前面的东西（框、看什么、多少算是）：暖 = 红比蓝多多少，亮 = 最亮的一路，红 = 红色那一路；最后一个数是 1 的，往下遇到叶子以后，再下面全算在杆子前面（灌木）
FRONT = [
    [((650, 1348, 682, 1376), "亮", 112, 0)],
    [((612, 1430, 650, 1494), "暖", 26, 0), ((612, 1526, 650, 1580), "暖", 26, 0)],
    [((2560, 1952, 2625, 2012), "暖", 34, 1)], [((2100, 1676, 2140, 1700), "红", 92, 0)], []
]


class Pole:
    """一根杆子在它那一小块里的形状：a 盖住多少，strip 右边那条暗边，line 亮线。先画成八倍宽再缩回来，边缘才平顺。"""

    def __init__(s, i):
        q = POLE[i]
        s.y0, s.y1 = q["top"], q["end"]
        yy = np.arange(s.y0, s.y1) + 0.5
        l, r, c0, c1 = line(yy, q["L"]), line(yy, q["R"]), line(yy, q["cut"]), line(yy, q["cut"], 2)
        s.x0, s.x1 = int(min(l.min(), c0.min())) - PULL[0] - 4, int(max(r.max(), c1.max())) + PULL[1] + 4
        k = 8
        w, h = s.x1 - s.x0, s.y1 - s.y0
        x = (np.arange(w * k, dtype=F)[None] + 0.5) / k + s.x0
        low = lambda v: cv2.GaussianBlur(cv2.resize(v.astype(F), (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.62)
        on = lambda a, b: np.clip((x - a) * k + 0.5, 0, 1) * np.clip((b - x) * k + 0.5, 0, 1)
        s.a = low(on(l, r))
        s.strip = low(on(r - (r - l) * 0.27, r + 3))
        s.z = np.s_[s.y0 : s.y1, s.x0 : s.x1]
        s.y = yy[:, None].astype(F)
        s.line = (
            low(on(line(yy, q["S"]), line(yy, q["S"], 2))) * (1 - sm(q["S"][-1][0] - 90, q["S"][-1][0], s.y))
            if q["S"]
            else 0 * s.a
        )
        X = np.arange(s.x0, s.x1, dtype=F)[None] + 0.5
        a, b = PULL
        g = np.maximum(l + 1 - c0, 0)
        u = np.clip((X - c0 + a) / (a + g), 0, 1)
        m = np.where(X < l + 1, X - g * u**1.4, np.minimum(X, c0))
        g = np.maximum(c1 - r + 1, 0)
        u = np.clip((c1 + b - X) / (b + g), 0, 1)
        m = np.where(X > r - 1, X + g * u**1.4, m)
        s.mx = (m - 0.5 - s.x0).astype(F)
        s.my = np.repeat(np.arange(h, dtype=F)[:, None], w, 1)
        s.moved = np.abs(m - X) > 0.02
        s.front = [
            (np.s_[max(b - s.y0, 0) : d - s.y0, max(a - s.x0, 0) : c - s.x0], *z) for (a, b, c, d), *z in FRONT[i]
        ]

    def pull(s, v):
        return np.where(
            s.moved[..., None], cv2.remap(v, s.mx, s.my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), v
        )

    def ahead(s, v):
        """每个像素被长在杆子前面的叶子、光点挡住多少。"""
        k = np.zeros(v.shape[:2], F)
        for z, how, a, low in s.front:
            q = v[z]
            m = ((q[..., 2] - q[..., 0] if how == "暖" else q.max(2) if how == "亮" else q[..., 2]) > a).astype(F)
            if low:
                m = np.maximum.accumulate(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 0)
            k[z] = np.clip(
                cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 0.9) * 1.1, 0, 1
            )  # 连叶子的描边一起留在前面
        return k


# 3 号夜里的颜色，从灯底往下（行，RGB）：灯照着的一小段是棕色，往下是和 5 号一样的近黑
NIGHT = [
    (1539, 0x7A, 0x62, 0x46), (1545, 0x70, 0x5A, 0x40), (1551, 0x68, 0x53, 0x3B), (1557, 0x58, 0x4A, 0x39),
    (1566, 0x3E, 0x39, 0x33), (1580, 0x1F, 0x25, 0x27), (1600, 0x0E, 0x18, 0x1E), (1640, 0x0F, 0x1B, 0x22),
    (1720, 0x13, 0x1D, 0x25), (1820, 0x15, 0x1D, 0x23), (1890, 0x18, 0x1C, 0x20), (1930, 0x1B, 0x1F, 0x21),
    (2012, 0x1A, 0x1D, 0x1E)
]
KEEP = (1922, 1936)  # 再往下是灌木里那一截：前面有树枝，形状和颜色都对，不动
_P = {}


def pole(i):
    return _P.get(i) or _P.setdefault(i, Pole(i))


def ramp(y, q):
    return np.stack([np.interp(y, [p[0] for p in q], [p[c] for p in q]) for c in (3, 2, 1)], -1).astype(F)


def night3(f, y0=0):
    """冬天的画面（底图从第 0 行开始，海面从第 744 行开始）：3 号杆子重画。就地改。"""
    p = pole(2)
    a, b = max(p.y0, y0), min(p.y1, y0 + len(f))
    z = f[a - y0 : b - y0, p.x0 : p.x1]
    if b <= a:
        return f
    j = np.s_[a - p.y0 : b - p.y0]
    full = np.zeros((p.y1 - p.y0, p.x1 - p.x0, 3), F)
    full[j] = z
    c = ramp(p.y[:, 0], NIGHT)[:, None]
    c = c * (1 - p.strip[..., None] * (1 - F([0.60, 0.68, 0.74])) * sm(1552, 1580, p.y)[..., None])
    m = p.a[..., None]
    k = (1 - sm(*KEEP, p.y))[..., None]
    v = full * (1 - k) + (p.pull(full) * (1 - m) + c * m) * k
    z[:] = np.clip(np.rint(v[j]), 0, 255).astype(np.uint8)
    return f


class Poles:
    """秋天的五根。S 是 work 目录，ink、sun 是五盏灯灯框的深色、受光的亮色（BGR）。"""

    def __init__(s, S, ink, sun):
        S = Path(S)
        f = S / "to_winter/灯杆.npy"
        s.p = [pole(i) for i in range(5)]
        if not f.exists():
            o = np.load(S / "autumn/原片.npy", mmap_mode="r")
            np.save(
                f,
                np.array(
                    [np.median(np.stack([o[t][p.z] for t in range(0, len(o), 8)]), 0).astype(F) for p in s.p],
                    dtype=object,
                ),
                allow_pickle=True,
            )
        s.med = np.load(f, allow_pickle=True)
        s.c = [day_colour(p, F(a), F(b)) for p, a, b in zip(s.p, ink, sun)]

    def night(s, P, on, base):
        """过渡要用的。P 是冬天的底图，on 是五盏灯各在第几帧亮，base 是五盏灯的灯底各到第几行。没开灯时的颜色：冬天那根去掉灯照亮的部分。"""
        s.on = on
        s.off = [np.maximum(np.minimum(P[p.z].astype(F), DIM), 2) for p in s.p]
        s.below = [sm(b - 1, b + 2, p.y) for p, b in zip(s.p, base)]
        s.veil = [np.zeros(p.a.shape, F) for p in s.p]
        for p, k, q in zip(s.p, s.veil, VEIL):
            for a, b in q[-1:] if len(q) < 3 else q:
                z = np.s_[a - p.y0 : b - p.y0]
                k[z] = sm(14, 40, (P[p.z][z].astype(F) - DIM).max(2))

    def draw(s, c, t, L, tint, h, P, rest):
        """盖在换好光的背景 c 上（就地改）。h 是这一帧秋天那边挡在杆子前面的东西；P 是冬天的底图，灯亮以前用不到；rest 是整幅已经换成冬天多少。"""
        q = float(sm(200, 240, t))
        for i, p in enumerate(s.p):
            z = c[p.z]
            u = float(np.clip((t - s.on[i]) / 12, 0, 1))
            u *= 2 - u
            v = np.exp((1 - L) * np.log(np.maximum(s.c[i], 2)) + L * np.log(s.off[i]))
            if u > 0:
                w = P[p.z].astype(F)
                for a, b in VEIL[i]:
                    r = np.s_[a - p.y0 : b - p.y0]
                    w[r] = w[r] * rest + np.minimum(w[r], DIM) * (
                        1 - rest
                    )  # 前面有雪枝的那几段：雪还没积上，先别把枝条的亮边画到杆子上
                v = v * (1 - u) + w * u
            v = v * tint
            k = np.maximum(h[i][..., 0] * (1 - q), s.veil[i] * q)
            for a, b in VEIL[i]:
                r = np.s_[a - p.y0 : b - p.y0]
                k[r] = np.maximum(k[r], sm(14, 40, (z[r] - v[r]).max(2)))
            m = (p.a * s.below[i] * (1 - k))[..., None]
            z[:] = z * (1 - m) + v * m

    def day(s, f):
        s.h = []
        for p, med, c in zip(s.p, s.med, s.c):
            z = f[p.z]
            v = z.astype(F)
            k, q = leaf(v, med, p.a)
            h = p.ahead(v)[..., None]
            s.h.append(h)
            m = p.a[..., None]
            bg = p.pull(v)
            if k is not None:
                k, q = k[..., None], q[..., None]
                bg = bg * (1 - q) + v * q
                c = c * (1 - k) + np.clip(
                    v - med * (1 - k), 0, 255 * k
                )  # 杆子上：叶子盖在杆子前面；杆子两边：有叶子的地方不拉伸，叶子才接得上
            w = (bg * (1 - m) + c * m) * (1 - h) + v * h
            z[:] = np.clip(np.rint(w), 0, 255).astype(np.uint8)
        return f


DIM = F([39, 32, 24])  # 夜里没被灯照到的杆子最亮到这里（BGR）
VEIL = [
    [(1348, 1376), (1600, 1631)], [(1430, 1494), (1526, 1580), (1600, 1631)], [(1886, 2012)], [(1676, 1692)], []
]  # 每根杆子哪几段前面有东西（光点、叶子、枝条、墙头的雪）：那几段里比杆子亮的像素都在杆子前面
SEA = F([78, 60, 34])  # 几根杆子往下都慢慢靠到同一个深蓝（BGR），不会一根青一根紫


def day_colour(p, ink, sun):
    """白天的颜色：上头和灯框一样，往下靠到同一个深蓝；右边一条暗边；灯照的那条线，白天是一道淡淡的天光。"""
    y = p.y
    k = sm(y[0], y[0] + 90, y)[..., None] * 0.5
    c = ink * (1 - k) + SEA * k
    c = np.repeat(c, p.a.shape[1], 1)
    c = c * (1 - 0.34 * p.strip[..., None])
    l = 0.30 * p.line[..., None]
    return (c * (1 - l) + (sun * 0.55 + F([190, 186, 168]) * 0.45) * l).astype(F)


def leaf(v, med, on):
    """杆子前面有没有飘过的枫叶：没有返回 (None, None)，有就返回（杆子上每个像素被叶子盖住多少，杆子两边哪里是这片叶子）。只看杆子上的像素有没有从深色变成橙色，旁边的树叶晃动不算。"""
    b, r = v[..., 0], v[..., 2]
    d = v - med
    hot = (
        (r - b > 34) & (np.abs(d).max(2) > 24) & (med.max(2) < 128) & (med[..., 2] - med[..., 0] < 26) & (on > 0.3)
    ).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if hot.sum() < 14:
        return None, None
    g = lambda u, n: cv2.GaussianBlur(u, (0, 0), n)
    h2 = ((r - b > 40) & (np.abs(d).max(2) > 26)).astype(np.uint8) * cv2.dilate(hot, np.ones((25, 41), np.uint8))
    w = np.maximum(hot, h2).astype(F)
    col = (g(v * w[..., None], 4) + 1e-3 * g(v * w[..., None], 24)) / (g(w, 4) + 1e-3 * g(w, 24) + 1e-9)[..., None]
    e = col - med
    k = np.clip((d * e).sum(2) / np.maximum((e * e).sum(2), 400), 0, 1)
    k = g((sm(0.06, 0.82, k) * cv2.dilate(hot, np.ones((25, 41), np.uint8))).astype(F), 0.7)
    q = sm(14, 58, r - b) * (np.abs(d).max(2) > 20)
    n, lb = cv2.connectedComponents(cv2.dilate((q > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)))
    on = np.zeros(n, bool)
    on[np.unique(lb[hot > 0])] = True
    on[0] = False
    return k, g((q * on[lb]).astype(F), 1.0)


class Sea:
    """冬天的海面，取哪一帧就把那一帧里的 3 号杆子换好。"""

    def __init__(s, v):
        s.v = v

    def __getitem__(s, t):
        return night3(np.array(s.v[t]), 744)


CROP = np.s_[1536:1940, 2516:2660]  # 冬天要重新合成的那一条
_W = {}


def winter(S, t, new=True):
    """冬天第 t 帧的那一条。new=False 用没改过的底图，应该和冬天算好的一模一样，拿来核对。"""
    from film.winter.scene import Scene, SEA as ROWS, Winter
    from film.winter.snow import Snow
    from types import SimpleNamespace

    if S not in _W:
        w = SimpleNamespace(M=Winter())
        Scene.plate(w, Path(S) / "winter")
        w.snow = Snow(w.M.风)
        w.old = w.P.copy()
        night3(w.P)
        _W[S] = w
    w = _W[S]
    f = np.zeros_like(w.P)
    y, x = CROP
    f[CROP] = (w.P if new else w.old)[CROP]
    q = np.array(w.sea[t])
    f[y.start : ROWS[1], x] = (night3(q, ROWS[0]) if new else q)[y.start - ROWS[0] :, x]
    w.snow.draw(f, t, ("远",), w.cover)
    w.snow.draw(f, t, ("中", "前", "近"))
    return f[CROP]


def job(a):
    cv2.setNumThreads(1)
    S, ts = a
    o = np.load(Path(S) / "winter/成片.npy", mmap_mode="r")
    return [
        (t, winter(S, t), int(np.abs(winter(S, t, False).astype(int) - o[t][CROP]).max()) if t % 40 == 0 else 0)
        for t in ts
    ]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    S = WORK
    T = 840
    with ProcessPoolExecutor(12) as ex:
        r = sorted((q for v in ex.map(job, [(S, range(i, T, 24)) for i in range(24)]) for q in v), key=lambda q: q[0])
    np.save(Path(S) / "to_winter/冬杆.npy", np.stack([q[1] for q in r]))
    print(len(r), "帧；没改过的底图重新合成，和winter_scene原来的最多差", max(q[2] for q in r))
