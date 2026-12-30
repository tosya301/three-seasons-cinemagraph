"""夜里的海面：光点的闪动、暗纹的漂移照原片一帧一帧来，只把颜色换成夜里的。

原片的光点比水亮、比水暖：偏不偏暖用来认出它，盖住多少按亮度算（边缘才不会一格一格）。水纹的深浅用「比四周平均暗多少」，搬到夜里的底色上。
飞过海面的落叶先认出来，用同一个地方前后最近的干净画面补上；从没露干净过的地方（树梢旁边、右上角枫叶后面）水纹从别处借，光点用夜景图里画好的。

用法：python -m film.winter.sea 清      写 海_净.npy（去掉落叶的原片海面）和 海_有.npy（哪里真的露出过海）
      python -m film.winter.sea 对照    几个时刻的静帧
      python -m film.winter.sea 全片    写 海.npy（840 帧夜里的海面，已经和夜景图合好）
算好的结果压成了 assets/winter/sea.mkv，prepare.py 会解出来，一般不用重跑。
"""

import cv2, numpy as np, sys
from pathlib import Path
from film.common.files import AUTUMN, WINTER, write

X0, Y0, X1, Y1 = 0, 744, 2880, 1840
N, TAIL = 840, 20
W, H = X1 - X0, Y1 - Y0
F = np.float32
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# 海面的大致范围（2880 宽的像素）。岸线、树梢由颜色去认；OPEN 是肯定没有树、灯的地方
SEA = [
    (0, 752), (560, 752), (1120, 758), (2050, 768), (2330, 786), (2620, 778), (2880, 800), (2880, 1812),
    (2700, 1770), (2600, 1742), (2530, 1712), (2500, 1700), (2489, 1676), (2470, 1642), (2446, 1606), (2431, 1588),
    (2423, 1566), (2392, 1536), (2386, 1520), (2370, 1506), (2350, 1509), (2332, 1490), (2318, 1485), (2300, 1499),
    (2258, 1492), (2225, 1470), (2170, 1420), (2120, 1300), (2060, 1120), (1990, 960), (1880, 1160), (1760, 1120),
    (1650, 960), (1560, 880), (1420, 850), (1290, 880), (1190, 830), (1100, 880), (960, 830), (820, 900), (620, 960),
    (520, 960), (380, 1010), (300, 900), (170, 800), (60, 840), (0, 820)
]
OPEN = [
    [(1700, 772), (2060, 776), (2330, 792), (2560, 800), (2560, 1440), (2480, 1440), (2300, 1360), (2180, 1240), (2150, 1100), (2040, 930), (1940, 930), (1840, 1010), (1740, 960)],
    [(2680, 840), (2880, 850), (2880, 1740), (2720, 1690), (2680, 1600)],
    [(2560, 820), (2700, 840), (2700, 1400), (2560, 1400)]
]
LAMPS = [(2603, 1497, 46, 120), (655, 764, 60, 150), (2115, 1575, 34, 90)]  # 灯：中心、灯头半径、光晕半径
CORNER = (2368, 0, 2880, 200)
HOLE = (2404, 192, 2880, 420)  # 右上角：亮带（整块用夜景图画好的）、亮带下面的水（水纹是借的）；海面这一块里的像素
STEM = [(171, 184, 2146, 1306, 2246, 1360)]  # 叶柄正好擦过光点，上面认不全的：哪几帧、哪一块（整幅的像素）


def poly(*ps):
    m = np.zeros((H, W), np.uint8)
    [cv2.fillPoly(m, [np.int32(p) - [X0, Y0]], 1) for p in ps]
    return m


def fade(t):
    w = np.clip((t - (N - TAIL) + 1) / (TAIL + 1), 0, 1)
    return float(w * w * (3 - 2 * w))


def clean(a):
    """一条横带：840 帧一起看，落叶盖住的像素换成前后最近的干净一帧。"""
    S, SRC, y0, y1 = a
    cv2.setNumThreads(1)
    o = np.load(Path(SRC) / "原片.npy", mmap_mode="r")
    bg = np.load(Path(SRC) / "底_景.npy", mmap_mode="r")
    m = 72
    a0, a1 = max(y0 - m, 0), min(y1 + m, H)
    V = np.array(o[:, Y0 + a0 : Y0 + a1, X0:X1])
    for t in range(N - TAIL, N):
        w = fade(t)
        V[t] = np.rint(V[t] * (1 - w) + V[0].astype(F) * w)
    ry0, ry1 = max(Y0 + a0, 992), min(Y0 + a1, 2168)
    if ry1 > ry0:
        V[:, ry0 - Y0 - a0 : ry1 - Y0 - a0, 672:2128] = bg[:, ry0 - 992 : ry1 - 992]
    usual = np.median(V[::21].mean(3), 0) - 30
    bad = np.zeros(V.shape[:3], bool)
    k = el(9)
    k2 = el(2)
    k3 = np.ones((3, 3), np.uint8)
    for t in range(N):
        v = V[t].astype(np.int16)
        b, g, r = v[..., 0], v[..., 1], v[..., 2]
        L = (b + g + r) / 3
        q = ((r - b > 46) & (r - g > 14)) | ((g - b > 15) & (L < 204) & (r - b > 10)) | (L < 112)
        q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, k2)
        by = cv2.boxFilter(q, cv2.CV_32F, (141, 141), normalize=False) > 0.5
        q |= cv2.morphologyEx(((L < 142) & (L < usual) & by).astype(np.uint8), cv2.MORPH_OPEN, k3) | (
            (L < 128) & (L < usual) & by & (cv2.dilate(((L > 200) & (r - b > -8)).astype(np.uint8), el(6)) == 0)
        ).astype(np.uint8)
        for f0, f1, bx0, by0, bx1, by1 in STEM:
            if f0 <= t <= f1:
                q[max(by0 - Y0 - a0, 0) : max(by1 - Y0 - a0, 0), bx0:bx1] = 1
        bad[t] = (
            cv2.dilate(q, k) > 0
        )  # 后两条是叶柄：灰的一截、发黑的细线（紧挨着光点的不算，那是光点自己的黑边），只在叶片旁边找，而且要比这个位置平时暗一截（不然对岸的岸线也会被当成叶柄）
    s = np.s_[y0 - a0 : y1 - a0]
    V, bad = V[:, s], bad[:, s]
    ok = ~bad
    n = ok.sum(0)
    idx = np.arange(N)[:, None, None]
    big = 10**6
    pv = np.maximum.accumulate(np.where(ok, idx, -big), 0)
    last = pv[-1]
    pv = np.where(pv < 0, last - N, pv)
    nx = np.minimum.accumulate(np.where(ok, idx, big)[::-1], 0)[::-1]
    first = nx[0]
    nx = np.where(nx >= big, first + N, nx)
    src = np.where(idx - pv <= nx - idx, pv, nx) % N
    src = np.where(n > 0, src, idx)  # 循环着找前一个、后一个干净的帧，取近的
    y, x = np.ogrid[: V.shape[1], :W]
    out = V[src, y[None], x[None]]
    M = np.load(Path(S) / "海_净.npy", mmap_mode="r+")
    M[:, y0:y1] = out
    return y0, (n / N).astype(F)


def low(v, w, s):
    """只用 w 里的像素做的平滑底子，大范围用小图算。"""
    f = 1 / 8
    a = cv2.resize(v * w[..., None], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    b = cv2.resize(w, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    n = d = 0
    for g, k in ((s, 1), (s * 3, 0.02), (s * 9, 0.0004)):
        n = n + k * G(a, g * f)
        d = d + k * G(b, g * f)
    return cv2.resize(n / np.maximum(d, 1e-9)[..., None], v.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def moved(m, dx, dy):
    return cv2.warpAffine(m, F([[1, 0, -dx], [0, 1, -dy]]), (W, H), flags=cv2.INTER_NEAREST, borderValue=0)


class Sea:
    def __init__(s, plate, day, have):
        """plate 是空的夜景（整幅），day 是去掉落叶的第 0 帧海面，have 是哪里真的露出过海。"""
        p = plate[Y0:Y1, X0:X1].astype(F)
        o = day.astype(F)
        s.p = p
        s.poly = poly(SEA)
        inside = s.poly > 0
        bad = np.zeros((H, W), bool)
        bad[: CORNER[3] - 6, CORNER[0] + 44 :] = True
        bad[CORNER[3] - 6 : HOLE[3], HOLE[0] :] = True
        s.ok = (cv2.erode((have > 0.8).astype(np.uint8), el(4)) > 0) & ~bad
        s.safe = G(cv2.erode((s.ok | bad).astype(np.uint8), el(13)).astype(F), 5)
        m = inside & s.ok
        d = p[..., 2] - p[..., 0]
        warm = G(o[..., 2] - o[..., 0], 0.8)
        wn = inside & (d < -22) & (d > -62) & (p.max(2) > 52) & (p.max(2) < 118)
        wd = m & (warm < -9) & (warm > -30) & (o.max(2) > 165)
        s.day = low(o, wd.astype(F), 26)
        s.night = low(p, wn.astype(F), 26)
        s.Lw = s.day.mean(2)
        s.Ln = s.night.mean(2)
        a = o.mean(2) / s.Lw - 1
        b = p.mean(2) / s.Ln - 1
        q = wn & wd & (np.abs(a) < 0.2)
        s.k = float((a[q] * b[q]).sum() / (a[q] ** 2).sum())
        s.borrow()
        g, _ = s.parts(o)
        dot = m & (cv2.erode((g > 0.9).astype(np.uint8), el(1)) > 0) & (d > 0)
        far = low(p, dot.astype(F), 34)
        inn = cv2.erode((g > 0.06).astype(np.uint8), el(2)) > 0
        t = np.linspace(0, 1, 21)
        r = (p - s.night) / np.maximum(far - s.night, 1)
        s.curve = np.array(
            [[np.median(r[..., c][m & inn & (np.abs(g - v) < 0.03)]) if v > 0.06 else 0 for v in t] for c in range(3)]
        )
        s.curve = np.clip(
            np.maximum.accumulate(np.nan_to_num(s.curve), 1), 0, 1.02
        )  # 半透明的光点偏桃色，蓝、绿、红各走各的
        n = G(np.random.default_rng(3).normal(size=(H // 4, W // 4)).astype(F), 4)
        n = cv2.resize(n / n.std(), (W, H), interpolation=cv2.INTER_CUBIC)
        s.glow = s.lights(p, dot) * np.clip(
            1 + n[..., None] * F([0.034, 0.016, 0.004]), 0.9, 1.07
        )  # 每颗光点用它自己在夜景图里的颜色

    def lights(s, p, dot):
        """每颗光点在夜里是什么颜色：先看夜景图里紧挨着的，没有就一圈圈往外找画好的光点，不然会算成黑的。"""
        r = G(p, 0.8).mean(2) / np.maximum(s.Ln, 1)
        lit = ((r > 1.55) & (p[..., 2] - p[..., 0] > -14) & (s.poly > 0)).astype(np.uint8)
        lit = cv2.erode(cv2.morphologyEx(lit, cv2.MORPH_OPEN, el(4)), el(1))
        w = np.maximum(dot.astype(F), lit.astype(F))
        f = 1 / 8
        a = cv2.resize(p * w[..., None], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        b = cv2.resize(w, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        n = d = 0
        for g, k in ((7, 1), (21, 0.02), (63, 4e-4), (180, 8e-6), (500, 1e-7)):
            n = n + k * G(a, g * f)
            d = d + k * G(b, g * f)
        v = cv2.resize(n / np.maximum(d, 1e-14)[..., None], (W, H), interpolation=cv2.INTER_LINEAR)
        return np.maximum(v, s.night * 1.6)

    def borrow(s):
        """没露干净过的地方，水纹从旁边干净的海面借：先试近的，几块之间柔和接上。"""
        src = s.ok & (cv2.erode(s.poly, el(6)) > 0)
        left = (s.poly > 0) & ~src
        s.w0 = G(src.astype(F), 6) * s.ok
        tot = s.w0.copy()
        s.sh = []
        x0, y0, x1, y1 = HOLE
        done = np.zeros((H, W), np.uint8)
        for a, b, dx in (
            (x0 - 10, x0 + 250, None),
            (x0 + 250, W, -500),
        ):  # 先左右镜像接出 250 格，再往右照搬：两道接缝的水纹都是连着的
            M = np.zeros((H, W), np.uint8)
            M[y0 - 6 : y1, a:b] = 1
            w = G(M.astype(F), 7)
            x, y, u, v = cv2.boundingRect((w > 0.004).astype(np.uint8))
            s.sh.append(
                [
                    np.s_[y : y + v, x : x + u],
                    np.s_[y : y + v, 2 * x0 - x - u : 2 * x0 - x]
                    if dx is None
                    else np.s_[y : y + v, x + dx : x + dx + u],
                    w[y : y + v, x : x + u],
                    dx is None,
                ]
            )
            tot += w
            done |= M
        left &= done == 0
        for dx, dy in (
            (300, 0), (0, 228), (250, 120), (-300, 0), (420, 30), (0, 120), (-420, 20), (120, 50), (-120, 30),
            (600, 0), (-600, 0), (60, 20), (-60, 20), (900, 0), (1200, 0), (-900, 0)
        ):
            v = moved(src.astype(np.uint8), dx, dy) > 0
            M = left & v
            left &= ~M
            if M.sum() < 300:
                continue
            w = G(M.astype(F), 6) * v
            x, y, a, b = cv2.boundingRect((w > 0.004).astype(np.uint8))
            s.sh.append(
                [
                    np.s_[y : y + b, x : x + a],
                    np.s_[y + dy : y + dy + b, x + dx : x + dx + a],
                    w[y : y + b, x : x + a],
                    False,
                ]
            )
            tot += w
        t = np.maximum(tot, 0.02)
        s.w0 = s.w0 / t
        s.sh = [
            (q, f, w / t[q], flip)
            for q, f, w, flip in s.sh
            if f[0].start >= 0 and f[0].stop <= H and f[1].start >= 0 and f[1].stop <= W
        ]
        s.left = float(left.sum() / (s.poly > 0).sum())

    def parts(s, o):
        """光点盖住多少、是不是贴着光点的那圈黑边。"""
        L = o.mean(2)
        c = np.clip((o[..., 2] - o[..., 0] + 9.0) / 14.0, 0, 1)
        gate = sm(0.12, 0.55, G(cv2.dilate(c, el(2)), 1.1))
        return np.clip((L - s.Lw * 1.015) / np.maximum(238 - s.Lw * 1.015, 20), 0, 1) * gate, gate

    def lent(s, o, f):
        """要借的那一块水纹：光点挖掉，用左右的水纹填上。"""
        a, b = f
        e = np.s_[a.start : a.stop, max(b.start - 30, 0) : min(b.stop + 30, W)]
        v = o[e].astype(F)
        c = np.clip((v[..., 2] - v[..., 0] + 9.0) / 14.0, 0, 1)
        ok = (G(cv2.dilate(c, el(3)), 1.1) < 0.02).astype(F)
        L = v.mean(2) / s.Lw[e] - 1
        B = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=14, sigmaY=1.2)
        L = L * ok + (1 - ok) * B(L * ok) / np.maximum(B(ok), 0.02)
        k = b.start - e[1].start
        return L[:, k : k + b.stop - b.start]

    def tidy(s, L, g, near):
        """落叶没擦干净的小黑影抹平；正好卡在“借来的水”下边界上的光点整颗去掉，免得只剩半颗。"""
        d = cv2.morphologyEx(((L < -0.3) & (s.w0 > 0.5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lb, st, _ = cv2.connectedComponentsWithStats(d)
        for i in np.flatnonzero(st[1:, 4] > 10) + 1:
            x, y, w, h = st[i, :4]
            q = np.s_[max(y - 6, 0) : y + h + 6, max(x - 6, 0) : x + w + 6]
            m = G(cv2.dilate((lb[q] == i).astype(np.uint8), el(3)).astype(F), 1.2)
            L[q] *= 1 - m
            near[q] *= 1 - m
        x0, _, x1, y1 = HOLE
        q = np.s_[y1 - 8 : y1 + 30, x0:x1]
        n, lb = cv2.connectedComponents((g[q] > 0.06).astype(np.uint8))
        cut = np.unique(lb[:14])
        m = 1 - G(cv2.dilate(np.isin(lb, cut[cut > 0]).astype(np.uint8), el(3)).astype(F), 1)
        g[q] *= m
        near[q] *= m

    def paint(s, o):
        """原片的海面 → 夜里的海面，连同水的明暗。"""
        o = o.astype(F)
        g, near = s.parts(o)
        L = o.mean(2) / s.Lw - 1
        s.tidy(L, g, near)
        L = L * s.w0
        g = g * s.w0 * s.safe
        near = near * s.w0 * s.safe
        near = near * sm(0.15, 0.75, G(cv2.dilate(g, el(4)), 1.5))
        for q, f, w, flip in s.sh:
            v = s.lent(o, f)
            L[q] += (v[:, ::-1] if flip else v) * w
        a = np.stack([np.interp(g, np.linspace(0, 1, 21), c) for c in s.curve], -1).astype(F)
        plain = 1 + s.k * np.clip(L, -0.4, 0.05)
        k = s.k + (3.0 - s.k) * near * (L < 0)
        w = np.clip(1 + k * np.minimum(L, 0.05), 0.36, 1.2)[..., None]
        return s.night * w * (1 - a) + s.glow * a, plain

    def where(s, c0, core):
        """海面用在哪里：夜景图里是水、或者两边都是光点的地方。树枝、灯柱、雪照画好的，不动。灯的光晕里留着画好的，只让水纹经过。"""
        p = s.p
        r = p.mean(2) / np.maximum(s.Ln, 1)
        br = p[..., 0] - p[..., 2]
        n = s.night
        cd = np.hypot(
            (p[..., 0] - p[..., 1]) - r * (n[..., 0] - n[..., 1]),
            (p[..., 1] - p[..., 2]) - r * (n[..., 1] - n[..., 2]),
        )
        a = (sm(0.50, 0.66, r) * (1 - sm(1.35, 1.6, r)) * (1 - sm(10, 18, cd))).astype(F)
        edge = np.clip(G(s.poly.astype(F), 9) * 2 - 1, 0, 1)
        hit = ((br < 0) & (r > 1.12) & (c0[..., 2] - c0[..., 0] > 0)).astype(np.uint8)
        hit = cv2.morphologyEx(hit, cv2.MORPH_OPEN, el(1))
        n, lb, st, _ = cv2.connectedComponentsWithStats(((br < 0) & (r > 1.12)).astype(np.uint8))
        cut = np.unique(lb[(s.safe < 0.5) & (lb > 0)])
        hit[np.isin(lb, cut)] = 0
        hit = cv2.dilate(hit, el(4))
        m = np.maximum(
            np.maximum(a, G(np.maximum(hit, cv2.dilate(core, el(3))).astype(F), 1.2)) * edge,
            G(
                (
                    poly(*OPEN)
                    * (
                        cv2.erode(
                            (s.ok | (np.mgrid[:H, :W][1] >= CORNER[0]) & (np.mgrid[:H, :W][0] < HOLE[3])).astype(
                                np.uint8
                            ),
                            el(3),
                        )
                    )
                ).astype(F),
                3,
            ),
        )
        wet = a * edge
        Y, X = np.mgrid[:H, :W].astype(F)
        for x, y, r0, r1 in LAMPS:
            d = np.hypot(X - x, Y + Y0 - y)
            k = sm(r1 * 0.8, r1 * 1.25, d)
            m = m * k
            wet = np.maximum(
                wet, (sm(0.62, 0.8, r) * sm(r0, r0 * 1.3, d) * (d < r1 * 1.3) * (br > -40) * (1 - k)).astype(F) * edge
            )
        x0, y0, x1, y1 = CORNER
        k = np.zeros((H, W), F)
        k[: y1 - 6, x0 + 20 :] = 1
        k = G(k, 4)
        return m * (1 - k), wet * (1 - k)


class Glim:
    """夜景图里自己画的光：右上角那片碎光、远岸灯火的倒影。每一小块按原片光点的节奏亮灭（亮 0.4–1.8 秒，灭 0.2–0.7 秒），倒影不灭，只明暗、左右轻轻晃。
    最右边的亮带整块用画好的，上面零星冒出、消失几颗光点。"""

    def __init__(s, sea, c0, seed=5):
        p = sea.p
        d = p - c0
        x0, y0, x1, y1 = HOLE
        zone = np.zeros((H, W), np.uint8)
        zone[y0 + 8 : y1, x0:x1] = 1
        strip = poly(
            [(0, 752), (1120, 758), (2240, 776), (2240, 990), (1700, 1000), (1560, 860), (1400, 840), (1200, 832), (800, 850), (720, 950), (640, 950), (600, 840), (500, 880), (200, 850), (0, 800)]
        )
        lamp = poly([(590, 744), (720, 744), (720, 880), (590, 880)])
        sat = p[..., 2] - p[..., 0]
        w = G(np.maximum(d[..., 2], 0), 0.6)
        raw = ((w > 26) & (sat > 6)).astype(np.uint8)
        n, lb = cv2.connectedComponents(raw)
        low_ = np.zeros((H, W), bool)
        low_[y1 : y1 + 30, x0:x1] = True
        hit = np.unique(lb[y1 - 8 : y1, x0:x1])
        zone[np.isin(lb, hit[hit > 0]) & low_] = 1
        core = (raw & ((zone > 0) | ((strip > 0) & (lamp == 0) & (sat > 34)))).astype(np.uint8)
        n, lb, st, ce = cv2.connectedComponentsWithStats(core)
        r = np.random.default_rng(seed)
        s.it = []
        s.core = np.zeros((H, W), np.uint8)
        own = cv2.dilate(lb.astype(F), el(3)).astype(np.int32)
        for i in np.flatnonzero(st[:, 4] > 14)[1:]:
            x, y, w0, h0 = st[i, :4]
            a, b, c, e = max(x - 5, 0), max(y - 5, 0), min(x + w0 + 5, W), min(y + h0 + 5, H)
            m = G((own[b:e, a:c] == i).astype(F), 0.7)[..., None]
            cx, cy = ce[i]
            dash = bool(strip[int(cy), int(cx)] and not zone[int(cy), int(cx)])
            s.core[lb == i] = 1
            s.it.append(
                dict(
                    at=(a, b),
                    d=(d[b:e, a:c] * m).astype(F),
                    dash=dash,
                    y=float(cy),
                    on=s.plan(r),
                    ph=r.uniform(0, 6.283),
                    n=int(r.integers(4, 9)),
                )
            )
        s.pop = []
        gl = F([184, 216, 240])
        for i in range(46):  # 亮带上冒出来的光点：多数比底子亮一点，少数是露出来的一小块暗水
            x, y = r.uniform(CORNER[0] + 40, W - 20), r.uniform(74, 186)
            k = 24
            Y, X = np.mgrid[-k : k + 1, -k : k + 1].astype(F)
            a, b, th = r.uniform(8, 13), r.uniform(7, 10), r.uniform(-0.5, 0.5)
            u, v = X * np.cos(th) + Y * np.sin(th), Y * np.cos(th) - X * np.sin(th)
            q = (np.abs(u / a) ** 2.4 + np.abs(v / b) ** 2.4) ** (1 / 2.4)
            al = sm(1.08, 0.94, q)
            ring = np.exp(-(((q - 1.05) / 0.08) ** 2)) * sm(-0.4, 0.5, v / b) * 0.4
            dim = r.random() < 0.3
            col = F([146, 178, 208]) if dim else gl * r.uniform(0.95, 1.05)
            s.pop.append(
                dict(
                    at=(int(x) - k, int(y) - k),
                    al=al * (0.55 if dim else 0.85),
                    ring=ring,
                    col=col,
                    on=s.plan(r, 0.5),
                )
            )

    @staticmethod
    def plan(r, busy=1.0):
        """一圈 840 帧里的亮灭：首尾接得上。"""
        v = np.zeros(N, F)
        t = z = int(r.integers(0, 60))
        while t < N + z - 20:
            a, b = int(r.integers(26, 108)), int(r.integers(10, 42) / busy)
            top = r.uniform(0.72, 1)
            k = np.arange(t, min(t + a, N + z - 6))
            u = np.minimum(np.minimum((k - t + 1) / 3, (k[-1] - k + 1) / 4 if len(k) else 1), 1) * top
            v[k % N] = np.maximum(v[k % N], u)
            t += a + b
        return v

    def add(s, im, t):
        for q in s.it:
            x, y = q["at"]
            d = q["d"]
            h, w = d.shape[:2]
            if q["dash"]:
                a = 0.82 + 0.18 * np.sin(2 * np.pi * q["n"] * t / N + q["ph"])
                dx = 2.6 * np.sin(2 * np.pi * 3 * t / N - q["y"] * 0.23) + 1.3 * np.sin(
                    2 * np.pi * 7 * t / N + q["y"] * 0.41
                )
                d = cv2.warpAffine(d, F([[1, 0, dx], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            else:
                a = q["on"][t]
            if a > 0.01:
                im[y : y + h, x : x + w] += d * a
        return im

    def top(s, im, t):
        for q in s.pop:
            a = q["on"][t]
            x, y = q["at"]
            h, w = q["al"].shape
            if a < 0.01:
                continue
            sx0, sy0, sx1, sy1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
            c = np.s_[sy0 - y : sy1 - y, sx0 - x : sx1 - x]
            v = im[sy0:sy1, sx0:sx1]
            v *= 1 - (q["ring"][c] * a)[..., None] * F([1, 0.86, 0.66])
            v += (q["col"] - v) * (q["al"][c] * a)[..., None]
        return im


class Night:
    """第 t 帧的海面（H×W，和夜景图合好）。"""

    def __init__(s, S):
        s.src = np.load(Path(S) / "海_净.npy", mmap_mode="r")
        have = np.load(Path(S) / "海_有.npy")
        s.sea = Sea(np.load(Path(S) / "空背景.npy"), s.src[0], have)
        c0, _ = s.sea.paint(s.src[0])
        s.gl = Glim(s.sea, c0)
        s.m, s.wet = s.sea.where(c0, s.gl.core)

    def __call__(s, t):
        c, plain = s.sea.paint(s.src[t])
        c = s.gl.add(c, t)
        b = s.sea.p * (1 + (plain - 1) * s.wet)[..., None]
        return s.gl.top(b + (c - b) * s.m[..., None], t)


_N = {}


def night(a):
    S, ts = a
    cv2.setNumThreads(1)
    f = _N.get(S) or _N.setdefault(S, Night(S))
    out = np.load(Path(S) / "海.npy", mmap_mode="r+")
    for t in ts:
        out[t] = np.clip(np.rint(f(t)), 0, 255)
    return len(ts)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    S, SRC, what = WINTER, AUTUMN, sys.argv[1]
    from concurrent.futures import ProcessPoolExecutor as PP
    import time

    T = time.time()
    jpg = lambda n, v: write(WINTER / f"预览/{n}.jpg", np.clip(v, 0, 255).astype(np.uint8))
    if what == "清":
        np.lib.format.open_memmap(Path(S) / "海_净.npy", mode="w+", dtype=np.uint8, shape=(N, H, W, 3)).flush()
        have = np.zeros((H, W), F)
        with PP(10) as ex:
            for y, n in ex.map(clean, [(S, SRC, y, min(y + 32, H)) for y in range(0, H, 32)]):
                have[y : y + len(n)] = n
        np.save(Path(S) / "海_有.npy", have)
        print("清掉落叶", round(time.time() - T), "秒")
    elif what == "对照":
        f = Night(S)
        print(
            "水纹反差",
            round(f.sea.k, 2),
            "光点深浅",
            f.sea.curve.round(2),
            "借不到水纹的地方",
            round(f.sea.left * 100, 1),
            "%；自己画的光",
            len(f.gl.it),
            "块",
        )
        a, b, c = (f(t) for t in (0, 140, 430))
        jpg("海面", np.vstack([a[:, 1500:], b[:, 1500:], c[:, 1500:]]))
        jpg("海面范围", np.vstack([f.m * 255, f.wet * 255]))
    else:
        np.lib.format.open_memmap(Path(S) / "海.npy", mode="w+", dtype=np.uint8, shape=(N, H, W, 3)).flush()
        with PP(14) as ex:
            print(sum(ex.map(night, [(S, range(i, N, 56)) for i in range(56)])), "帧", round(time.time() - T), "秒")
