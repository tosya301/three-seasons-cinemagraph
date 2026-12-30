"""春天的树：跟着风摇，叶缝里的光一闪一闪。远处、近处岸上所有的树都在这里；镜头前虚焦的花枝在 blossoms.py。

秋天原片量出来的（2880 宽的像素）：平时慢慢晃 ±5；起风时整片往左倒 25–32，右边先倒，左边晚 40 帧；每颗亮点亮约 18 帧就换。春天都按六成。
风力：花瓣左右飘多快，风就多大。花瓣是跟着 motion.Spring 的「风」飘的（相关 0.99），所以直接用那条曲线，头发、花瓣、树是同一阵风。
画法：Trees.draw(画面, t) 接过一幅树还没动的画面，把树单独拿出来弯，挪开以后露出来的地方用旁边的景补，灯、石柱、栏杆再盖回最前面。画面换成别的（化雪那段的半雪半花）也能用。
"""

import cv2, numpy as np
from film.common.files import ASSETS

F = np.float32
W, H, N = 2880, 2168, 840
T2 = 2 * np.pi
Y0 = 716
ZY = np.s_[Y0:H]
Q = 8
REACH = 26
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


LEAN = 17.0  # 风最大的那一下，整片往左倒多少像素（秋天 28 的六成）
# 每一处动多少：1 是照上面那个数。(范围, 多少, 边上多宽慢慢过渡)。后写的盖住先写的
HOW = [
    ([(-99, 600), (2980, 600), (2980, 2300), (-99, 2300)], 1.0, 0),
    (
        [(462, 1290), (1810, 1286), (1810, 1800), (640, 1800), (610, 1600), (530, 1450)], 0.0, 31
    ),  # 房子上头那一片暗的：越往下越不动，房顶、烟囱才不会跟着晃
    ([(1780, 1590), (2200, 1590), (2200, 1800), (1780, 1800)], 0.0, 52),  # 大树右边那条黄绿的边，根在这里
    (
        [(690, 1530), (950, 1530), (1060, 1690), (1190, 1790), (1190, 1900), (690, 1900)], 1.0, 12
    ),  # 石柱右边那丛花，上半截伸到房子前面
    ([(40, 740), (350, 740), (350, 1010), (40, 1010)], 0.74, 30),
    ([(1870, 930), (2230, 930), (2230, 1400), (1900, 1400)], 0.52, 40),  # 杉树硬一些
    ([(2020, 1350), (2560, 1350), (2560, 1560), (2020, 1560)], 0.70, 40),
    ([(2020, 1610), (2560, 1610), (2560, 1800), (2020, 1800)], 0.0, 40),  # 右边坡上那棵
    ([(1900, 1700), (2300, 1700), (2300, 2100), (1900, 2100)], 0.45, 40),
    ([(2300, 1700), (2800, 1700), (2800, 1960), (2300, 1960)], 0.62, 40),
    ([(2300, 2030), (2980, 2030), (2980, 2300), (2300, 2300)], 0.45, 60),
    ([(2380, 1740), (2700, 1740), (2700, 1842), (2380, 1842)], 0.35, 14),
    ([(1500, 1900), (1900, 1900), (1900, 2300), (1500, 2300)], 0.4, 40),
    ([(700, 1980), (1500, 1980), (1500, 2300), (700, 2300)], 0.6, 50),
    ([(-99, 1900), (230, 1900), (230, 2300), (-99, 2300)], 0.6, 60),
    (
        [(1700, 1425), (1845, 1425), (1850, 1560), (1870, 1580), (1910, 1640), (1910, 1700), (1700, 1700)], 0.0, 20
    ),  # 她右边那间房子的墙边和下面的屋顶：树的范围多圈了墙边几个像素，这里不许动
    (
        [(1860, 1622), (2075, 1622), (2075, 1735), (1860, 1735)], 0.0, 16
    ),  # 再往右那两条屋顶：树的下边横着切过去，一动就有缺口
    ([(-80, 650), (84, 650), (84, 868), (-80, 868)], 0.0, 26),
]  # 画面最左上角那几片花瓣：后面是海平线，转场里还有雪枝和灯的倒影，挪一点就看得出切口
# 树后面不是水，是电线杆和屋角的地方：树挪开以后照镜子补，补出来的是它们的碎块；这里只把挨着边的颜色往里拉
FLAT = [[(2085, 1395), (2200, 1395), (2200, 1512), (2085, 1512)]]


def ode(f, w, z, sub=6):
    """风推着走、有一点惯性：推过去慢半拍，风停了弹回来会过头一点再稳住。走三圈，首尾接得上。"""
    n = len(f)
    o = np.zeros(n)
    a = f[0]
    v = 0.0
    h = 1 / sub
    for p in range(3 * n):
        i = p % n
        j = (i + 1) % n
        for q in range(sub):
            g = f[i] * (1 - q * h) + f[j] * q * h
            v += h * (w * w * (g - a) - 2 * z * w * v)
            a += h * v
        o[j] = a
    return o


def power(wind):
    """花瓣左右飘的速度，最快那一下算 1：平时约 .24，阵风 1，后面那一小阵 .6。"""
    return np.clip(0.24 + 1.13 * np.asarray(wind), 0.14, 1.05)


# 叶缝里的光：(范围, 平时同时亮着几片, 大小)。秋天的左大树同时亮 8–32 片，一片亮 18 帧左右；粉花底子浅，少了看不出来，所以比秋天多一些
SPARK = [
    ([(-9, 860), (200, 860), (420, 1180), (600, 1640), (-9, 1640)], 44, 1.0),
    ([(730, 1600), (960, 1600), (1200, 1880), (1200, 2060), (730, 2020)], 17, 1.0),
    ([(-9, 1640), (210, 1640), (210, 2168), (-9, 2168)], 17, 0.9),
    ([(740, 2090), (870, 2090), (870, 2168), (740, 2168)], 3, 0.8),
    ([(2280, 1850), (2700, 1850), (2700, 2060), (2870, 2168), (2460, 2168), (2400, 2050)], 18, 0.95),
    ([(2020, 1400), (2200, 1440), (2480, 1580), (2480, 1680), (2200, 1600), (2040, 1560)], 10, 0.72),
    ([(60, 770), (330, 840), (330, 960), (110, 900)], 6, 0.62),
    ([(400, 1010), (700, 840), (1090, 850), (1090, 1100), (420, 1200)], 20, 0.68),
    ([(1100, 820), (1660, 820), (1700, 1200), (1960, 1240), (2020, 1650), (1950, 1650), (1850, 1300), (1500, 1180), (1040, 1230)], 17, 0.62),
    ([(1920, 980), (2060, 980), (2150, 1380), (1920, 1380)], 4, 0.55)
]


class Sparks:
    """画上有一些被照白的花瓣。平时让它们是普通的粉花瓣，光照到了才变白，过一会儿又暗下去；别处的花瓣也轮着亮，用的都是画上那几十片的样子。
    亮的地方随风往左走，一片亮过去，再一片；风大时亮得多。"""

    def __init__(s, plate, V, Fr, pw):
        v = plate[ZY]
        h, w = V.shape
        q = v.astype(np.int16)
        b, g, r = q[..., 0], q[..., 1], q[..., 2]
        lum = (0.114 * b + 0.587 * g + 0.299 * r).astype(F)
        tree = (V > 0.9) & (Fr < 0.02)
        n, lb, st, ce = cv2.connectedComponentsWithStats(((r > 238) & (g > 228) & (b > 202) & tree).astype(np.uint8))
        s.calm = np.zeros((h, w, 3), F)
        s.mask = np.zeros((h, w), F)
        s.kind = []
        s.green = []
        s.old = []
        for i in range(1, n):
            x, y, ww, hh, a = st[i]
            if not (40 <= a <= 620 and a > 0.5 * ww * hh and max(ww, hh) < 2.4 * min(ww, hh)):
                continue
            c = 24
            x0, y0 = int(round(ce[i][0])) - c, int(round(ce[i][1])) - c
            x1, y1 = x0 + 2 * c, y0 + 2 * c
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                continue
            m = (lb[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = (cv2.dilate(m, el(3)) - cv2.dilate(m, el(1))) > 0
            z = lum[y0:y1, x0:x1]
            if z[m > 0].mean() - np.percentile(z[ring], 40) < 24 or (z[ring] < z[m > 0].mean() - 16).mean() < 0.62:
                continue  # 真的亮点外面有一圈深色细边；没有的就是一片浅花瓣，不动它
            P0 = v[y0:y1, x0:x1].astype(F)
            rim = (cv2.dilate(m, el(16)) - cv2.dilate(m, el(4)) > 0) & tree[y0:y1, x0:x1]
            e = z[rim]
            k = rim.copy()
            k[rim] = (e > np.percentile(e, 45)) & (e < min(np.percentile(e, 92), 226))
            col = np.median(P0[k], 0) if k.sum() > 20 else F((206, 196, 244))
            a1 = G(cv2.dilate(m, el(1)).astype(F), 0.7)
            s.calm[y0:y1, x0:x1] = s.calm[y0:y1, x0:x1] * (1 - a1[..., None]) + col * a1[..., None]
            s.mask[y0:y1, x0:x1] = np.maximum(s.mask[y0:y1, x0:x1], a1)
            a2 = np.clip(G(cv2.dilate(m, el(2)).astype(F), 0.7), 0, 1)[..., None]
            s.green.append(bool(col[1] > col[2] - 22))
            s.kind.append(np.dstack([P0 * a2, a2]))
            s.old.append((float(x0 + c), float(y0 + c), len(s.kind) - 1))
        s.mask = s.mask[..., None]
        light = np.clip((lum - 120) / 90, 0, 1)
        inside = cv2.erode(tree.astype(np.uint8), el(9)) > 0
        # 亮的地方：一张会往左走的明暗图，一圈（840 帧）正好走完一幅
        rr = np.random.default_rng(8)
        PX, PY = 360, h // 8 + 1

        def drift(c):
            k = rr.normal(size=(PY, PX)).astype(F)
            k = np.tile(k, (1, 3))
            k = G(k, c / 8)[:, PX : 2 * PX]
            return (k - k.mean()) / k.std()

        s.walk = drift(150.0)
        s.leafy = drift(64.0)
        s.ev = []
        for p, many, size in SPARK:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.int32([(x, y - Y0) for x, y in p])], 1)
            ys, xs = np.where((m > 0) & inside)
            k = np.cumsum(0.16 + 0.84 * light[ys, xs])
            want = int(many * N / 33)
            got = tries = 0
            old = [o for o in s.old if m[int(o[1]), int(o[0])]]
            busy = []
            while got < want and tries < want * 12:
                tries += 1
                t0 = rr.uniform(0, N)
                L = float(np.clip(np.exp(rr.normal(np.log(27), 0.62)), 9, 100))
                an, sc = 0.0, 1.0
                if old and rr.random() < min(0.6, 1.1 * len(old) / many):
                    x, y, j = old[rr.integers(len(old))]  # 画上就亮着的那些，原地亮，一点不差
                else:
                    i = min(int(np.searchsorted(k, rr.random() * k[-1])), len(k) - 1)
                    px = v[ys[i], xs[i]].astype(int)
                    if px[0] > px[2] + 4:
                        continue  # 树缝里透出来的是水和天，不是花叶
                    of = [n_ for n_, c in enumerate(s.green) if c == (px[1] > px[2] - 22)] or range(len(s.kind))
                    x, y, j, an, sc = (
                        float(xs[i]),
                        float(ys[i]),
                        int(rr.choice(of)),
                        rr.uniform(0, 360),
                        size * rr.uniform(0.78, 1.08),
                    )
                on = float(s.walk[min(int(y / 8), PY - 1), int((x / 8 + t0 * PX / N) % PX)])
                go = (0.22 + 0.55 / (1 + np.exp(-2.4 * on))) * (0.45 + 0.85 * pw[int(t0 - 20) % N])
                if rr.random() > go * 1.5 or any(
                    abs(x - a) < 25 and abs(y - b_) < 21 and ((t0 - c) % N < d + 4 or (c - t0) % N < L + 4)
                    for a, b_, c, d in busy
                ):
                    continue
                busy.append((x, y, t0, L))
                s.ev.append((x, y, j, an, sc, t0, L, rr.uniform(3.0, 5.5), rr.uniform(4.5, 9)))
                got += 1

    def field(s, m, t, w, h):
        """第 t 帧的明暗图，铺满整幅。"""
        k = t * m.shape[1] / N
        i = int(np.floor(k))
        f = k - i
        a = np.roll(m, -i, 1) * (1 - f) + np.roll(m, -i - 1, 1) * f
        return cv2.warpAffine(
            a.astype(F),
            F([[8, 0, 3.5], [0, 8, 3.5]]),
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def count(s, t):
        return sum((t - e[5]) % N < e[6] for e in s.ev)

    def draw(s, v, t, k=1.0):
        """v 是树那一层（浮点），就地画。k 从 0（底图原样）到 1。"""
        h, w = v.shape[:2]
        v += (s.calm - v) * s.mask * k
        d = np.clip(0.62 * s.field(s.walk, t, w, h) + 0.78 * s.field(s.leafy, t * 2 % N, w, h), -2, 2)[..., None]
        v *= 1 + k * d * F([0.012, 0.019, 0.022])  # 光斑在树上慢慢走，很淡
        for x, y, j, an, sc, t0, L, fi, fo in s.ev:
            u = (t - t0) % N
            if u >= L:
                continue
            a = min(1.0, u / fi, (L - u) / fo) * k
            c = s.kind[j]
            q = sc if an == 0 else sc * (0.7 + 0.3 * min(1.0, u / fi))
            R = c.shape[0] // 2
            x0, y0 = int(x) - R, int(y) - R
            if x0 < 0 or y0 < 0 or x0 + 2 * R > w or y0 + 2 * R > h:
                continue
            if an or q != 1:
                M = cv2.getRotationMatrix2D((R - 0.5, R - 0.5), an, q)
                c = cv2.warpAffine(c, M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR)
            z = v[y0 : y0 + 2 * R, x0 : x0 + 2 * R]
            z += (c[..., :3] - z * c[..., 3:]) * a


class Trees:
    def __init__(s, wind, plate=None):
        d = np.load(ASSETS / "spring/trees.npz")
        k = {n: d[n][ZY].astype(F) / 255 for n in ("树", "石", "灯", "光")}
        s.V = k["树"]
        k0 = k["光"]
        s.Fr = np.maximum(k["石"], k["灯"])[..., None]
        h, w = s.V.shape
        s.h, s.w = h // Q + 2, w // Q + 2
        s.wind = np.asarray(wind)
        s.pow = power(wind)
        s.edges(k["石"], k["灯"], d["海"][ZY] > 0)
        X, Y = np.meshgrid(np.arange(s.w) * Q + Q / 2 - 0.5, np.arange(s.h) * Q + Q / 2 - 0.5 + Y0)
        s.X, s.Y = X.astype(F), Y.astype(F)
        a = np.zeros((s.h, s.w), F)
        for p, k, e in HOW:
            m = s.zone(p, e)
            a = a * (1 - m) + k * m
        s.A = a
        s.late = np.clip((2000 - X) / 1900 * 40, -18, 40).astype(F)
        # 倒：风一来整片往左，右边先、左边后。按晚多少帧排成一张表，用的时候查
        l = ode(s.wind / s.wind.max(), T2 / 104, 0.34)
        l = l / np.abs(l).max()
        s.lean = l
        r = np.random.default_rng(12)

        def field(c):
            v = r.normal(size=(s.h + 40, s.w + 40)).astype(F)
            v = G(v, c / Q)[20:-20, 20:-20]
            return v / v.std()

        s.k = []  # 慢慢晃、一簇一簇地晃、叶子抖：(多少像素, 一圈几趟, 多大一片一起动, 上下占多少, 风小时剩多少)
        for amp, n, c, up, calm in (
            (1.55, 5, 330, 0.30, 0.62), (1.35, 7, 270, 0.30, 0.62), (1.05, 8, 240, 0.35, 0.55),
            (0.95, 11, 105, 0.55, 0.34), (0.85, 13, 88, 0.55, 0.34), (0.70, 17, 74, 0.6, 0.30),
            (0.42, 23, 34, 0.8, 0.30), (0.38, 29, 30, 0.8, 0.28), (0.30, 37, 26, 0.9, 0.25)
        ):
            s.k.append(
                (amp, n, np.stack([field(c), field(c) * up], -1), np.stack([field(c), field(c) * up], -1), calm)
            )
        s.gx, s.gy = np.meshgrid(np.arange(w, dtype=F), np.arange(h, dtype=F))
        s.on = (
            np.clip(
                cv2.warpAffine(
                    s.A,
                    F([[Q, 0, Q / 2 - 0.5], [0, Q, Q / 2 - 0.5]]),
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                / 0.05,
                0,
                1,
            )[..., None]
            * s.near
        )
        s.sp = None if plate is None else Sparks(plate, k0, s.Fr[..., 0], s.pow)

    def zone(s, p, e):
        """多边形 p（成片坐标）在粗格子上的范围，边上 e 像素慢慢过渡。"""
        m = np.zeros((s.h + 80, s.w + 80), np.uint8)
        cv2.fillPoly(m, [np.int32([((x - Q / 2) / Q + 40, (y - Y0 - Q / 2) / Q + 40) for x, y in p])], 1)
        m = m.astype(F)
        return (G(m, e / Q) if e else m)[40:-40, 40:-40]

    def edges(s, stone, lamp, sea):
        """先算好两张“从哪里取”的表：树挪开以后背后要补的一圈，灯、石柱背后要补的一圈。都是照着边对折过去取，取的地方抹匀一点，不起皱。"""
        h, w = s.V.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=F), np.arange(h, dtype=F))
        fat = lambda m, r: cv2.dilate(m.astype(np.uint8), el(r)) > 0
        st, lp = fat(stone > 0.02, 1), fat(lamp > 0.02, 1)
        fr = st | lp
        tree = (s.V > 0.5) & ~fr

        def fold(need, src, blur):
            d, lb = cv2.distanceTransformWithLabels(
                (~src).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            ys, xs = np.where(src)
            ty = np.zeros(lb.max() + 1, F)
            tx = ty.copy()
            ty[lb[ys, xs]] = ys
            tx[lb[ys, xs]] = xs
            k = (need & (d <= REACH)).astype(F)
            ox, oy = 2 * (tx[lb] - gx) * k, 2 * (ty[lb] - gy) * k
            if blur:
                n = G(k, blur) + 1e-4
                ox, oy = G(ox, blur) / n * k, G(oy, blur) / n * k
            return gx + ox, gy + oy, k, d

        out = ~fat(tree | fr, 2)
        bx, by, k, d = fold(~out, out, 0)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.int32([(x, y - Y0) for x, y in p]) for p in FLAT], 1)
        pull = 1 - 0.42 * G(m.astype(F), 8.0)
        bx, by = gx + (bx - gx) * pull, gy + (by - gy) * pull
        # 树是左右摆的，露出来的都在左右两边：横着找最近的背景，横着折过去，后面的屋檐、水纹就顺着接上了；树顶那种横着够不着的，才用最近的
        I = np.arange(w, dtype=np.int32)
        big = 1 << 20
        L = np.maximum.accumulate(np.where(out, I, -big), axis=1)
        Rr = np.minimum.accumulate(np.where(out, I, big)[:, ::-1], axis=1)[:, ::-1]
        endR = np.minimum.accumulate(np.where(out, big, I)[:, ::-1], axis=1)[:, ::-1] - 1
        endL = np.maximum.accumulate(np.where(out, -big, I), axis=1) + 1
        dl, dr = I - L, Rr - I
        right = dr <= dl
        dh = np.minimum(dl, dr)
        q = np.where(right, Rr, L)
        yy = np.arange(h)[:, None]
        qc = np.clip(q, 0, w - 1)
        lim = np.where(right, endR[yy, qc], endL[yy, qc])
        sx = np.where(right, np.minimum(2 * q - I, lim), np.maximum(2 * q - I, lim))
        use = (~out) & (dh <= 34) & (dh <= 3 * d + 3)
        off = (np.where(use, sx - I, 0) * pull).astype(F)
        n = use.astype(F)
        soft = cv2.GaussianBlur(off, (0, 0), sigmaX=0.8, sigmaY=3.4) / (
            cv2.GaussianBlur(n, (0, 0), sigmaX=0.8, sigmaY=3.4) + 1e-4
        )
        tx = np.clip(I + soft, 0, w - 1)
        ok = out[yy, np.rint(tx).astype(int)]
        off = np.where(ok, soft, off)
        s.bx, s.by = np.where(use, gx + off, bx).astype(F), np.where(use, gy, by).astype(F)
        s.need = np.maximum(k, use)[..., None].astype(F)
        s.wet = G(cv2.remap(sea.astype(F), s.bx, s.by, cv2.INTER_LINEAR), 2.0)[..., None]
        s.out = cv2.resize(out.astype(F), (w // 8, h // 8), interpolation=cv2.INTER_AREA)[..., None]
        # 石柱、栏杆背后：照最近的边对折。灯杆背后：左右两边各往里折一半，一行一行来，免得树梢沿着杆子往上长
        sx, sy, k, _ = fold(st, tree & ~fr, 3.0)
        a = np.where(st, cv2.remap(tree.astype(F), sx, sy, cv2.INTER_NEAREST) * k, tree.astype(F))
        X = np.arange(w)
        for y in np.where(lp.any(1))[0]:
            r = lp[y] & ~st[y]
            if not r.any():
                continue
            e = np.diff(np.r_[0, r.astype(int), 0])
            for x0, x1 in zip(np.where(e == 1)[0], np.where(e == -1)[0]):  # [x0, x1) 是杆子
                m = (x0 + x1) // 2
                x = X[x0:x1]
                q = np.where(x < m, 2 * x0 - 1 - x, 2 * x1 - x)
                q = np.clip(q, 0, w - 1)
                sx[y, x0:x1] = q
                sy[y, x0:x1] = y
        n = (lp & ~st).astype(F)
        o = cv2.GaussianBlur((sx - gx) * n, (0, 0), sigmaX=0.4, sigmaY=2.6) / (
            cv2.GaussianBlur(n, (0, 0), sigmaX=0.4, sigmaY=2.6) + 1e-4
        )
        sx = np.where(n > 0, gx + o, sx).astype(F)
        a = np.where(n > 0, cv2.remap(tree.astype(F), sx, sy, cv2.INTER_LINEAR), a)
        s.sx, s.sy, s.full = sx, sy, G(a.astype(F), 0.8)
        s.near = G(cv2.dilate(tree.astype(np.uint8), el(30)).astype(F), 3.0)[..., None]

    def air(s, t):
        n = np.arange(N + 1)
        return np.interp(t % N, n, np.r_[s.lean, s.lean[0]]), np.interp(
            (t - 6) % N, n, np.r_[s.pow, s.pow[0]]
        )  # 这一刻往左倒多少（最大 1）、风多大

    def field(s, t, air=None):
        """第 t 帧每一处挪多少像素（成片宽），粗格子。air 换一条风：给它每一处的时刻，还回倒多少、风多大（转场用）。"""
        lean, pw = (air or s.air)(float(t) - s.late)
        lean, pw = lean.astype(F), pw.astype(F)[..., None]
        o = np.stack([-LEAN * lean, 0.16 * LEAN * np.abs(lean)], -1)
        for amp, m, c, q, calm in s.k:
            a = T2 * m * t / N
            o += amp * (calm + (1 - calm) * 2.1 * pw) * (c * np.cos(a) + q * np.sin(a))
        return o * s.A[..., None]

    def shift(s, t, air=None):
        """同上，放大到整幅（从第 Y0 行起）。"""
        d = s.field(t, air)
        h, w = s.V.shape
        M = F([[Q, 0, Q / 2 - 0.5], [0, Q, Q / 2 - 0.5]])
        return cv2.warpAffine(d.astype(F), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def draw(s, im, t, k=1.0, on=None, spark=1.0, air=None):
        """就地画。im 是树没动的整幅（uint8 或 float32）；k 动多少（0 不动）；spark 闪光有多少；air 见 field；on(树那一层, t) 在树上再添东西，跟着树一起动。"""
        c = im[ZY]
        v = c.astype(F)
        D = s.shift(t, air) * k
        h, w = s.V.shape
        tree = cv2.remap(v, s.sx, s.sy, cv2.INTER_LINEAR)
        if s.sp is not None and spark > 0:
            s.sp.draw(tree, t % N, spark)
        if on is not None:
            on(tree, t)
        lo = cv2.resize(v, (w // 8, h // 8), interpolation=cv2.INTER_AREA) * s.out
        mean = (G(lo, 3.0) + 1e-3 * G(lo, 14.0)) / (G(s.out, 3.0) + 1e-3 * G(s.out, 14.0) + 1e-6)[..., None]
        mean = cv2.resize(mean, (w, h), interpolation=cv2.INTER_LINEAR)
        back = cv2.remap(v, s.bx, s.by, cv2.INTER_LINEAR)
        back = (
            back + (np.clip(back, mean - 16, mean + 9) - back) * s.wet
        )  # 水面那边折过去要是碰到光点，压成普通的水色，不然会多出半颗
        back = v + (back - v) * s.need
        mx, my = s.gx - D[..., 0], s.gy - D[..., 1]
        u = cv2.remap(tree, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        a = cv2.remap(s.full, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)[..., None]
        o = back * (1 - a) + u * a
        o = v + (o - v) * s.on * (1 - s.Fr)
        c[:] = np.clip(np.rint(o), 0, 255).astype(np.uint8) if c.dtype == np.uint8 else np.clip(o, 0, 255)
        return im
