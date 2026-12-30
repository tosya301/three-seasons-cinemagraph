"""左边长头发：不扭原画那一整块，一缕一缕现画。每缕有自己的走向、粗细、尖梢和墨线，颜色取自原画。

每缕当成一根不会变长的绳子，只改每一小段的朝向，再从根部一段段接出去。
  风力 f(t)   参考片段里同一处头发被吹动的量，所以起风、停风的时间一致
  顺风        风越大，每一段越往风的方向（正左）转；越靠近发梢转得越多，也越晚
  回弹        发梢像挂在弹簧上，风停以后会多晃一两下再落下来
  波          从根部往发梢传的小波，平时慢而小，起风时快而大；相邻的缕错开一点，梢部就会时开时合
所有波在 840 帧里都走整数圈，首尾完全接得上。坐标是人物区两倍图的像素（1456×1176）。
"""

import cv2, numba, numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

W, H, NS, N = 1456, 1176, 56, 840
s = np.linspace(0, 1, NS)
T2 = 2 * np.pi
rgb = lambda *c: tuple(float(v) for v in c[::-1])
PAL = dict(
    base=rgb(127, 110, 102), dark=rgb(113, 95, 88), back=rgb(96, 80, 75), lit=rgb(228, 174, 126),
    hot=rgb(250, 221, 184), ink=rgb(38, 23, 19)
)
# 疏密照头顶的画法：大块平涂，线很少，只在快分叉的地方有一笔；画得太细碎会和头顶的头发对不上。松散靠束和束之间的缝、分开的发梢，不靠加线
# 每束：走向（从根到梢）、半宽、颜色、分出去的小缕 [(哪一侧, 粗细比, 从哪里分开, 长度比, 分开后多转多少)]、受光边宽、错开的相位、大风时朝哪个角度 to、
# k 根部和梢部各跟风转多少（0–1）。先写的在后面
LEFT = [
    dict(g=[(694, 548), (642, 592), (594, 644), (550, 698), (500, 742), (446, 768), (392, 770)], w=21, c="dark", peel=[(-1, 0.55, 0.45, 0.84, -0.29)], ph=3.6, to=170),
    dict(g=[(698, 488), (650, 516), (599, 564), (549, 622), (496, 676), (438, 706), (378, 716), (326, 698)], w=25, c="base", peel=[(1, 0.42, 0.52, 0.84, 0.44), (-1, 0.52, 0.42, 0.86, -0.44)], line=[(0.12, 0.14, 0.5)], ph=2.4, to=181),
    dict(g=[(648, 480), (586, 516), (526, 546), (474, 558), (422, 549), (383, 522), (364, 488)], w=2.8, c="base", ph=0.9, to=196, k=(0.3, 0.7)),
    dict(g=[(640, 470), (590, 502), (538, 517), (486, 510), (446, 480), (428, 440), (436, 408), (454, 398)], w=5.6, c="lit", ph=0.4, to=203, k=(0.45, 0.85)),
    dict(g=[(700, 450), (646, 474), (590, 506), (534, 548), (476, 592), (414, 626), (354, 638), (302, 624)], w=24, c="base", peel=[(1, 0.40, 0.55, 0.88, 0.40), (-1, 0.55, 0.42, 0.84, -0.44)], line=[(-0.15, 0.16, 0.5)], rim=8, ph=1.3, to=191),
    dict(g=[(664, 352), (643, 408), (608, 452), (558, 486), (498, 508), (438, 532), (388, 570), (352, 618)], w=11, c="base", peel=[(-1, 0.6, 0.42, 0.86, -0.36)], rim=6, ph=0.0, to=198),
    dict(g=[(598, 664), (554, 702), (514, 731), (476, 757), (442, 778), (411, 794), (382, 801)], w=7, c="base", rim=3.4, ph=4.4, to=180, z=-1)
]  # 从最下面那束后面伸出来，和外套上的扣绳错开


@numba.njit(cache=True, fastmath=True)
def paint(im, P, c):
    """把一个多边形按“每个像素被盖住的真实面积”涂上去。OpenCV 的抗锯齿会让细线在移动时忽粗忽细，这里不会。im 是预乘透明度的 float32 BGRA。"""
    h, w = im.shape[:2]
    n = len(P)
    y0 = max(int(np.floor(P[:, 1].min())), 0)
    y1 = min(int(np.ceil(P[:, 1].max())) + 1, h)
    x0 = max(int(np.floor(P[:, 0].min())) - 1, 0)
    x1 = min(int(np.ceil(P[:, 0].max())) + 3, w)
    if y1 <= y0 or x1 <= x0 + 3:
        return
    A = np.zeros((y1 - y0, x1 - x0 + 2), np.float64)
    mx = x1 - x0 - 2.0
    for i in range(n):
        ax, ay = P[i, 0] - x0, P[i, 1] - y0
        bx, by = P[(i + 1) % n, 0] - x0, P[(i + 1) % n, 1] - y0
        if ay == by:
            continue
        s = 1.0
        if ay > by:
            ax, ay, bx, by, s = bx, by, ax, ay, -1.0
        k = (bx - ax) / (by - ay)
        x = ax
        if ay < 0:
            x -= ay * k
            ay = 0.0
        for y in range(int(ay), min(y1 - y0, int(np.ceil(by)))):
            dy = min(y + 1.0, by) - max(float(y), ay)
            xn = x + k * dy
            d = dy * s
            p, q = min(max(min(x, xn), 0.0), mx), min(max(max(x, xn), 0.0), mx)
            i0 = int(np.floor(p))
            i1 = int(np.ceil(q))
            if i1 <= i0 + 1:
                f = 0.5 * (p + q) - i0
                A[y, i0] += d - d * f
                A[y, i0 + 1] += d * f
            else:
                r = 1 / (q - p)
                f0 = p - i0
                a0 = 0.5 * r * (1 - f0) ** 2
                f1 = q - i1 + 1
                am = 0.5 * r * f1 * f1
                A[y, i0] += d * a0
                if i1 == i0 + 2:
                    A[y, i0 + 1] += d * (1 - a0 - am)
                else:
                    a1 = r * (1.5 - f0)
                    A[y, i0 + 1] += d * (a1 - a0)
                    for j in range(i0 + 2, i1 - 1):
                        A[y, j] += d * r
                    A[y, i1 - 1] += d * (1 - (a1 + (i1 - i0 - 3) * r) - am)
                A[y, i1] += d * am
            x = xn
    for y in range(y1 - y0):
        t = 0.0
        for j in range(x1 - x0):
            t += A[y, j]
            a = min(abs(t), 1.0)
            if a > 0.002:
                for m in range(4):
                    im[y + y0, j + x0, m] = im[y + y0, j + x0, m] * (1 - a) + c[m] * a


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def resample(p, n=NS):
    p = np.array(p, float)
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = CubicSpline(u, p, bc_type="natural")(np.linspace(0, u[-1], 400))
    v = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    w = np.linspace(0, v[-1], n)
    return np.stack([np.interp(w, v, q[:, 0]), np.interp(w, v, q[:, 1])], 1), v[-1]


def normal(p):
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    return np.stack([-d[:, 1], d[:, 0]], 1)


def tap(k=0.42, q=1.25, root=0.6):
    return (root + (1 - root) * sm(0, k, s)) * np.maximum(1 - np.clip((s - k) / (1 - k), 0, 1) ** 1.55, 0) ** q


def bend(p, b, a0):
    d = np.diff(p, axis=0)
    a = b * np.clip((s[1:] - a0) / (1 - a0), 0, 1) ** 1.35
    c, sn = np.cos(a), np.sin(a)
    return np.r_[p[:1], p[0] + np.cumsum(np.stack([d[:, 0] * c - d[:, 1] * sn, d[:, 0] * sn + d[:, 1] * c], 1), 0)]


def part(p, f):
    n = f * (NS - 1)
    u = np.linspace(0, n, NS)
    i = np.arange(NS)
    return np.stack([np.interp(u, i, p[:, 0]), np.interp(u, i, p[:, 1])], 1)


def cover(P, box):
    """多边形在贴图的一个小窗里盖住每个像素的比例（0–1）。P 是贴图像素坐标。"""
    x0, y0, x1, y1 = box
    im = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    paint(im, np.array(P, np.float64) - [x0, y0] + 0.5, np.array([0.0, 0.0, 0.0, 1.0]))
    return im[..., 3:]


T = lambda p: np.array(p, float) * 2 + [-256, 64]  # 人物区像素 → 贴图像素


def stroke(p, w, n=70):
    """一笔：p 是正中的线（人物区像素），w 是沿线的半宽（贴图像素）。"""
    p, _ = resample(p, n)
    p = T(p)
    m = normal(p)
    w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w)[:, None]
    return np.r_[p + m * w, (p - m * w)[::-1]]


def redraw(tex, box, e, hw, ink, out, seed, fill, crease=None):
    """把贴图上一段外轮廓重描一遍。e 是线的中心、hw 是半宽，out 是线外要清空的那边的两个远角，seed 是取料子颜色的地方，fill 是线里面要补成这种颜色的几块，crease 是要重描的褶线（中心, 半宽）。"""
    x0, y0, x1, y1 = box
    v = tex[y0:y1, x0:x1].astype(np.float32)
    c = v[..., :3]
    dark = cv2.dilate(((v[..., 3] < 250) | (c.max(2) < 72)).astype(np.uint8), np.ones((5, 5), np.uint8))
    sx, sy = seed[0] - x0, seed[1] - y0
    med = np.median(c[sy - 4 : sy + 5, sx - 4 : sx + 5].reshape(-1, 3), 0)
    ok = ((dark == 0) & (np.abs(c - med).max(2) < 34)).astype(np.float32)
    a = b = 0
    for g, k in ((4, 1), (12, 0.02), (40, 0.0005)):
        a = a + k * cv2.GaussianBlur(c * ok[..., None], (0, 0), g)
        b = b + k * cv2.GaussianBlur(ok, (0, 0), g)
    cloth = np.dstack([a / np.maximum(b, 1e-9)[..., None], np.full(b.shape, 255.0, np.float32)])

    def line(p, w):
        t = np.linspace(0, 1, len(p))
        s = np.linspace(0, 1, 60)
        p = np.stack([PchipInterpolator(t, np.array(p, float)[:, i])(s) for i in (0, 1)], 1)
        w = PchipInterpolator(t, w)(s)[:, None]
        n = normal(p)
        return p, np.r_[p + n * w, (p - n * w)[::-1]]

    for P in fill:
        m = cover(P, box)
        v = v * (1 - m) + cloth * m
    p, L = line(e, hw)
    v = v * (1 - cover(np.r_[p, out], box))
    ink = np.float32([*ink, 255])
    for Q in [L] if crease is None else [L, line(*crease)[1]]:
        m = cover(Q, box)
        v = v * (1 - m) + ink * m
    tex = tex.copy()
    tex[y0:y1, x0:x1] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return tex


def trim(tex):
    """右袖外沿：贴着头发的一截粗黑线、一小块头发颜色去掉，接着上下两头的细线描顺。"""
    e = [
        (1721.4, 1358), (1728.4, 1370), (1736.6, 1382), (1744.6, 1395), (1750.2, 1408), (1755.4, 1420),
        (1762.4, 1433), (1770.2, 1445), (1778.2, 1458), (1784.6, 1470)
    ]
    p = np.array(e)
    tex = redraw(
        tex, (1690, 1340, 1800, 1484), e, [1.6, 1.7, 1.8, 1.9, 1.9, 1.9, 1.9, 1.8, 1.6, 1.4], (22, 26, 44),
        [(1806, 1470), (1806, 1358)], (1732, 1400), [np.r_[p, (p - [9, 0])[::-1]]]
    )
    return tex


def shoulder(tex):
    """左肩：画上有一缕细发压在外套上，把肩线断成一个台阶。头发改成现画以后，照袖子的走向接成一条斜线，留下的短线头一起补掉。"""
    e = [
        (1038.5, 1066), (1029.5, 1080), (1020.5, 1094), (1012, 1108), (1004, 1122), (996.5, 1136), (989.4, 1148),
        (981.4, 1160), (974.2, 1172), (968.2, 1184), (962.9, 1196), (958.1, 1208), (955.8, 1214)
    ]
    body = np.r_[np.array(e[:7]), [(1002, 1142), (1034, 1133), (1048, 1131), (1051, 1110), (1051, 1066)]]
    return redraw(
        tex, (940, 1056, 1092, 1226), e, [2.1] * 13, (20, 24, 40), [(930, 1214), (930, 1066)], (1008, 1160),
        [body, [(1049, 1094), (1069, 1094), (1069, 1110), (1049, 1110)], [(1030, 1128), (1047, 1128), (1044, 1150), (1035, 1167), (1029, 1177), (1024, 1183), (1019, 1182), (1027, 1158)]],
        ([(1041.6, 1123), (1039.8, 1133.5), (1037.2, 1144), (1034.7, 1153), (1031.7, 1162), (1028.5, 1171), (1025.2, 1180)], [0.1, 0.9, 1.5, 1.7, 1.5, 0.9, 0.1])
    )


def waves(r, gust, ph0, thin):
    """慢慢地整缕晃、往梢部传的波、更细的抖：(平时每秒几下, 大风再加, 平时几度, 大风再加几度, 从根到梢差多少)。都在 840 帧里走整数圈。"""
    out = []
    for n0, n1, amp, gu, kp in (
        (0.34, 0.35, 2.6, 2.2, 1.9),
        (0.62, 0.95, 4.6, 7.4, 5.2),
        (1.15, 1.3, 1.7 if thin else 0.7, 3.6 if thin else 1.5, 9.0),
    ):
        v = n0 * r.uniform(0.94, 1.06) + n1 * gust
        ph = np.cumsum(v) / 60
        tot = max(round(ph[-1]), 1)
        ph = ph * tot / ph[-1]
        out.append((T2 * ph + ph0 * (1 if n1 < 1 else 1.4) + r.uniform(-0.35, 0.35), np.radians(amp + gu * gust), kp))
    return out


class Strands:
    def __init__(h, M):
        """M 是 动作.Motion。先把风和每缕的反应一次算好，之后按帧取。"""
        from film.common.motion import U

        np.arange(N)
        g = lambda v, a: np.real(np.fft.ifft(np.fft.fft(v) * np.exp(-0.5 * (T2 * np.fft.fftfreq(N) * a) ** 2)))
        a, b = M.D0("左上", *U(520, 860)) * 2, M.D0("左下", *U(560, 1080)) * 2
        f = -(a + b) @ [0.3, 0.4]
        f = g(f - f[0], 3.0)
        f = f / f.max()
        h.f = f = g(
            np.where(f > 0, f * (1.9 - 0.9 * f), f), 5.0
        )  # 弱风也要看得出来：第二阵风在原片只有第一阵的四成多，照搬过来头发几乎不抬
        if hasattr(M, "风"):
            h.f = f = M.风  # 冬夜版：风是另外写的，不用原片量的
        gust = np.clip(f, 0, 1)
        h.gust = gust
        w = T2 * np.fft.fftfreq(N) * 60
        h.items = []
        r = np.random.default_rng(7)
        for q in LEFT:
            P, Ln = resample(q["g"])
            d = np.diff(P, axis=0)
            th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            o = dict(q)
            o.update(root=P[0], seg=Ln / (NS - 1), th=th, thin=q["w"] < 6)
            w0, z = T2 * r.uniform(0.75, 1.05), r.uniform(0.5, 0.62)
            o["slow"] = np.real(np.fft.ifft(np.fft.fft(f) * w0**2 / (w0**2 - w**2 + 2j * z * w0 * w)))
            o["late"] = r.uniform(-3, 3)
            o["wave"] = waves(r, gust, q["ph"], o["thin"])
            o["pb"] = [(r.uniform(0, T2), r.uniform(0.8, 1.25)) for _ in q.get("peel", ())]
            h.items.append(o)
        h.m = s[1:]
        h.tone = (1.02 - 0.075 * sm(470, 770, np.arange(H, dtype=np.float32)))[
            :, None, None
        ]  # 每段的位置；上亮下暗，和原画头发一样的渐变

    def at(h, v, t):
        return np.interp(t % N, np.arange(N + 1), np.r_[v, v[0]])

    def curve(h, o, t, D):
        """第 t 帧这一缕的中心线。D(x, y) 给出身体在根部的位移。"""
        m = h.m
        lag = 3 + 13 * m + o["late"]
        q = m**0.8
        f = h.at(h.f, t + 7 - lag) * (1 - q) + h.at(o["slow"], t + 13 - lag * 0.6) * q
        to = np.radians(o["to"] + (0 if o["thin"] else 12 * np.sin(5.3 * m + o["ph"])))
        k0, k1 = o.get("k", (0.12, 0.64))
        k = k0 + (k1 - k0) * sm(0, 0.75, m)
        dn = np.radians(96)
        df = to - o["th"]
        th = o["th"] + np.where(f > 0, k * f * np.clip(df, -1.2, 1.2), -k * f * 0.5 * np.clip(dn - o["th"], -1, 1))
        amp = 1.35 if o["thin"] else 1
        for ph, a, kp in o["wave"]:
            th = th + amp * h.at(a, t) * m**0.85 * np.sin(h.phase(ph, t) - kp * m)
        r = o["root"] + D(*o["root"])
        return np.r_[r[None], r + np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * o["seg"], 0)]

    def phase(h, ph, t):
        t = t % N
        i = int(t)
        a = ph[i]
        b = ph[i + 1] if i + 1 < N else ph[0] + T2 * round((ph[-1] - ph[0]) / T2 + 0.5 / N)
        return a + (b - a) * (t - i)

    def draw(h, t, D):
        """左边的头发，预乘透明度的 BGRA，2 倍图大小。"""
        P = PAL
        im = np.zeros((H, W, 4), np.float32)

        def band(p, n, a, b, c):
            paint(im, np.r_[p + n * a[:, None], (p - n * b[:, None])[::-1]] + 0.5, np.array(c + (255.0,)))

        for o in sorted(
            h.items, key=lambda o: o.get("z", 0)
        ):  # 先画的在后面；z 只管前后，不动 LEFT 的顺序（顺序一变，每束的随机数就全变了）
            G = h.curve(o, t, D)
            n = normal(G)
            w0 = o["w"]
            if o["thin"]:
                w = w0 * tap(0.35, root=0.15)
                l = 1.5 * (0.35 + 0.65 * np.sin(np.pi * s) ** 0.5)
                band(G, n, w + l, w + l, P["ink"])
                band(G, n, w, w, P[o["c"]])
                continue
            tp = tap()
            L = []
            for (sd, ra, sep, ln, b), (p0, pa) in zip(o.get("peel", ()), o["pb"]):
                b = b * (
                    1 + 0.35 * np.sin(h.phase(o["wave"][1][0], t) + p0) + 0.5 * h.at(h.gust, t - 8)
                ) + 0.1 * pa * np.sin(h.phase(o["wave"][0][0], t) + p0)
                c = G + n * (sd * w0 * np.maximum(tp, 0.25) * (1 - 0.62 * ra))[:, None]
                L.append(
                    (bend(part(c, ln), b, min(sep / ln, 0.9)), w0 * ra * tap(max(0.42, 0.5 * sep / ln)), sep / ln)
                )
            L.append((G, w0 * tp, 1.0))
            lw = 2.1 * (1 - 0.75 * s**2)
            first = min([x[2] for x in L])
            for p, w, _ in L:
                band(p, normal(p), w + lw, w + lw, P["ink"])
            for j, (p, w, sep) in enumerate(L):
                q = normal(p)
                main = j == len(L) - 1
                l = lw * 0.8 * sm((first if main else sep) * 0.66, (first if main else sep) * 1.05, s)
                band(p, q, w + l, w + l, P["ink"])
                band(p, q, w, w, P[o["c"]])
                if main and "rim" in o:
                    b = np.minimum(o["rim"] * np.sin(np.pi * np.clip(s, 0, 1)) ** 0.7, 1.7 * w)
                    band(p, q, w, -(w - b), P["lit"])
            for c, a, b in o.get("line", ()):
                m = np.clip((s - a) / (b - a), 0, 1)
                u = 1.2 * np.sin(np.pi * m) ** 0.8 * ((s > a) & (s < b))
                band(G + n * (w0 * tp * c)[:, None], n, u, u, P["ink"])
        im[..., :3] *= h.tone
        return im
