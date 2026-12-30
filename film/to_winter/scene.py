"""入冬：秋天最后一帧到冬天第一帧之间那 8 秒（480 帧），镜头不动。

第 0 帧接秋天（秋天首尾相接，所以就是它的第 0 帧），第 479 帧是冬夜的第 839 帧，下一帧就是冬夜从头开始。
  0–100    还是秋天，风慢慢起来
  100–240  大风：树上、镜头前的叶子被吹走，天从白天沉到傍晚；她闭上眼，一把叶子扫过，外套换成冬天的
  240–300  入夜，路灯一盏盏亮，窗户跟着亮；叶子渐渐没了，开始飘雪；她睁开眼
  280–470  雪积到石墙、树枝、屋顶上，最后和冬夜那段完全一样

用法：python -m film.to_winter.scene 换衣              先算每个像素第几帧换外套，写 work/to_winter/换衣.npy
      python -m film.to_winter.scene 静帧 0 120        每帧一张 JPG，写到 work/to_winter/预览/
      python -m film.to_winter.scene 全片              写 work/to_winter/成片.npy（480×2168×2880×3）
要先有 work/autumn/、work/winter/ 和 plates.py 算的底子。
"""

import cv2, numba, numpy as np, sys, os, time
from pathlib import Path
from types import SimpleNamespace as NSpace
from film.to_winter.motion import *
from film.to_winter.gust import Leaves, Brush, Canopy, Bits, tone
from film.to_winter.plates import LAMPS, LAMP_ON, day
from film.to_winter.lamps import Lamps, DAY as LAMP
from film.to_winter.poles import night3, Sea
from film.to_winter.bare_branches import bare, WOOD
from film.winter import bokeh as 灯斑
from film.winter.scene import Scene as WinterScene, SEA
from film.to_winter.clip_leaves import HILL as FILMHILL
from film.winter.snow import Snow, LAMPS as GLOW, COOL, WARM
from scipy.interpolate import PchipInterpolator
from film.common.files import TO_WINTER, WORK, write

W, H = 2880, 2168
REG = np.s_[RY0 * 2 : RY1 * 2, RX0 * 2 : RX1 * 2]
# —— 光：L 是入夜多少（0 白天、1 深夜），TINT 是路上经过的颜色（BGR 倍数）——
_L = PchipInterpolator([84, 112, 140, 170, 200, 230, 262, 304], [0, 0.035, 0.14, 0.31, 0.51, 0.72, 0.91, 1])
_T = PchipInterpolator(
    [84, 118, 150, 180, 205, 230, 258, 304],
    [(1, 1, 1), (0.90, 0.945, 1.045), (0.79, 0.835, 1.08), (0.745, 0.72, 1.07), (0.80, 0.72, 1.02), (0.93, 0.81, 0.93), (1.05, 0.93, 0.89), (1, 1, 1)]
)
_H = PchipInterpolator(
    [84, 118, 150, 180, 205, 230, 258, 304],
    [(1, 1, 1), (0.80, 0.95, 1.07), (0.60, 0.88, 1.14), (0.60, 0.76, 1.16), (0.74, 0.73, 1.06), (0.93, 0.81, 0.93), (1.05, 0.93, 0.89), (1, 1, 1)]
)  # 亮的地方（海面反光、受光的石头）更金；整张一起偏金的话，青色的海和山会发绿
_S0 = PchipInterpolator(
    [84, 108, 130, 160, 190, 225, 258, 300],
    [(188, 182, 172), (194, 186, 174), (208, 194, 174), (200, 178, 160), (166, 128, 134), (134, 88, 86), (118, 80, 56), (112, 80, 48)]
)  # 天顶
_S1 = PchipInterpolator(
    [84, 108, 130, 160, 190, 225, 258, 300],
    [(184, 184, 180), (190, 194, 196), (188, 212, 232), (130, 192, 250), (92, 146, 246), (112, 106, 204), (130, 98, 104), (120, 92, 60)]
)  # 山脊上方


def light(t):
    u = lambda a, b: float(np.clip(t, a, b))
    return float(np.clip(_L(u(84, 304)), 0, 1)), F(_T(u(84, 304)))


def sun(t):
    return F(_H(float(np.clip(t, 84, 304))))


def sky(t):
    u = float(np.clip(t, 84, 300))
    return (
        F(_S0(u)),
        F(_S1(u)),
        float(1 - sm(248, 300, t)) * 0.9,
    )  # 天从叶子后面露出来的第一刻就用画好的颜色：夜里的天提亮成白天会是青的，一加金光就发绿


@numba.njit(cache=True, fastmath=True)
def relight(D, K, z, zl, S, y0, bn, lr, cl, cw, sw, cz, cr, L, tint, hi, skm, ridge, s0, s1, sk, out):
    """每个像素：秋天的颜色按入夜程度换光（A），再按 sw 换成叶子落光的样子（B），最后乘上当时天光的颜色（tint；亮而不青的地方用 hi，看红色那一路有多亮）。K 存的是四分之一大小，边用边放大。z：哪里是海；zl：海前面还挡着树冠的地方，叶子掉光以前不算海。cz：镜头前虚焦的枫叶，按叶子的颜色变暗，不按背景。"""
    H, W = D.shape[:2]
    h, w = K.shape[:2]
    ln = np.zeros(256, np.float32)
    M = 1 - L
    for i in range(256):
        ln[i] = np.log(max(i, 2))
    row = np.zeros((w, 12), np.float32)
    k = np.zeros(12, np.float32)
    o = np.zeros(3, np.float32)
    for y in range(H):
        v = min(max((y + 0.5) / 4 - 0.5, 0.0), h - 1.001)
        j = int(v)
        f = np.float32(v - j)
        inS = y0 <= y < y0 + S.shape[0]
        if L > 0:
            for x in range(w):
                for c in range(12):
                    row[x, c] = K[j, x, c] * (1 - f) + K[j + 1, x, c] * f
        for x in range(W):
            lf = cz[y, x] if y < cz.shape[0] else np.float32(0.0)
            q = sw[y, x]
            zz = z[y, x] if inS else np.float32(0.0)
            if L > 0 and q < 1:
                u = min(max((x + 0.5) / 4 - 0.5, 0.0), w - 1.001)
                i = int(u)
                g = np.float32(u - i)
                for c in range(12):
                    k[c] = row[i, c] * (1 - g) + row[i + 1, c] * g
            sv = sk * skm[y, x]
            for c in range(3):
                a = np.float32(0.0)
                b = np.float32(0.0)
                if q < 1:
                    if L > 0:
                        n = k[c] * D[y, x, 0] + k[3 + c] * D[y, x, 1] + k[6 + c] * D[y, x, 2] + k[9 + c] * 255
                        n = min(max(n, 3.0), 255.0)
                        if zz > 0:
                            u1 = zz * (1 - zl[y, x])
                            n = n * (1 - u1) + S[y - y0, x, c] * u1
                        a = np.exp(M * ln[D[y, x, c]] + L * np.log(max(n, 2.0))) if M > 0 else n
                    else:
                        a = np.float32(D[y, x, c])
                    if lf > 0:
                        a = a * (1 - lf) + D[y, x, c] * cr[c] * lf
                if q > 0:
                    b = np.float32(bn[y, x, c])
                    if zz > 0:
                        b = b * (1 - zz) + S[y - y0, x, c] * zz
                    if M > 0:
                        b = min(
                            b * np.exp(M * lr[y, x, c] + (cw * cl[y, x, c] if y < cl.shape[0] else np.float32(0.0))),
                            255.0,
                        )
                o[c] = a * (1 - q) + b * (1 - sv) * q
            u = min(max((o[2] - 124) / 92, 0.0), 1.0)
            u = u * u * (3 - 2 * u) * (1 - lf * (1 - q))
            r = min(max(y / ridge[x], 0.0), 1.0)
            r = r * r * r * (3 - 2 * r)
            for c in range(3):
                out[y, x, c] = o[c] * (tint[c] + (hi[c] - tint[c]) * u) + (s0[c] + (s1[c] - s0[c]) * r) * sv * q


@numba.njit(cache=True, fastmath=True)
def grow(c, P, tint, ts, tn, tl, td, dk, cap, rest, t):
    """积雪、亮灯、最后完全变成冬夜那张底图。ts、tl、td：每个像素几时积雪（tn 帧变白）、几时亮灯、几时轮到那盏路灯；dk：路灯的光圈；cap：灯顶上的雪，灯先亮、雪后积，没积之前是深色的铁顶。"""
    for y in range(c.shape[0]):
        for x in range(c.shape[1]):
            g = np.float32(rest)
            l = np.float32(0.0)
            if t > ts[y, x]:
                u = min((t - ts[y, x]) / tn[y, x], 1.0)
                g = max(g, u * u * (3 - 2 * u))
            if t > tl[y, x]:
                u = min((t - tl[y, x]) / 8, 1.0)
                l = max(l, u)
            if dk[y, x] > 0 and t > td[y, x]:
                u = min((t - td[y, x]) / 12, 1.0)
                l = max(l, dk[y, x] * u * (2 - u))
            if cap[y, x] > 0 and l > 0:
                for k in range(3):
                    c[y, x, k] += (P[y, x, k] * (1 - 0.74 * cap[y, x]) * tint[k] - c[y, x, k]) * l
            else:
                g = max(g, l)
            if g > 0:
                for k in range(3):
                    c[y, x, k] += (P[y, x, k] * tint[k] - c[y, x, k]) * g


class Flakes(Snow):
    """和冬夜那支是同一批雪花、同一条路，只是一片片陆续出现；风的累计从冬夜开头往回推，最后一帧位置严丝合缝。"""

    def __init__(s, wind, bridge):
        super().__init__(wind)
        m = wind.mean()
        g = s.g.copy()
        w = np.r_[bridge, wind[0]]
        b = s.g[0]
        for i in range(N - 1, OFF - 1, -1):
            b = b - (w[i + 1] - m)
            g[i] = b
        s.g = g
        r = np.random.default_rng(31)
        for k, q in s.it.items():
            for o in q:
                o["b"] = 236 + 190 * r.beta(1.25, 1.35) if k in ("远", "中") else r.uniform(300, 410)
                o["top"] = k in ("前", "近", "中")
        # 风还没停的时候，从右边横着刮进来的小雪
        n = 230
        s.bl = dict(
            t0=226 + 92 * r.beta(1.6, 1.9, n),
            y=r.uniform(-500, H - 200, n),
            r=r.uniform(2.2, 6.6, n),
            sp=r.uniform(0.55, 1.25, n),
            fall=r.uniform(2.4, 5.2, n),
            ph=r.uniform(0, T2, n),
            a=r.uniform(0.5, 0.92, n),
            front=r.random(n) < 0.3,
        )
        s.wd = bridge[OFF:]
        s.cg = np.cumsum(s.wd)

    def show(s, o, t):
        """这片雪出现了多少：从画面上方进来的一律可见，其余在 b 那一刻淡淡地显出来。"""
        p = (o["ph"] + o["rate"] * (OFF + t)) % 1
        born = t - p / o["rate"]
        return 1.0 if o["top"] and born >= 240 else float(sm(o["b"], o["b"] + 30, t))

    def dot(s, c, x, y, r, f, a, cover=None, vx=0.0, vy=0.0):
        e = int(r + f + 2 + max(abs(vx), abs(vy)) / 2)
        x0, y0, x1, y1 = max(int(x) - e, 0), max(int(y) - e, 0), min(int(x) + e + 1, W), min(int(y) + e + 1, H)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        X = np.arange(x0, x1, dtype=F)[None] + 0.5 - F(x)
        Y = np.arange(y0, y1, dtype=F)[:, None] + 0.5 - F(y)
        l = np.hypot(vx, vy)
        if l > 1:
            ux, uy = vx / l, vy / l
            h = np.clip(X * ux + Y * uy, -l / 2, l / 2)
            d = np.hypot(X - h * ux, Y - h * uy)
            a = a * (r * 2 / (r * 2 + l)) ** 0.6
        else:
            d = np.hypot(X, Y)
        v = np.clip((r + f / 2 - d) / f, 0, 1)
        v = v * v * (3 - 2 * v)
        w = float(np.exp(-(((GLOW - F([x, y])) ** 2).sum(1) / (2 * 150.0**2))).max()) if f < 10 else 0.0
        v = v * min(a * (1 + 0.35 * w), 1.0)
        if cover is not None:
            v = v * (1 - cover[y0:y1, x0:x1])
        z = c[y0:y1, x0:x1]
        z += (COOL + (WARM - COOL) * (0.9 * w) - z) * v[..., None]

    def paint(s, c, t, kinds, cover=None):
        for k in kinds:
            for o in s.it[k]:
                a = s.show(o, t)
                if a > 0:
                    x, y = s.at(o, OFF + t)
                    s.dot(c, x, y, o["r"], o["soft"], o["a"] * a, cover)

    def blow(s, c, t, front, cover=None):
        q = s.bl
        cg = lambda u: np.interp(u, np.arange(T), s.cg)
        u = t - q["t0"]
        for i in np.where((u > 0) & (u < 260) & (q["front"] == front))[0]:
            sp = q["sp"][i]
            d = lambda u: sp * (3.0 * u + 34 * (cg(q["t0"][i] + u) - cg(q["t0"][i])))
            x = W + 30 - d(u[i])
            y = q["y"][i] + sp * q["fall"][i] * u[i] + 10 * np.sin(0.05 * u[i] + q["ph"][i])
            if x < -30 or y > H + 30:
                continue
            v = d(u[i] + 0.22) - d(u[i])
            s.dot(
                c,
                x,
                y,
                q["r"][i],
                3.4,
                q["a"][i] * float((1 - sm(90, 230, u[i])) * (1 - sm(410, 472, t))),
                cover,
                -v,
                sp * q["fall"][i] * 0.22,
            )  # 第 472 帧以前都淡完，不然接到冬天那一帧会一起消失


class Bridge:
    def __init__(s, S, q=4):
        s.S = S = Path(S)
        O = S / "to_winter"
        ld = lambda n: np.load(O / f"{n}.npy")
        s.g = Girl(q)
        s.K = ld("K")[2::4, 2::4].astype(F).copy()
        s.bn = ld("夜枝")
        s.lr = ld("昼比").astype(F)
        s.cl = ld("暮差").astype(F)
        s.leaf = ld("叶").astype(F)
        s.snowt = ld("雪").astype(F)
        s.snown = ld("雪慢").astype(F)
        s.lamp = ld("灯").astype(F)
        s.tree = ld("树")
        sea = cv2.GaussianBlur(ld("海").astype(F), (0, 0), 1.2)
        s.disc = ld("灯圈").astype(F) / 255
        s.cap = cv2.GaussianBlur(ld("灯帽").astype(F), (0, 0), 0.8)
        s.crown = cv2.GaussianBlur(ld("海前叶").astype(F), (0, 0), 1.0)
        X, Y = np.meshgrid(np.arange(W, dtype=F), np.arange(H, dtype=F))
        s.td = np.full((H, W), 999, F)
        for (a, b, r), o in zip(LAMPS, LAMP_ON):
            s.td[np.hypot(X - a, Y - b) < r + 4] = o
        s.seaz = sea
        k = ld("天")
        s.ridge = np.maximum(k.sum(0), 1).astype(F)
        s.skm = cv2.GaussianBlur(
            np.r_[np.repeat(k[:1], 3, 0), k[:-3]].astype(F), (0, 0), 1.3
        )  # 往下多盖 3 个像素，盖住山脊上一条浅色的毛边
        s.zone = cv2.GaussianBlur(ld("枝叶").astype(F), (0, 0), 10)
        s.o2 = np.load(S / "autumn/原片.npy", mmap_mode="r")
        s.bg = np.load(S / "autumn/底_景.npy", mmap_mode="r")
        s.fly = np.load(S / "autumn/底_叶.npy", mmap_mode="r")
        s.w = NSpace(M=s.g.V)
        WinterScene.plate(s.w, S / "winter")
        night3(s.w.P)
        s.w.sea = Sea(s.w.sea)
        s.snow = Flakes(s.g.W.风, s.g.V.风)
        s.lv, s.br, s.cn = (Leaves(), Brush(), Canopy(s.zone, Path(__file__).with_name("sway.npz"), s.o2[0]))
        s.own = np.load(O / "原叶.npy", mmap_mode="r")
        v = ld("远景").astype(F)
        s.far = v[..., :3]
        h = np.zeros(v.shape[:2], np.uint8)
        cv2.fillPoly(h, [np.int32(FILMHILL)], 1)
        h = (v[..., 3] > 0).astype(np.uint8) * (1 - h)
        e = (cv2.distanceTransform(h, cv2.DIST_L2, 5) < 60) & (
            cv2.GaussianBlur(v[..., 2] - v[..., 0], (0, 0), 2) > -8
        )
        h[cv2.dilate(e.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0] = 0
        s.fok = cv2.GaussianBlur(
            cv2.erode(h, np.ones((9, 9), np.uint8)).astype(F), (0, 0), 3
        )  # 靠近枝叶的边上还留着一点叶子颜色的，不用
        s.pat = np.load(O / "远叶.npy", allow_pickle=True)
        s.bt = Bits(s.leaf, s.tree, day(S))
        f = O / "换衣.npy"
        if not f.exists():
            np.save(f, s.br.cover(RX0 * 2, RY0 * 2, RX1 * 2, RY1 * 2)[0].astype(F))
        v = np.load(f)
        s.swap = cv2.GaussianBlur(np.minimum(v, cv2.GaussianBlur(v, (0, 0), 26) + 3), (0, 0), 3)
        s.slow = np.where(s.tree > 0, 6, 34).astype(F)  # 树上的叶子几帧就没了，别处慢慢过渡
        s.wood, s.away, _ = bare()
        s.lp = Lamps(S)
        P = s.w.P.copy()
        P[SEA[0] : SEA[1]] = s.w.sea[0]
        s.lp.poles.night(P, LAMP_ON, [q[1] for q in LAMP])
        v = np.zeros((H, W, 3), np.uint8)
        v[: len(s.far)] = s.far
        s.far = s.lp(v)[: len(s.far)].astype(F)  # 远山那张干净底图上也有一盏灯

    def src(s, t):
        v = np.array(s.o2[t])
        v[REG] = s.bg[t]
        return s.lp(v)

    def back(s, t):
        """人物身后的一切（float32）。"""
        L, tint = light(t)
        D = s.src(t)
        ahead = s.lp.poles.h
        on = np.clip((t - s.td) / 12, 0, 1)
        P = None
        if t < 84:
            return D.astype(F), L, tint, D
        D0 = D
        own = s.own[t - 84] if t < 300 else None
        own = own if own is not None and own.any() else None
        pat = s.pat[t - 84] if t < 300 else []
        zn = s.cn.area(t)
        n = len(s.far)
        k = np.zeros((n, W), F)
        for x, y, v in pat:
            z = k[y : y + v.shape[0], x : x + v.shape[1]]
            z[:] = np.maximum(z, v[..., 3] / F(255))
        k = (
            np.maximum(cv2.GaussianBlur(cv2.dilate(k, np.ones((13, 13), np.uint8)), (0, 0), 3), sm(132, 150, t))
            * s.fok
            * (1 - sm(0.02, 0.25, zn[:n]))
        )
        k = k[..., None]
        D = D.copy()
        D[:n] = np.rint(D[:n] * (1 - k) + s.far * k).astype(
            np.uint8
        )  # 远山先换成没有飞叶的干净背景，飞叶另外贴回来，免得换光以后留黑边
        sw = np.clip((t - s.leaf) / s.slow, 0, 1)
        sw = sw * sw * (3 - 2 * sw)
        g, gs = s.cn.gone(t), s.cn.gone(t, 9.0)
        n = s.cn.BOT
        lf = s.cn.leafy(D[:n], zn)
        half = lambda v: cv2.resize(v, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        lf2 = (
            np.maximum(
                lf, cv2.resize(cv2.GaussianBlur(cv2.dilate(half(lf), np.ones((7, 7), np.uint8)), (0, 0), 1.6), (W, n))
            )
            * zn
        )
        w = np.maximum(
            g * np.minimum(lf2 * 1.3, 1),
            sm(0.12, 0.82, cv2.resize(cv2.GaussianBlur(half(gs), (0, 0), 15), (W, n)))
            * zn
            * (1 - sm(0.5, 0.9, lf) * (1 - g)),
        )  # 叶子边上的虚边跟着叶子一起让开，不然会留一圈白线；叶子之间的雾气大范围慢慢散，看不出从哪里开始
        sw[:n] = np.maximum(sw[:n], w)
        s.stay = ((1 - g) * lf)[:664] if t < 250 else None
        a = float(sm(300, 396, t))
        q = s.w.sea[t]
        if a > 0:
            q = np.rint(q * (1 - a) + s.w.sea[OFF + t].astype(F) * a).astype(np.uint8) if a < 1 else s.w.sea[OFF + t]
        if (e := s.cn.low(t)) > 0 and t < 250:
            v = lf[..., None] * e
            D[:n] = np.rint(D[:n] * (1 - v) + s.cn.dull(D[:n], lf) * v).astype(np.uint8)
        q = np.ascontiguousarray(q)
        z = s.seaz * (1 - s.disc * (1 - on))
        s0, s1, sk = sky(t)
        c = np.empty((H, W, 3), F)
        relight(
            D,
            s.K,
            z.astype(F),
            s.crown,
            q,
            SEA[0],
            s.bn,
            s.lr,
            s.cl,
            F(L * (1 - sm(0.62, 0.97, L))),
            sw.astype(F),
            lf.astype(F),
            (tone(L, tint) / tint).astype(F),
            F(L),
            tint,
            sun(t),
            s.skm,
            s.ridge,
            s0,
            s1,
            F(sk),
            c,
        )
        if t > 240:
            P = s.w.P.copy()
            P[SEA[0] : SEA[1]] = q
            for zz, v in s.w.fix:
                P[zz] = v
            grow(c, P, tint, s.snowt, s.snown, s.lamp, s.td, s.disc, s.cap, float(sm(372, 470, t)), float(t))
        s.lp.poles.draw(c, t, L, tint, ahead, P, float(sm(372, 470, t)))
        for x, y, v in pat:
            z = c[y : y + v.shape[0], x : x + v.shape[1]]
            a = v.astype(F) * float(1 - sm(276, 300, t))
            z[:] = z * (1 - a[..., 3:] / 255) + a[..., :3] * tone(L, tint)
        if own is not None:
            a = own[..., None].astype(F) / 255 * float(1 - sm(276, 300, t))
            c = c * (1 - a) + D0 * tone(L, tint) * a  # 原片自己的飞叶，画在最上面，不跟着树一起消失
        return c, L, tint, D

    def branches(s, c, t, tint):
        """镜头前的树枝：大风里从上面压进画面，还挂着的枫叶挡在它前面；雪从枝条往外长，长满就是冬夜那支里的样子。天黑以后枝上的小灯一颗颗亮起来（winter/bokeh.py）。"""
        if t < 156:
            return
        w = s.w
        X = w.BX
        p = T2 * (OFF + t) / N
        f = float(np.interp((OFF + t - 4) % N, np.arange(N + 1), np.r_[w.M.风, w.M.风[0]]))
        u = np.clip((t - 158 - 22 * np.abs(X[0] - 1900) / 1900) / 86, 0, 1)
        drop = -690 * (1 - u) ** 2.6 * np.cos(u * 3.3)
        dx = w.bw * (
            -15 * f + 2.0 * np.sin(5 * p + X * 0.0035) + 1.0 * np.sin(11 * p + X * 0.008 + 1.0) * (0.6 + 1.2 * f)
        )
        dy = (
            w.bw
            * (
                4.5 * f+ 1.5 * np.sin(4 * p + X * 0.003 + 1.3)+ 0.8 * np.sin(9 * p - X * 0.006 + 0.4) * (0.6 + 1.2 * f)
            )
            + drop[None]
        )
        m = (X - dx + drop[None] * 0.10).astype(F), (w.BY - dy).astype(F)
        r = lambda v: cv2.remap(v, *m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        e = float(np.clip((t - 306) / 136, 0, 1))
        n = len(X)
        if e >= 1:
            a = r(w.ba)[..., None]
            c[:n] = c[:n] * (1 - a) + r(w.bc) * tint * a
            灯斑.draw(c, OFF + t, dx, dy, 灯斑.dusk(t))
            return
        wa = r(s.wood)
        hold = 1.0 if s.stay is None else 1 - s.stay
        if e <= 0:
            a = (wa * hold)[..., None]
            c[:n] = c[:n] * (1 - a) + WOOD * tint * a
            灯斑.draw(c, OFF + t, dx, dy, 灯斑.dusk(t))
            return
        k = np.clip((e * 78 - r(s.away)) / 9, 0, 1)
        q = (r(w.ba) * k)[..., None]
        a = (wa * (1 - k))[..., None]
        c[:n] = c[:n] * (1 - a - q) + WOOD * tint * a + r(w.bc) * tint * q
        灯斑.draw(c, OFF + t, dx, dy, 灯斑.dusk(t))

    def frame(s, t):
        c, L, tint, D = s.back(t)
        col = tone(L, tint)
        sn = s.snow
        if t > 225:
            sn.paint(c, t, ("远",), s.w.cover)
            sn.blow(c, t, False, s.w.cover)
            sn.paint(c, t, ("中",))
        if t > 88:
            s.bt.draw(c, t, col)
            s.lv.draw(c, t, ("远", "中后"), col)
        m = (
            None
            if t < s.swap.min() - 2
            else 1
            if t >= s.swap.max() + 2
            else np.clip((t - s.swap) / 3 + 0.5, 0, 1).astype(F)
        )
        red = float(sm(300, 460, t))
        g = s.g.frame(t, L, red, m)
        g[..., :3] *= 1 + ((tint + sun(t)) / 2 - 1) * 0.5
        a = g[..., 3:] / 255
        z = c[REG]
        z[:] = z * (1 - a) + np.minimum(g[..., :3], g[..., 3:])
        if t < 300 and (v := s.fly[t])[..., 3].any():
            a = v[..., 3:].astype(F) / 255 * float(1 - sm(280, 300, t))
            z[:] = z * (1 - a) + v[..., :3] * col * a
        if t > 88:
            s.lv.draw(c, t, ("中前",), col)
            if s.br.T0 <= t <= s.br.T1:
                s.br.draw(c, t, col)
        if t > 225:
            sn.paint(c, t, ("前",))
            sn.blow(c, t, True)
        s.branches(c, t, tint)
        if t > 88:
            s.cn.draw(c, t, s.src, col)
            s.lv.draw(c, t, ("近",), col)
        if t > 225:
            sn.paint(c, t, ("近",))
        return np.clip(np.rint(c), 0, 255).astype(np.uint8)


_B = {}


def scene(S, q):
    cv2.setNumThreads(1)
    if q not in _B:
        _B[q] = Bridge(S, q)
    return _B[q]


def still(a):
    S, t = a
    T0 = time.time()
    b = scene(S, int(os.environ.get("Q", 4)))
    T1 = time.time()
    f = b.frame(t)
    write(TO_WINTER / f"预览/{t:03d}.jpg", f)
    return t, round(T1 - T0, 1), round(time.time() - T1, 1)


def work(a):
    S, ts, q = a
    b = scene(S, q)
    o = np.load(Path(S) / "to_winter/成片.npy", mmap_mode="r+")
    for t in ts:
        o[t] = b.frame(t)
    return len(ts)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor

    S = str(WORK)
    T1 = time.time()
    f = Path(S) / "to_winter/换衣.npy"
    if not f.exists() or sys.argv[1] == "换衣":
        np.save(f, Brush().cover(RX0 * 2, RY0 * 2, RX1 * 2, RY1 * 2)[0].astype(F))
        print("换衣", round(time.time() - T1, 1), "秒")
    if sys.argv[1] == "换衣":
        pass
    elif sys.argv[1] == "静帧":
        ts = list(map(int, sys.argv[2:]))
        with ProcessPoolExecutor(min(len(ts), 10)) as ex:
            print(*ex.map(still, [(S, t) for t in ts]), round(time.time() - T1), "秒")
    else:
        a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, T)
        if not (Path(S) / "to_winter/成片.npy").exists():
            np.lib.format.open_memmap(
                f"{S}/to_winter/成片.npy", mode="w+", dtype=np.uint8, shape=(T, H, W, 3)
            ).flush()
        with ProcessPoolExecutor(12) as ex:
            print(
                sum(ex.map(work, [(S, range(a + i, b, 48), 4) for i in range(48)])),
                "帧",
                round(time.time() - T1),
                "秒",
            )
