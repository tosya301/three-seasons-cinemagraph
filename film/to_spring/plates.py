"""化雪开花要用的底子，一次算好放进 work/to_spring/底/。

  三种地面：有雪的、雪化了什么都没有的、开了花的，各有「夜里」和「清晨」两份颜色
  三张时间图：每个像素第几帧雪没了、灯灭了、花开到这里
  石墙顶上画着的几片花瓣：先抠掉，最后一片一片落上去

用法：python -m film.to_spring.plates      要先有 work/winter/ 和 work/to_winter/ 里的底子
"""

import time

import cv2, numba, numpy as np
from film.to_winter.plates import (
    poly,
    fat,
    el,
    G,
    sm,
    rank,
    noise,
    spread,
    LEDGE,
    POST,
    HOUSES,
    ROOFS,
    WALLS,
    FIELD,
    LAMPS,
    LANTERN,
)
from film.to_winter.poles import night3
from film.common.files import ASSETS, TO_SPRING, WORK, write

F = np.float32
W, H = 2880, 2168
rgb = lambda *c: F(c[::-1])
u8 = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8)
SUN = (2462, 246)
OFF = [168, 178, 146, 158, 136]  # 五盏路灯各在第几帧灭
# 石墙顶、栏杆上画着的花瓣：中心、半宽、半高
SEAT = [
    (330, 1638, 13, 8), (464, 1641, 18, 10), (527, 1642, 15, 10), (592, 1641, 13, 10), (559, 1653, 15, 9),
    (615, 1656, 14, 9), (673, 1667, 23, 9), (2146, 1984, 17, 9), (2183, 2005, 10, 6), (2033, 2016, 15, 11),
    (2269, 2017, 14, 12), (2300, 2022, 16, 9), (2306, 2040, 18, 11), (2225, 2031, 19, 10), (2429, 2021, 14, 11),
    (1014, 2041, 18, 18), (1722, 2098, 14, 10)
]
DOME = np.s_[1400:1720, 2150:2560]  # 右边那棵伸到水面上的树
FIR = [
    (1984, 980), (2040, 1090), (2110, 1300), (2190, 1420), (2150, 1450), (1880, 1450), (1870, 1360), (1930, 1160)
]  # 杉树四季都绿，不算


def ramp(v, *q):
    return np.stack([np.interp(v, [p[0] for p in q], [p[1][c] for p in q]) for c in (2, 1, 0)], -1).astype(F)


@numba.njit(cache=True)
def slic(I, z, x0, y0, m, it, R):
    """把 z 圈出来的地方按颜色和远近分成一小块一小块（一团花、一片叶）。x0、y0 是种子，返回每个像素属于哪一块。"""
    h, w = z.shape
    n = len(x0)
    lb = np.full((h, w), -1, np.int32)
    c = np.zeros((n, 5), np.float32)
    for k in range(n):
        c[k, 0] = x0[k]
        c[k, 1] = y0[k]
        c[k, 2:] = I[int(y0[k]), int(x0[k])]
    for q in range(it):
        ds = np.full((h, w), 1e12, np.float32)
        for k in range(n):
            r = R[k]
            a, b = int(max(c[k, 1] - 2 * r, 0)), int(min(c[k, 1] + 2 * r + 1, h))
            e, f = int(max(c[k, 0] - 2 * r, 0)), int(min(c[k, 0] + 2 * r + 1, w))
            for y in range(a, b):
                for x in range(e, f):
                    if not z[y, x]:
                        continue
                    d = ((x - c[k, 0]) ** 2 + (y - c[k, 1]) ** 2) / (r * r) + (
                        (I[y, x, 0] - c[k, 2]) ** 2 + (I[y, x, 1] - c[k, 3]) ** 2 + (I[y, x, 2] - c[k, 4]) ** 2
                    ) / (m * m)
                    if d < ds[y, x]:
                        ds[y, x] = d
                        lb[y, x] = k
        s = np.zeros((n, 6))
        for y in range(h):
            for x in range(w):
                k = lb[y, x]
                if k >= 0:
                    s[k, 0] += x
                    s[k, 1] += y
                    s[k, 2] += I[y, x, 0]
                    s[k, 3] += I[y, x, 1]
                    s[k, 4] += I[y, x, 2]
                    s[k, 5] += 1
        for k in range(n):
            if s[k, 5] > 0:
                c[k] = (s[k, :5] / s[k, 5]).astype(np.float32)
    return lb, c, s[:, 5]


@numba.njit(cache=True)
def tidy(lb, r):
    """每个像素归到它周围占得最多的那一块，细边和碎点就没了。"""
    h, w = lb.shape
    o = lb.copy()
    ids = np.zeros((2 * r + 1) ** 2, np.int32)
    num = np.zeros((2 * r + 1) ** 2, np.int32)
    for y in range(h):
        for x in range(w):
            if lb[y, x] < 0:
                continue
            n = 0
            for j in range(max(y - r, 0), min(y + r + 1, h)):
                for i in range(max(x - r, 0), min(x + r + 1, w)):
                    v = lb[j, i]
                    if v < 0:
                        continue
                    for k in range(n):
                        if ids[k] == v:
                            num[k] += 1
                            break
                    else:
                        ids[n] = v
                        num[n] = 1
                        n += 1
            o[y, x] = ids[np.argmax(num[:n])]
    return o


@numba.njit(cache=True)
def outward(lb, cx, cy, n):
    """每个像素离自己那一块的中心多远：中心 0，最远的角 1。"""
    m = np.ones(n, np.float32)
    o = np.zeros(lb.shape, np.float32)
    for y in range(lb.shape[0]):
        for x in range(lb.shape[1]):
            k = lb[y, x]
            if k >= 0:
                o[y, x] = np.sqrt((x - cx[k]) ** 2 + (y - cy[k]) ** 2)
                m[k] = max(m[k], o[y, x])
    for y in range(lb.shape[0]):
        for x in range(lb.shape[1]):
            if lb[y, x] >= 0:
                o[y, x] /= m[lb[y, x]]
    return o


def seeds(z, step, r):
    """抖动过的网格，只留落在 z 里的。step(x, y) 是那里一块多大。"""
    X, Y, R = [], [], []
    y = 0.0
    while y < H:
        s = step(W / 2, y)
        x = r.uniform(0, s)
        while x < W:
            s = step(x, y)
            a, b = x + r.uniform(-0.38, 0.38) * s, y + r.uniform(-0.38, 0.38) * s
            if 0 <= a < W and 0 <= b < H and z[int(b), int(a)]:
                X.append(a)
                Y.append(b)
                R.append(s)
            x += s
        y += step(W / 2, y) * 0.9
    return F(X), F(Y), F(R)


def whole(lampt, snow, sea, P):
    """远处的窗和小灯，一盏一盏找全：只标中间那一块的话，边上一圈会被算成雪，灯一灭就留下一圈锯齿。
    从中间往外找，暖色还没退回墙的颜色的都算这盏灯的，再宽出 2 像素；这一圈不算雪，跟着这盏灯一起灭。整块都是雪的（灯照亮的雪）不动。返回灯的时间图、雪、哪里是灯。"""
    H, W = snow.shape
    Y, X = np.mgrid[0:H, 0:W]
    ring = np.zeros((H, W), bool)
    warm = G(P[..., 2] - P[..., 0], 0.7)
    at, near, snow = lampt.copy(), np.full((H, W), 99.0, F), snow.copy()
    for a, b, r in LAMPS:
        ring |= np.hypot(X - a, Y - b) < r + 4
    lit = (lampt < 900) & (sea == 0) & ~ring
    for v in np.unique(lampt[lit]):
        n, lb, s, _ = cv2.connectedComponentsWithStats((lit & (lampt == v)).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, k = s[i]
            e = 18
            z = np.s_[max(y - e, 0) : min(y + h + e, H), max(x - e, 0) : min(x + w + e, W)]
            m = lb[z] == i
            cut = ring[z][
                cv2.dilate(m.astype(np.uint8), el(2)) > 0
            ].any()  # 有一扇窗正好被路灯的光圈切成两半，要当一整扇
            if k < 12 or (snow[z][m] > 0).mean() >= 0.9:
                continue
            d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            u = warm[z]
            hot, wall = np.percentile(u[m], 70), np.percentile(u[(d > 3) & (d < 16)], 15)
            if hot - wall < 12:
                g = d < 3.5
            else:
                n2, l2 = cv2.connectedComponents(
                    ((u > wall + 0.22 * (hot - wall)) & (d < (30 if cut else 12)) | m).astype(np.uint8)
                )
                hit = np.unique(l2[m])
                g = cv2.dilate(np.isin(l2, hit[hit > 0]).astype(np.uint8), el(2)) > 0
            g &= (~ring[z] | cut) & (sea[z] == 0) & (d < near[z])
            at[z][g] = v
            near[z][g] = d[g]
    on = near < 99
    snow[on] = 0
    return at, snow, on | lit, on


def build(S, T):
    o = lambda n: np.load(S / f"to_winter/{n}.npy")
    P = np.array(np.load(S / "winter/空背景.npy", mmap_mode="r"))
    P[744:1840] = np.load(S / "winter/海.npy", mmap_mode="r")[0]
    night3(P)
    bn = o("夜枝")
    sea = o("海")
    o("天")
    tree = o("树")
    st = o("雪").astype(F)
    lampt = o("灯").astype(F)
    B = cv2.imdecode(np.fromfile(str(ASSETS / "spring/scene_empty.png"), np.uint8), 1)
    y = np.arange(H, dtype=F)[:, None]
    x = np.arange(W, dtype=F)[None]
    O = T / "底"
    O.mkdir(parents=True, exist_ok=True)
    sv = lambda n, v: np.save(O / f"{n}.npy", v)
    snow = fat(st < 900, 1) * (1 - fat(poly(*[q["body"] for q in LANTERN]), 1))
    Pf, bf, Bf = P.astype(F), bn.astype(F), B.astype(F)
    lampt, snow, light, small = whole(lampt, snow, sea, Pf)
    V = Pf.max(2)
    warm = Pf[..., 2] - Pf[..., 0]
    post = poly(*POST)
    near = np.max([1 - sm(0.80, 1, np.hypot(x - a, y - b) / r) for a, b, r in LAMPS], 0)
    # —— 石墙顶上那几片花瓣先抠掉：像盖章一样，从旁边挑一块接得最顺的石头（栏杆）贴过来
    m = np.zeros((H, W), np.uint8)
    [cv2.ellipse(m, (a, b), (rx + 5, ry + 5), 0, 0, 360, 1, -1) for a, b, rx, ry in SEAT]
    B1 = Bf.copy()
    top = poly(*[q for _, q, *_ in LEDGE])
    for a, b, rx, ry in SEAT:
        e = np.zeros((H, W), np.uint8)
        cv2.ellipse(e, (a, b), (rx + 4, ry + 4), 0, 0, 360, 1, -1)
        q = np.s_[b - ry - 14 : min(b + ry + 15, H), a - rx - 14 : a + rx + 15]
        e_ = e[q]
        ring = (fat(e_, 6) - e_) > 0
        e7 = fat(e_, 6) > 0
        on = e_ > 0
        best = (1e9, 0, 0)
        for dy in range(-34, 35, 2 if a not in (1014, 1722) else 1):
            for dx in range(-170, 171, 2):
                z = np.s_[q[0].start + dy : q[0].stop + dy, q[1].start + dx : q[1].stop + dx]
                if z[0].stop > H or m[z][e7].any():
                    continue
                d = (
                    float(np.abs(Bf[z][ring] - Bf[q][ring]).mean())
                    + 0.012 * np.hypot(dx, dy)
                    + 90 * float((top[z][on] != top[q][on]).mean())
                )
                if d < best[0]:
                    best = (d, dx, dy)
        _, dx, dy = best
        v = Bf[q[0].start + dy : q[0].stop + dy, q[1].start + dx : q[1].stop + dx]
        k = G(e_.astype(F), 1.3)[..., None]
        B1[q] = B1[q] * (1 - k) + v * k
    # —— 哪些地方是春天才长出来的（花、嫩叶、它们中间露出来的暗处）
    b, g, r = (B1[..., i] for i in range(3))
    hs = fat(poly(*HOUSES[:2]), 2) * (1 - fat(poly(*HOUSES[2:]), 0))
    keep = (post | poly(*WALLS, *ROOFS)) > 0
    pink = (r - g > 24) & (r > 110) & (r - b > -6) & (y > 744) & ~keep
    green = (g - b > 24) & (np.abs(r - g) < 62) & (g > 70) & (y > 744) & ~keep
    roof = (r - b > 34) & (r - g < 36) & (r > 190) & (poly(*HOUSES[2:]) > 0) & (r - g > 8) & (g - b > 10)
    fl = cv2.morphologyEx(((pink | green) & ~roof).astype(np.uint8), cv2.MORPH_OPEN, el(2))
    fl = fat(cv2.morphologyEx(fl, cv2.MORPH_CLOSE, el(12)), 4) * (~keep)
    poles = np.zeros((H, W), np.uint8)
    from film.to_winter.poles import POLE

    [
        cv2.fillPoly(poles, [np.int32([(l, yy) for yy, l in p["L"]] + [(r_, yy) for yy, r_ in p["R"]][::-1])], 1)
        for p in POLE
    ]
    poles = fat(poles | poly(*[q["cap"] for q in LANTERN], *[q["body"] for q in LANTERN]), 2)
    zone = ((fl | tree) & (1 - poles) & (1 - sea | fl) & ~keep & (y > 744)).astype(np.uint8)
    hill = (
        ((r - g > 26) & (r - b > 10) | (g - b > 26) & (np.abs(r - g) < 60))
        & (y > 200)
        & (y < 744)
        & (np.hypot(x - SUN[0], y - SUN[1]) > 330)
    )
    hill = fat(cv2.morphologyEx(hill.astype(np.uint8), cv2.MORPH_OPEN, el(2)), 3) * (y < 744)
    # —— 雪化完、花没开时的清晨：别处就是春天的底图；树的地方用冬夜那张画里的枝条，换成清晨带一点紫的褐色；树缝里透出来的是海；坡地是干草
    fir = poly(FIR)
    n, lb, st_, _ = cv2.connectedComponentsWithStats(zone * fir)
    zone = (zone & (1 - np.isin(lb, [i for i in range(1, n) if st_[i, 4] < 2200]))).astype(np.uint8)
    fir = fir * (1 - zone)
    cv2.ellipse(zone, (2314, 1619), (26, 13), 0, 0, 360, 0, -1)
    fld = (poly(*FIELD) > 0) & (zone > 0)
    land = ((sea == 0) & (y > 744) & ~keep & (poles == 0) & (hs == 0) & (fir == 0) & (poly(*HOUSES[2:]) == 0)).astype(
        np.uint8
    )
    v = G(bf.max(2), 0.6)
    tw = ramp(
        v, (8, (46, 42, 52)), (26, (68, 59, 72)), (46, (100, 86, 99)), (74, (140, 121, 133)), (120, (184, 164, 168)),
        (200, (230, 210, 206))
    )
    pk = G(pink.astype(F), 16)[..., None]
    tw = tw + (rgb(158, 104, 122) * (0.35 + 0.65 * v[..., None] / 90).clip(0, 1.15) - tw) * pk * 0.26
    dk = ((sea == 0) & (B1.max(2) < 128) & (zone == 0) & (y > 900)).astype(F)
    hl = spread(B1, dk, (24, 60, 160))
    tw = (
        tw + (hl * np.clip(v / 46, 0.55, 1.5)[..., None] - tw) * 0.30
    )  # 底色里带一点春天那面坡的暗绿，和没有树的地方接得上
    gap = (
        sm(12, 28, bf[..., 1] - bf[..., 2])
        * sm(56, 80, v)
        * (np.abs(bf[..., 0] - bf[..., 1]) < 34)
        * np.maximum(
            1 - sm(1130, 1300, y + 130 * (rank(noise(31, 40)) - 0.5)),
            sm(2180, 2230, x) * sm(1425, 1470, y) * (1 - sm(1650, 1700, y)),
        )
    )
    q = DOME
    near_ = cv2.distanceTransform((sea == 0).astype(np.uint8), cv2.DIST_L2, 5)[q]
    gap[q] = np.maximum(gap[q], (1 - sm(14, 24, near_)) * (x[:, q[1]] > 2340) * (y[q[0]] < 1696) * (zone[q] > 0))
    gap = G(gap.astype(F), 0.8)[..., None]
    calm = ((sea > 0) & (B1.min(2) < 176)).astype(F)
    sc = spread(B1[:1900], calm[:1900], (16, 50, 140))
    lg = np.log(v[:1900] + 8)
    lg = np.exp(0.45 * np.clip(lg - G(lg, 24), -0.45, 0.45))
    q = DOME
    lg[q] = 1 + (lg[q] - 1) * sm(4, 60, cv2.distanceTransform(zone, cv2.DIST_L2, 5)[q])
    lg = lg[..., None]
    tw[:1900] = tw[:1900] * (1 - gap[:1900]) + sc * lg * gap[:1900]
    dry = ramp(v, (20, (120, 112, 100)), (50, (158, 146, 122)), (90, (196, 182, 150)), (150, (226, 214, 182)))
    e = G(fld.astype(F), 5.0)[..., None]
    tw = tw * (1 - e) + dry * e
    hz = (1 - sm(860, 1560, y))[..., None] * 0.14
    tw = tw + (rgb(190, 182, 198) - tw) * hz
    far_e = 1 - sm(0, 46, cv2.distanceTransform(1 - zone, cv2.DIST_L2, 5))
    soft = np.maximum(G(zone.astype(F), 1.5), far_e * land * 0.72 * (B1.max(2) < 150))[..., None]
    soft = np.maximum(soft, G(poly([(742, 2085), (1236, 2131), (1236, H), (742, H)]).astype(F), 1.2)[..., None])
    d = cv2.distanceTransform(1 - zone, cv2.DIST_L2, 5)
    q = DOME
    ring = np.zeros((H, W), F)
    ring[q] = (1 - sm(26, 60, d[q])) * (sea[q] > 0)
    X_, Y_ = np.repeat(x, H, 0), np.repeat(y, W, 1)
    edge = sm(0, 30, np.minimum.reduce([X_ - q[1].start, q[1].stop - X_, Y_ - q[0].start]))
    ring = ring * edge
    e = G(
        np.maximum(ring, zone * edge * (ring.max() > 0) * (d == 0)), 1.0
    )[
        :1900, :, None
    ]  # 右边那棵树伸到水面上：树外面一圈水也换成平静的水，慢慢过渡出去，不留一道弧线；贴着花、被切掉一半的光点一起收掉
    bare = B1.copy()
    bare[:1900] = bare[:1900] * (1 - e) + sc * e
    sv("圈", (ring * (zone == 0)).astype(np.float16))
    DC = bare * (1 - soft) + tw * soft  # 栏杆底下露出来的那一小块也是灌木
    q = (1 - hill).astype(F)
    f = spread(B1[:760], q[:760], (10, 26, 70))
    lg = np.log(G(bf[:760].max(2), 0.8) + 10)
    lg = np.exp(0.5 * np.clip(lg - G(lg, 20), -0.5, 0.5))[..., None]
    e = G(hill[:760].astype(F), 1.5)[..., None]
    DC[:760] = DC[:760] * (1 - e) + np.clip(f * lg, 0, 255) * e
    # —— 石墙和栏杆的墨线外面还粘着窄窄一圈花和叶子的颜色，换成旁边灌木的
    d = cv2.distanceTransform(post, cv2.DIST_L2, 5)
    odd = (
        (post > 0)
        & (d < 34)
        & ((b > g - 8) & (r > 128) | (g - b > 26) & (g > r - 14) & (g > 84) | (g - b > 46) & (g > r - 48) & (g > 90))
    )
    n, lb, st_, _ = cv2.connectedComponentsWithStats((odd | (post > 0) & (d < 2.5)).astype(np.uint8), connectivity=4)
    hit = np.unique(lb[(post > 0) & (d < 1.6)])
    odd = odd & np.isin(lb, hit[hit > 0])
    rim = e = fat(odd, 3) * (sea == 0)
    out = ((fat(post, 5) == 0) & (sea == 0)).astype(F)
    f = spread(DC, out, (5, 14, 40))
    e = G(e.astype(F), 0.9)[..., None]
    DC = DC * (1 - e) + f * e
    # —— 压在雪底下的石头，夜里是什么颜色：照旁边一直露着的那面石头，夜里是白天的几成就是几成，化出来才不会两边两个颜色
    q = np.s_[1720:1900, 640:745]
    on = (B1[q][..., 2] - B1[q][..., 0] > 30) & (B1[q][..., 2] > 150)
    k = np.median(bf[q][on], 0) / np.median(DC[q][on], 0)
    led = np.zeros((H, W), np.uint8)
    for zz, *_ in LEDGE:
        led |= poly(zz)
    e = G((led & post & snow & (1 - fat(odd, 3))).astype(F), 1.2)[..., None]
    bn = u8(bf * (1 - e) + DC * k * e)
    q = DOME
    line = (
        (cv2.distanceTransform(zone, cv2.DIST_L2, 5)[q] < 10)
        & (cv2.distanceTransform(1 - zone, cv2.DIST_L2, 5)[q] < 10)
        & (cv2.dilate((sea > 0).astype(np.uint8), el(12))[q] > 0)
        & (y[q[0]] < 1690)
    ).astype(F)
    f = spread(bn[q].astype(F), 1 - cv2.dilate(line, el(2)), (4, 12, 34))
    e = G(line, 1.5)[..., None]
    bn[q] = u8(bn[q] * (1 - e) + f * e)  # 夜里那张画，沿着树的外圈有一条细细的残线
    # —— 清晨的雪：朝天的一面是暖白，背光的一面是淡紫蓝；远的罩着雾
    sv_ = np.where(snow > 0, V, 0)
    loc = G(cv2.dilate(cv2.resize(sv_, (W // 4, H // 4), interpolation=cv2.INTER_AREA), el(9)), 6)
    loc = cv2.resize(loc, (W, H), interpolation=cv2.INTER_CUBIC)
    n = np.clip(V / np.maximum(loc, 60), 0, 1.1)
    base = np.where(post > 0, V / 232, 0.30 * V / 200 + 0.70 * n)
    DS = ramp(
        base, (0.30, (120, 126, 166)), (0.52, (162, 166, 206)), (0.70, (200, 198, 226)), (0.84, (238, 224, 232)),
        (1.0, (255, 243, 236))
    )
    far = (1 - sm(700, 1500, y))[..., None]
    DS = DS + (rgb(226, 214, 224) - DS) * far * 0.34
    DS[:744] = B1[:744] + (rgb(246, 232, 232) - B1[:744]) * (0.25 + 0.45 * np.clip(n[:744], 0, 1)[..., None])
    e = snow.astype(F)[..., None]
    DS = DS * e + DC * (1 - e)
    # —— 灯全灭、雪还在的夜里
    cool = V[..., None] * rgb(0.70, 0.86, 1.0) * (1 - 0.34 * near[..., None])
    w = sm(-34, 6, warm) * np.maximum(near, sm(0, 20, warm))
    w = (w * snow)[..., None]
    NO = np.where(snow[..., None] > 0, Pf * (1 - w) + cool * w, bf)
    # —— 时间：灯灭
    r_ = np.random.default_rng(12)
    on = np.unique(lampt[lampt < 900])
    m = np.interp(lampt, on, 104 + 82 * r_.permutation(len(on)) / len(on))
    TL = np.where(lampt < 900, m, 150.0)
    X = np.repeat(x, H, 0)
    Y = np.repeat(y, W, 1)
    for (a, b_, R), t0 in zip(LAMPS, OFF):
        d = np.hypot(X - a, Y - b_)
        TL[(d < R + 4) & ~small] = t0
    # —— 时间：雪没了。每一团从边上往中间缩；屋顶和坡地一片片斑驳着没；石墙顶另外按厚薄画（scene.py），这里先不算
    (st < 900).astype(np.uint8)
    d = cv2.distanceTransform(snow, cv2.DIST_L2, 5)
    big = G(cv2.dilate(d, el(9)), 6)
    core = np.clip(d / np.maximum(big, 2.0), 0, 1)
    even = lambda q, m: np.interp(q, (t_ := np.sort(q[m])[::23]), np.linspace(0, 1, len(t_)))
    on = snow > 0
    flat = G((poly(*ROOFS) | poly(*HOUSES[2:]) | poly(*FIELD)).astype(F), 16)
    fine, mid, wide, lump = (
        rank(noise(6, 5.0, 1.6)),
        rank(noise(14, 26, 1.7)),
        rank(noise(4, 120)),
        rank(noise(17, 34, 1.4)),
    )
    TM = (1 - flat) * (
        100 + 72 * even(0.58 * lump + 0.30 * wide + 0.12 * (1 - x / W), on & (flat <= 0.5)) + 30 * core
    ) + flat * (122 + 72 * even(0.16 * fine + 0.46 * mid + 0.38 * wide, on & (flat > 0.5)) + 10 * core)
    TM = np.where(y < 744, 104 + 60 * rank(noise(23, 60)) + 10 * core, TM)
    TM = np.where(on, TM, 0).astype(F)
    ledge = np.zeros((H, W), np.uint8)
    for z, *_ in LEDGE:
        ledge |= poly(z)
    ledge[1600:1730, 751:780] = 0
    ledge[2000:2130, 2498:2520] = 0  # 墙两头挨着的灌木上的雪，跟着灌木化
    # —— 时间：开花。一团一团从中间往外开，太阳在右边，右边的先开；暗处（树干、缝）慢慢换
    rr = np.random.default_rng(3)
    z = (zone | hill).astype(np.uint8)
    lab = cv2.cvtColor(u8(G(B1, 1.0)), cv2.COLOR_BGR2LAB).astype(F)
    sx, sy, sr = seeds(
        z, lambda a, b: 15 if b < 744 else float(np.interp(b, [744, 1250, 1700, 2168], [20, 26, 36, 46])), rr
    )
    lb, c, n = slic(lab, z.astype(np.bool_), sx, sy, 26.0, 6, sr)
    lb = tidy(tidy(lb, 4), 3)
    k = len(n)
    n = np.bincount(lb[lb >= 0], minlength=k)
    far_ = outward(lb, c[:, 0], c[:, 1], k)
    cx, cy = c[:, 0], c[:, 1]
    w1 = noise(41, 150)
    w1 = rank(w1)[np.clip(cy, 0, H - 1).astype(int), np.clip(cx, 0, W - 1).astype(int)]
    t0 = 206 + 44 * (1 - cx / W) + 30 * w1 + rr.uniform(0, 12, k)
    flo = pink | green | (hill > 0)
    fr = np.bincount(np.maximum(lb, 0).ravel(), (flo & (lb >= 0)).ravel(), k) / np.maximum(n, 1)
    live = fr > 0.45
    TF = np.where(lb >= 0, t0[lb] + np.where(live[lb], 20 * far_, 6.0), 232 + 30 * (1 - X / W))
    SF = np.where((lb >= 0) & live[lb], 4, 34)
    _, near_ = cv2.distanceTransformWithLabels(
        (lb < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    at = np.zeros(near_.max() + 1, np.int64)
    q = np.flatnonzero(lb.ravel() >= 0)
    at[near_.ravel()[q]] = q
    e = (rim > 0) & (lb < 0) & ((y < 1950) | (x > 206) & (x < 750))
    TF[e] = TF.ravel()[at[near_[e]]]
    SF[e] = 8
    # —— 天亮的先后：天和海先亮，太阳那一侧先亮，近处晚
    ld = 1 - sm(560, 1900, y) * 0.85
    s_ = np.exp(-((np.hypot(X - SUN[0], (Y - SUN[1]) * 1.6) / 900) ** 2))
    k = (sea > 0).astype(F)
    wet = np.zeros((H, W), np.uint8)
    wet[744:1900] = (np.abs(B1[744:1900] - sc[744:1900]).max(2) < 30) & (sea[744:1900] == 0) & (zone[744:1900] == 0)
    wet[:1900] |= ((gap[..., 0][:1900] > 0.5) & (zone[:1900] > 0)).astype(np.uint8)
    wet = cv2.morphologyEx(wet, cv2.MORPH_OPEN, el(1))
    k = np.maximum(
        k, G(cv2.morphologyEx(np.maximum(wet, (sea > 0).astype(np.uint8)), cv2.MORPH_CLOSE, el(2)).astype(F), 1.5)
    )
    q = DOME
    k[q] = np.maximum(
        k[q],
        (1 - sm(8, 130, cv2.distanceTransform((sea == 0).astype(np.uint8), cv2.DIST_L2, 5)[q]))
        * (zone[q] > 0)
        * edge[q],
    )
    ld = np.clip(
        (ld + (np.maximum(ld, 0.72) - ld) * k) * 0.8 + 0.35 * s_, 0, 1.15
    )  # 右边那棵树中间透着水，亮起来的先后从外面的海慢慢接进去
    sv("雪地夜", u8(NO))
    sv("光地夜", bn)
    sv("雪地晨", u8(DS))
    sv("光地晨", u8(DC))
    sv("春底", u8(B1))
    sv("春底原", B)
    sv("雪", snow)
    sv("墙雪", ledge * snow)
    sv("化", TM.astype(np.float16))
    sv("灭", TL.astype(np.float16))
    sv("亮", light.astype(np.uint8))
    sv("开", TF.astype(np.float16))
    sv("开慢", SF.astype(np.uint8))
    sv("先", ld.astype(np.float16))
    sv("长", z)
    sv("粉", (pink | (hill > 0) & (r - g > 26)).astype(np.uint8))
    return P, NO, bn, DS, DC, B1, TM, TL, TF, z, live


if __name__ == "__main__":
    S, T = WORK, TO_SPRING
    t = time.time()
    P, NO, bn, DS, DC, B1, TM, TL, TF, z, live = build(S, T)
    s = lambda v, k=0.44: cv2.resize(u8(v), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    jpg = lambda n, v: write(T / f"预览/{n}.jpg", v)
    q = lambda v, a, b: np.repeat(np.clip((v.astype(F) - a) / (b - a) * 255, 0, 255)[..., None], 3, 2)
    jpg("底_夜", np.hstack([s(NO), s(bn)]))
    jpg("底_晨", np.hstack([s(DS), s(DC)]))
    jpg(
        "底_时",
        np.vstack(
            [
                np.hstack([s(q(TM, 90, 210)), s(q(TL, 90, 200))]),
                np.hstack([s(q(np.minimum(TF, 330), 190, 330)), s(B1)]),
            ]
        ),
    )
    print(int(live.sum()), len(live), round(time.time() - t, 1), "秒")
