"""冬天的人物分层。头、脸、毛领、帽子用秋天那套的「主体」，扣上的外套、裙子、包用生成的图，两件外套共用同一个头。

围巾尾和压在它上面的那缕侧发各是一层，围巾才能自己飘；外套底下被围巾挡住的地方用「去掉围巾尾」那张图。
贴图坐标：人物区的四倍，左上角对着参考片段 (400, 480)，下边多留 160 行。

生成图用的是压缩过的副本，重新拆出来的图层和 assets 里现成的比，每个点差一两级，看不出来。

用法：python -m film.winter.layers      写 assets/winter/figure_light/、figure_dark/：身、围巾、侧发（颜色乘过透明度的 BGRA）
"""

import cv2, numpy as np
from scipy import ndimage as nd
from film.common.strands import paint
from film.common.files import ASSETS, figure, read, save_figure

N, PAD = 2416, 160
H = N + PAD
F = np.float32
END = 2406
PIC = ASSETS / "winter/generated"  # light 浅绿、没有围巾尾；dark 深绿、有围巾尾；pose 浅绿、有围巾尾
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cover(p):
    im = np.zeros((H, N, 4), F)
    paint(im, np.array(p, np.float64) + 0.5, np.array([0.0, 0.0, 0.0, 1.0]))
    return im[..., 3]


# 外套、裙子、包的外沿，逆时针走一圈（左边往下、右边往上），每段两头是拐角。描在墨线上就行，edge() 会挪到墨线的外沿
BODY = [
    [(1047, 1081), (1040, 1087), (1026, 1102), (1013, 1130), (1001, 1153), (985, 1188), (968, 1226), (957, 1250), (947, 1278), (933, 1312), (917, 1350), (903, 1380), (891, 1405), (878, 1430), (862, 1452), (846, 1474)],
    [(842, 1484), (842, 1500), (845, 1525), (847, 1551)],
    [(846, 1561), (838, 1574), (822, 1600), (812, 1620), (806, 1634)],
    [(804, 1642), (805, 1680), (808, 1730), (812, 1780)], [(810, 1790), (802, 1808)],
    [(800, 1816), (808, 1845), (817, 1874)], [(818, 1884), (815, 1900), (814, 1930), (819, 1962), (827, 1992)],
    [(823, 2002), (816, 2022), (809, 2050), (806, 2069)], [(807, 2077), (813, 2087), (820, 2096)],
    [(820, 2106), (800, 2123), (780, 2141), (768, 2149)],
    [(760, 2153), (740, 2158), (700, 2173), (670, 2188), (645, 2203), (600, 2221), (566, 2233)],
    [(562, 2245), (575, 2258), (595, 2270), (612, 2275), (630, 2276), (650, 2282), (670, 2291), (680, 2296)],
    [(680, 2303), (665, 2321), (650, 2337), (643, 2346)], [(634, 2352), (620, 2357), (605, 2366), (598, 2372)],
    [(600, 2381), (610, 2386), (640, 2399), (660, 2408)], None,
    [(1753, 2406), (1765, 2396), (1778, 2383), (1788, 2373)],
    [(1788, 2361), (1775, 2346), (1752, 2324), (1730, 2306), (1712, 2294), (1695, 2284), (1675, 2275), (1660, 2271)],
    [(1650, 2263), (1643, 2248), (1632, 2224), (1622, 2203), (1615, 2191)],
    [(1620, 2183), (1632, 2176), (1642, 2166), (1647, 2152), (1648, 2141)],
    [(1655, 2136), (1665, 2138), (1680, 2139), (1700, 2132), (1725, 2124), (1747, 2119)],
    [(1758, 2120), (1775, 2121), (1800, 2113), (1840, 2096), (1880, 2078), (1905, 2062), (1925, 2046), (1938, 2030)],
    [(1944, 2010), (1935, 1985), (1921, 1950), (1903, 1900), (1883, 1850), (1862, 1800)],
    [(1838, 1789), (1828, 1792), (1816, 1794)],
    [(1814, 1786), (1827, 1752), (1849, 1702), (1855, 1684), (1860, 1662), (1861, 1645)],
    [(1859, 1630), (1845, 1600), (1823, 1550), (1802, 1500), (1790, 1476), (1773, 1450), (1747, 1400), (1730, 1373), (1714, 1350), (1697, 1328), (1684, 1310)],
    [(1678, 1296), (1674, 1280), (1670, 1258), (1668, 1246)]
]
CLOSE = [
    (1690, 1232), (1702, 1200), (1702, 1080), (1640, 1035), (1500, 985), (1430, 900), (1360, 868), (1250, 895),
    (1180, 912), (1120, 955), (1088, 1000), (1062, 1050), (1056, 1068)
]  # 收口藏在秋天那一半里面
# 这条线以上用秋天的头、毛领、帽子
KEEP = [
    (700, 0), (2416, 0), (2416, 1238), (1674, 1238), (1690, 1224), (1698, 1200), (1697, 1170), (1690, 1150),
    (1690, 1088), (1640, 1062), (1560, 1052), (1480, 1042), (1425, 1012), (1405, 940), (1362, 900), (1320, 915),
    (1260, 935), (1200, 930), (1166, 945), (1150, 965), (1110, 985), (1088, 1012), (1075, 1040), (1056, 1064),
    (1030, 1067), (700, 1067)
]
# 围巾尾：左沿、右沿（描在墨线上），右上那截藏在侧发底下
TL = [
    (1356, 929), (1330, 950), (1315, 963), (1305, 975), (1290, 992), (1270, 1010), (1247, 1030), (1228, 1052),
    (1210, 1075), (1198, 1094), (1183, 1118), (1174, 1145), (1165, 1166), (1155, 1190), (1145, 1213), (1133, 1240),
    (1125, 1254), (1105, 1300), (1086, 1350), (1072, 1400), (1061, 1450), (1053, 1480), (1046, 1500), (1038, 1518)
]
TR = [(1194, 1506), (1198, 1480), (1203, 1440), (1207, 1400), (1211, 1350), (1215, 1300), (1217, 1262)]
HID = [(1222, 1240), (1236, 1214), (1254, 1186), (1276, 1150), (1301, 1100), (1326, 1050), (1346, 1000), (1376, 931)]
LK = (
    [(1378, 884), (1363, 925), (1356, 950), (1336, 1000), (1314, 1050), (1291, 1100), (1266, 1150), (1245, 1175), (1218, 1190), (1188, 1204), (1163, 1212)],
    [(1164, 1220), (1182, 1216), (1206, 1207), (1230, 1196), (1246, 1188)],
    [(1246, 1196), (1242, 1215), (1235, 1240), (1231, 1265), (1231, 1290), (1236, 1314), (1243, 1332)]
)  # 侧发的左沿、左边那个尖的下沿、右边那个尖的左沿（描在墨线上）
LR = [
    (1247, 1334), (1243, 1300), (1246, 1265), (1251, 1240), (1262, 1214), (1284, 1188), (1304, 1165), (1328, 1122),
    (1348, 1082), (1374, 1036), (1394, 1000), (1412, 950), (1432, 872)
]


def edge(V, p, s=11.0, wide=45):
    """沿折线逐点看法线方向的亮暗，返回墨线朝外那一侧的边（贴图像素）。外面是 (-dy, dx) 那边。"""
    q = np.array(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.linspace(0, d[-1], max(int(d[-1]), 4))
    q = np.stack([np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])], 1)
    m = nd.gaussian_filter1d(q, 3, axis=0, mode="nearest")
    e = np.gradient(m, axis=0)
    e /= np.maximum(np.hypot(*e.T), 1e-6)[:, None]
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    u = np.arange(-7, s, 0.25)
    v = cv2.remap(
        V,
        (q[:, None, 0] + n[:, None, 0] * u).astype(F),
        (q[:, None, 1] + n[:, None, 1] * u).astype(F),
        cv2.INTER_LINEAR,
    )
    o = np.full(len(q), np.nan)
    for i in range(len(q)):
        k = int(np.argmin(v[i, : int((7 + 4.5) * 4)] + np.abs(u[:46]) * 0.6))
        ink = v[i, k]
        bg = np.median(v[i, min(k + 20, len(u) - 8) :])
        th = ink + 0.5 * (bg - ink)
        if bg - ink < 14:
            continue
        j = k + np.argmax(v[i, k:] > th)
        o[i] = u[j] - 0.25 * (v[i, j] - th) / max(v[i, j] - v[i, j - 1], 1e-3) if v[i, k:].max() > th else np.nan
    ok = ~np.isnan(o)
    assert ok.mean() > 0.5, (p[0], ok.mean())
    o = np.interp(np.arange(len(q)), np.flatnonzero(ok), o[ok])
    o = nd.median_filter(o, min(len(o) // 2 * 2 - 1, wide), mode="nearest")
    return q + n * nd.gaussian_filter1d(o, 2.2, mode="nearest")[:, None]


def meet(a, b):
    """两段边在拐角处的交点：各取靠拐角的一小段直线延长。"""
    k = min(8, len(a) - 1, len(b) - 1)
    p, r = a[-1], a[-1] - a[-1 - k]
    q, s = b[0], b[0] - b[k]
    c = r[0] * s[1] - r[1] * s[0]
    if abs(c) < 0.12 * np.hypot(*r) * np.hypot(*s):
        return (p + q) / 2
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / c
    x = p + r * t
    return x if np.hypot(*(x - (p + q) / 2)) < 1.6 * np.hypot(*(p - q)) + 6 else (p + q) / 2


def ring(V, segs):
    r = []
    last = None
    for s in segs:
        if s is None:
            r += [(676, H), (1762, H)]
            last = None
            continue
        e = edge(V, s)
        if last is not None:
            r.append(tuple(meet(last, e)))
        r += [tuple(q) for q in e]
        last = e
    return r


def inky(rgb, a, w=2.6):
    """外沿两三个像素里混进了背景色，换成旁边墨线的颜色。"""
    d = cv2.distanceTransform((a > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    k = (1 - sm(w - 0.8, w + 0.8, d))[..., None]
    return rgb * (1 - k) + cv2.erode(rgb, el(3)) * k


def lend(rgb, ok, sig=(4, 12, 40)):
    n = d = 0
    for g, k in zip(sig, (1, 0.02, 0.0004)):
        n = n + k * G(rgb * ok[..., None], g)
        d = d + k * G(ok, g)
    return n / np.maximum(d, 1e-9)[..., None]


def load(n):
    """生成图缩放到成片的两倍（5760×4336），取人物区，再挪不到半个像素，和秋天的图层对齐。"""
    g = cv2.resize(read(PIC / f"{n}.webp"), (5760, 4336), interpolation=cv2.INTER_CUBIC)[1920:4336, 1600:4016]
    v = cv2.warpAffine(g, F([[1, 0, -0.15], [0, 1, 0.42]]), (N, N), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    return np.vstack([v[:END], np.repeat(v[END - 1 : END], H - END, 0)]).astype(F)


def lock_layer(rgb):
    """压在围巾上的那缕侧发。"""
    V = rgb.max(2)
    e = [edge(V, q, 8.0, 25) for q in LK]
    a = cover(np.r_[e[0], [(1156, 1216)], e[1], [meet(e[1], e[2])], e[2], LR])
    return a * sm(884, 902, np.arange(H, dtype=F))[:, None]


def scarf_layer(rgb, lock, ref, base):
    """围巾尾：带子按描的边裁，流苏和“没有围巾尾的那张”比一比就知道盖在哪。侧发压着的地方补成布的颜色。"""
    V = rgb.max(2)
    W = ref.max(2)
    l, r = edge(W, TL, wide=41), edge(W, TR)
    band = cover(np.r_[l, [(1040, 1530), (1192, 1530)], r, HID])
    x0, y0, x1, y1 = 940, 1470, 1240, 1650
    b, u = ref[y0:y1, x0:x1], base[y0:y1, x0:x1]
    d = np.abs(b - u).max(2)
    inkd = b.max(2) < 62
    fringe = (((b[..., 1] - b[..., 0] > 34) & (d > 26)) | (inkd & (d > 45))).astype(np.uint8)
    fringe = cv2.morphologyEx(fringe, cv2.MORPH_CLOSE, el(1))
    z = np.zeros(fringe.shape, np.uint8)
    cv2.fillPoly(
        z,
        [np.int32([(964, 1586), (1030, 1506), (1200, 1488), (1206, 1560), (1190, 1616), (1150, 1634), (1000, 1630), (966, 1606)])- [x0, y0]],
        1
    )
    fringe &= z
    n, lb, st, _ = cv2.connectedComponentsWithStats(fringe)
    fringe = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(1 - fringe, connectivity=4)
    fringe |= np.r_[False, st[1:, 4] < 40][lb].astype(np.uint8)
    a = band.copy()
    a[y0:y1, x0:x1] = np.maximum(
        a[y0:y1, x0:x1] * (1 - sm(1508, 1522, np.arange(y0, y1, dtype=F)))[:, None],
        np.clip((G(fringe.astype(F), 0.9) - 0.5) * 1.8 + 0.5, 0, 1),
    )
    c = rgb.copy()
    hide = cv2.dilate((lock > 0.02).astype(np.uint8), el(7)).astype(F)
    hide[1350:] = 0
    hide[1205:1230, 1140:1172] = 1
    y, x = np.mgrid[:H, :N].astype(F)
    right = (
        cover([(1222, 1240), (1236, 1214), (1254, 1186), (1276, 1150), (1301, 1100), (1326, 1050), (1346, 1000), (1376, 931), (1460, 900), (1460, 1250), (1217, 1262)])> 0.5
    )
    clean = (band > 0.99) & (hide == 0) & ~right & (V > 110)
    f = lend(c, clean.astype(F))
    h = G(cv2.dilate(hide, el(1)), 1.0)[..., None]
    c = c * (1 - h) + f * h
    c = inky(c, np.maximum(a * (1 - (hide > 0)), hide))
    return a, c


def pick(D, Q):
    """深绿那套：只有带围巾的一张。围巾底下露出来的外套，从浅绿那张搬过来换成深绿：布料按同一高度两张图差多少倍来乘，扣子和毛领两套一样。"""
    out = D.copy()
    m = cover(
        [(1350, 914)]
        + [(x - 9, y - 2) for x, y in TL]
        + [
            (1008, 1540), (958, 1574), (954, 1606), (1000, 1622), (1060, 1630), (1092, 1638), (1228, 1638),
            (1234, 1560), (1238, 1480), (1238, 1400), (1246, 1340), (1262, 1300), (1280, 1240), (1292, 1200),
            (1330, 1120), (1365, 1030), (1385, 930)
        ]
    )
    q, d = Q, D
    cloth = lambda v: (v[..., 1] - v[..., 2] > 1) & (v.max(2) > 60) & (v.max(2) < 170)
    ok = cloth(q) & (m < 0.02) & (d.max(2) > 30)
    ok[:, :860] = ok[:, 1560:] = False
    k = np.ones((H, 3), F)
    for y in range(1090, 1720):
        s = np.s_[max(y - 14, 0) : y + 15]
        w = ok[s]
        k[y] = np.median(d[s][w], 0) / np.median(q[s][w], 0)
    k = nd.gaussian_filter1d(k, 12, axis=0)
    w = sm(-9, 3, G(q[..., 1] - q[..., 2], 0.8))[..., None]
    r = q * (1 + (k[:, None] - 1) * w)
    m = G(m, 1.6)[..., None]
    return out * (1 - m) + r * m


def build(k):
    old = figure("秋", "主体")["主体"].astype(F)
    oa = old[..., 3] / 255
    oc = old[..., :3] / np.maximum(oa, 0.02)[..., None]
    Q = load("light")
    B = load("pose")
    D = load("dark")
    geo = Q
    full = B if k == "浅" else D
    under = Q if k == "浅" else pick(D, Q)
    a = cover(ring(geo.max(2), BODY) + CLOSE)
    keep = cover(KEEP)
    m = G(keep, 3.5)[..., None]
    tone = lambda v: np.clip(v * 0.97 + 9, 0, 255)
    c = inky(under, a)
    c = tone(c)
    alpha = np.maximum(a, oa * cv2.dilate((keep > 0.5).astype(np.uint8), el(1)))
    c = c * (1 - m) + oc * m
    edge_ = (keep > 0.5) & (a < 0.5)
    c[edge_] = oc[edge_]
    lk = lock_layer(tone(full) * (1 - m) + oc * m)
    sa, sc = scarf_layer(full, lk, B, Q)
    body = np.dstack([c, np.full((H, N), 255, F)]) * alpha[..., None]
    lc = tone(full) * (1 - (q := G(cover([(1200, 0), (1500, 0), (1500, 1016), (1200, 1016)]), 4)[..., None])) + oc * q
    z = np.s_[326:352, 1240:1430]
    v = c[z]
    alpha[z] *= 1 - G(
        cv2.dilate(
            ((v[..., 2] - v[..., 0] < 16) & (v.max(2) > 78)).astype(np.uint8), np.ones((3, 3), np.uint8)
        ).astype(F),
        0.5,
    )
    body = np.dstack([c, np.full((H, N), 255, F)]) * alpha[..., None]  # 头顶上沾着的一点白天背景
    pack = lambda c, a: np.clip(np.rint(np.dstack([c, np.full((H, N), 255, F)]) * a[..., None]), 0, 255).astype(
        np.uint8
    )
    return dict(身=np.clip(np.rint(body), 0, 255).astype(np.uint8), 围巾=pack(tone(sc), sa), 侧发=pack(lc, lk))


if __name__ == "__main__":
    for k in ("浅", "深"):
        save_figure(f"冬{k}", build(k))
