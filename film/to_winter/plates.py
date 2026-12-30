"""换季要用的几张底子，一次算好放进 work/to_winter/：

  K.npy      换色系数：把秋天任何一帧换到冬夜的光下（叶子还在，没有雪，灯没亮）
  夜枝.npy   冬夜的画面去掉雪和灯：叶子落光以后露出来的就是它
  暮差.npy   远山天黑到一半时的颜色差：露出来的山和旁边一直露着的山走同一条路变黑
  昼比.npy   同一个地方白天比夜里亮多少倍：夜枝乘上它，就是白天光线下的秃树
  灯圈.npy   五盏路灯照得到的圈（0–1）：灯没开时圈里用换了光的秋天，开灯时整圈换成冬夜
  叶、雪、灯.npy   三张时间图：每个像素在过渡的第几帧掉叶子、积上雪、亮起来
  海、天、树、枝叶、海前叶、灯帽.npy   哪里是海、是天、是会落叶的树、是镜头前虚焦的枝叶、是挡在海前面的树冠、是路灯顶上的雪
秋天和冬天两张底图的形状是对齐的，在每个小窗里拟合「秋天的颜色 → 冬夜的颜色」的线性关系；雪、灯、镜头前虚焦的叶子不参加拟合。

用法：python -m film.to_winter.plates      要先有 work/autumn/ 和 work/winter/
"""

import cv2, numpy as np, time
from scipy.ndimage import median_filter
from pathlib import Path
from film.to_winter.lamps import LANTERN, Lamps, DAY as LAMP
from film.to_winter.poles import night3
from film.common.files import TO_WINTER, WORK, write

F = np.float32
W, H = 2880, 2168
LAMPS = [
    (654, 763, 190), (625, 1132, 130), (2600, 1512, 165), (2117, 1578, 115), (2788, 1866, 150)
]  # 灯罩正中、光照到多远
LAMP_ON = [286, 262, 246, 274, 256]  # 五盏灯各在第几帧亮
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
fat = lambda m, r: cv2.dilate(m.astype(np.uint8), el(r))
u8 = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def poly(*ps):
    m = np.zeros((H, W), np.uint8)
    [cv2.fillPoly(m, [np.int32(p)], 1) for p in ps]
    return m


def head(q, b, *ks):
    m = poly(*[q[k] for k in ks])
    m[b + 1 :] = 0
    return m  # 一盏灯占的地方，只到灯底（第 b 行）为止：下面的灯杆在 poles.py 里单独画


def fit(I, p, w, r, eps, far=6):
    """每个小窗里 p ≈ A·I + b。w 是哪些像素参加；窗里没有能用的就看更大的窗。返回放大回整幅的 (A 的三列, b)。"""
    f = 1 / 4
    s = lambda v: cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ws = s(w)
    I, p = I / 255, p / 255
    out = []
    for big in (False, True):
        g = lambda v: G(v, (r * far if big else r) * f / 1.6)
        n = g(ws) + 1e-5
        m = lambda v: g(s(v * w)) / n
        mi = [m(I[..., i]) for i in range(3)]
        mp = [m(p[..., c]) for c in range(3)]
        C = np.empty(n.shape + (3, 3), F)
        X = np.empty(n.shape + (3, 3), F)
        for i in range(3):
            for j in range(i, 3):
                C[..., i, j] = C[..., j, i] = m(I[..., i] * I[..., j]) - mi[i] * mi[j]
            for c in range(3):
                X[..., i, c] = m(I[..., i] * p[..., c]) - mi[i] * mp[c]
        C += np.eye(3, dtype=F) * eps
        A = np.linalg.solve(C.astype(np.float64), X.astype(np.float64)).astype(F)
        out.append((A, np.stack([mp[c] - sum(A[..., i, c] * mi[i] for i in range(3)) for c in range(3)], -1), n))
    (A, b, n), (A2, b2, _) = out
    k = sm(0.02, 0.16, n)[..., None]
    A = A2 + (A - A2) * k[..., None]
    b = b2 + (b - b2) * k
    up = lambda v: cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([up(A[..., 0, :]), up(A[..., 1, :]), up(A[..., 2, :]), up(b)], -1).astype(np.float16)


def use(K, I):
    """拿算好的系数换色。I 是 0–255。"""
    I = I.astype(F)
    K = K.astype(F)
    return np.stack(
        [
            K[..., c] * I[..., 0] + K[..., 3 + c] * I[..., 1] + K[..., 6 + c] * I[..., 2] + K[..., 9 + c] * 255
            for c in range(3)
        ],
        -1,
    )


def spread(v, w, ss):
    """只认 w 里的像素，往外铺开：近处有就用近处的，没有再看远的。"""
    a = b = 0
    k = 1.0
    for s in ss:
        a = a + k * G(v * w[..., None], s)
        b = b + k * G(w, s)
        k *= 0.012
    return a / np.maximum(b, 1e-12)[..., None]


def large(m, least=5000):
    n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    on = st[:, 4] > least
    on[0] = False
    return on[lb]  # 叶子缝里漏出来的一小块远山不作准，不然山上会多一团圆的暗影


def day(S, t=0):
    v = np.array(np.load(S / "autumn/原片.npy", mmap_mode="r")[t])
    v[992:2168, 672:2128] = np.load(S / "autumn/底_景.npy", mmap_mode="r")[t]
    return Lamps(S)(v)


SEA = [
    [(0, 752), (560, 752), (1120, 758), (2050, 768), (2330, 786), (2620, 778), (2880, 800), (2880, 1812), (2850, 1808), (2800, 1802), (2762, 1797), (2728, 1789), (2718, 1790), (2708, 1785), (2690, 1776), (2668, 1767), (2652, 1762), (2640, 1760), (2626, 1762), (2607, 1768), (2584, 1785), (2570, 1779), (2550, 1773), (2529, 1768), (2529, 1721), (2505, 1714), (2493, 1714), (2489, 1676), (2446, 1606), (2423, 1566), (2386, 1520), (2318, 1485), (2225, 1470), (2170, 1420), (2120, 1300), (2060, 1120), (1990, 960), (1880, 1160), (1760, 1120), (1650, 960), (1560, 880), (1420, 850), (1290, 840), (1100, 800), (700, 860), (0, 820)]
]
TREES = [
    (0, 760), (260, 790), (460, 830), (700, 850), (860, 855), (1030, 855), (1080, 812), (1180, 790), (1300, 790),
    (1480, 812), (1560, 826), (1700, 830), (1900, 1040), (2080, 1240), (2200, 1240), (2460, 1460), (2560, 1700),
    (2880, 1700), (2880, 2168), (0, 2168)
]
HOUSES = [
    [(730, 1390), (880, 1370), (1100, 1440), (1100, 1640), (730, 1640)],
    [(1400, 1400), (1600, 1370), (1860, 1440), (1880, 1700), (1400, 1700)],
    [(1880, 1560), (2450, 1560), (2560, 1800), (2450, 1960), (1960, 1960), (1880, 1800)],
    [(2450, 1690), (2600, 1740), (2880, 1812), (2880, 2168), (2500, 2168), (2500, 2060), (2450, 1860)],
]
POST = [
    [(212, 1664), (236, 1630), (330, 1616), (480, 1620), (600, 1632), (700, 1636), (750, 1668), (752, 1710), (748, 2168), (200, 2168)],
    [(730, 2012), (1238, 2057), (1614, 2086), (1892, 2106), (1892, 2168), (736, 2168)],
    [(1882, 1992), (1900, 1974), (2230, 1980), (2392, 1990), (2480, 2060), (2496, 2100), (2496, 2168), (1880, 2168)],
    [(0, 1968), (204, 1982), (204, 2050), (0, 2046)]
]
CANOPY = [
    [(1180, 0), (1200, 200), (1290, 260), (1325, 370), (1415, 412), (1500, 372), (1590, 330), (1690, 270), (1745, 430), (1750, 590), (1840, 655), (1970, 715), (2060, 700), (2160, 665), (2232, 600), (2236, 480), (2230, 340), (2300, 460), (2350, 505), (2480, 545), (2550, 480), (2620, 430), (2700, 640), (2880, 690), (2880, 0)],
    [(0, 0), (1290, 0), (1290, 275), (1230, 325), (1130, 375), (1000, 455), (660, 430), (560, 240), (420, 220), (200, 130), (0, 130)],
    [(2455, 840), (2600, 825), (2760, 825), (2880, 930), (2880, 1172), (2455, 1172)]
]  # 镜头前虚焦的枝叶大概占哪些地方
HUNG = [
    (1745, 430), (1750, 590), (1840, 655), (1970, 715), (2060, 700), (2160, 665), (2232, 600), (2236, 480),
    (2230, 400)
]  # 其中孤零零悬着的那一片
STRIP = [
    [(636, 806), (676, 806), (690, 1700), (628, 1700)], [(604, 1170), (650, 1170), (650, 1420), (600, 1420)]
]  # 两根灯柱被灯照亮的那一条
PILLAR = [[(2748, 1836), (2820, 1836), (2806, 1930), (2806, 2168), (2746, 2168), (2760, 1930)]]  # 右边近处那根灯柱
HILL = [
    (2600, 690), (2700, 650), (2880, 640), (2880, 752), (2600, 752)
]  # 右边缘那片枫叶的尖：秋天会晃，冬天是一座不动的小山；趁风大先换成不动的
BODY = [
    [(1321, 1300), (1310, 1420), (1255, 1500), (1235, 1700), (1215, 1880), (1262, 1905), (1262, 1960), (1205, 2010), (1130, 2075), (1140, 2168), (1680, 2168), (1672, 2110), (1610, 2060), (1632, 2022), (1752, 1990), (1700, 1850), (1716, 1760), (1690, 1650), (1655, 1500), (1605, 1400), (1600, 1300)]
]  # 一直被她挡着的那一块：秋天那边的底子是补出来的，不可信。她两侧露出来的地方底子是真的，照常用
WALLS = [
    [(738, 1483), (837, 1500), (1088, 1477), (1090, 1568), (1038, 1568), (1036, 1606), (892, 1618), (885, 1612), (850, 1598), (800, 1590), (765, 1597), (760, 1634), (738, 1634)],
    [(1440, 1485), (1612, 1512), (1805, 1478), (1805, 1574), (1645, 1601), (1645, 1720), (1440, 1720)]
]  # 她身后两栋白房子的墙：颜色和雪一样浅，但不是雪
ROOFS = [
    [(738, 1478), (750, 1440), (880, 1385), (1070, 1440), (1096, 1462), (1088, 1474), (837, 1497)],
    [(1440, 1484), (1440, 1400), (1600, 1395), (1700, 1428), (1806, 1474), (1612, 1510)],
    [(1640, 1600), (1819, 1568), (1862, 1612), (1700, 1650)],
]
FIELD = [
    [(1590, 1812), (1690, 1838), (1800, 1880), (1900, 1920), (1962, 1950), (1890, 1975), (1876, 2010), (1590, 2040)]
]  # 包旁边那块斜坡地
# 近处四条台面：(冬天的雪占哪里, 石头或木头本来的上表面, 先薄薄铺一层的起止帧, 再往上往外长厚的起止帧)
LEDGE = [
    ([(1866, 2004), (1870, 1974), (1925, 1947), (2000, 1942), (2110, 1942), (2335, 1952), (2405, 1985), (2478, 2031), (2512, 2068), (2512, 2112), (1866, 2112)], [(1880, 1990), (1900, 1976), (1960, 1970), (1990, 1978), (2100, 1980), (2160, 1973), (2250, 1977), (2330, 1986), (2375, 1990), (2400, 2010), (2440, 2028), (2465, 2045), (2490, 2085), (2492, 2100), (2440, 2086), (2350, 2084), (2240, 2070), (2180, 2070), (2080, 2070), (1990, 2070), (1945, 2058), (1925, 2050), (1941, 2041), (1904, 2019), (1912, 1996)], (290, 372), (356, 440)),
    ([(204, 1712), (206, 1660), (222, 1640), (262, 1612), (345, 1590), (450, 1594), (548, 1603), (675, 1609), (735, 1635), (770, 1655), (770, 1712)], [(218, 1680), (248, 1640), (322, 1618), (402, 1613), (510, 1630), (604, 1637), (711, 1637), (748, 1660), (746, 1672), (704, 1680), (637, 1684), (537, 1680), (416, 1669), (349, 1670), (221, 1681)], (296, 376), (360, 444)),
    ([(700, 1982), (748, 1982), (820, 2006), (945, 2013), (1070, 2025), (1240, 2036), (1614, 2066), (1790, 2076), (1860, 2066), (1902, 2084), (1902, 2132), (1790, 2128), (1600, 2114), (1240, 2086), (1000, 2064), (900, 2060), (700, 2042)], [(707, 2012), (1238, 2059), (1614, 2088), (1858, 2108), (1858, 2116), (1614, 2096), (1238, 2068), (707, 2022)], (284, 330), (298, 430)),
    ([(0, 1930), (208, 1930), (208, 2002), (0, 2002)], [(0, 1966), (204, 1980), (204, 1989), (0, 1975)], (288, 334), (302, 432))
]
# 路灯：两支片子画的不是同一种灯。old 是秋天那盏的帽子和喇叭口，cap、body 是冬天的灯帽和灯身。最大的风里先换成没点亮的冬灯，之后只有光亮起来
CHANGE = [214, 206, 218, 208, 222]  # 五盏灯各在第几帧开始换样子（34 帧换完，都在亮灯以前）
FIR = [(1984, 930), (2010, 940), (2150, 1180), (2246, 1420), (1800, 1420), (1860, 1240)]  # 那棵杉树


def attached(m, sea, far):
    """海面范围里、和岸上连成一片的那些像素（树尖、树冠），离岸不超过 far。"""
    edge = (fat(1 - sea, 2) > 0) & (sea > 0)
    d = cv2.distanceTransform(sea, cv2.DIST_L2, 5)
    n, lb = cv2.connectedComponents(((m & (sea > 0) & (d < far)) | edge).astype(np.uint8))
    on = np.zeros(n, bool)
    on[np.unique(lb[edge])] = True
    on[0] = False
    return on[lb] & m & (sea > 0)


def tops(P, D, sea):
    """画海面范围时顺手圈进来的树：冬天那边的暗枝和枝上的雪；秋天那边的树叶。"""
    y = np.arange(H, dtype=F)[:, None]
    g = G(P, 0.8)
    V = g.max(2)
    w = g[..., 2] - g[..., 0]
    low = (y > 780) & (np.arange(W)[None] < 2330)
    a = ((V < 62) | (V > 104) & (w < -7)) & low
    a = attached(cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0, sea, 170)
    r = D[..., 2] - D[..., 0]
    b = (r > 14) & (D.max(2) < 224) & low
    b = attached(cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, el(2)) > 0, sea, 90)
    return fat(a, 1) | fat(a & (V > 84) & (w < -5), 4) * sea, fat(
        b, 2
    ) * sea  # 雪的边是虚的，多让出几个像素，不然会留一圈白线


def gaps(P, D):
    """树干之间、杉树枝条之间露出来的一块块海面，两处分开给。"""
    a = (D.max(2) > 165) & (D[..., 0] - D[..., 2] > 4) & (P.max(2) > 74) & (P.max(2) < 150)
    u = (
        a
        & ((P[..., 1] >= P[..., 0] - 6) | (P[..., 0] - P[..., 2] > 40) & (P[..., 1] >= P[..., 0] - 18))
        & (poly([(300, 860), (1300, 860), (1300, 1330), (300, 1330)]) > 0)
    )
    v = a & (P[..., 1] >= P[..., 0] - 15) & (P[..., 2] < P[..., 0] - 20) & (poly(FIR) > 0)
    return [cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, el(2)) for q in (u, v)]


def masks(P, D, sea):
    y = np.arange(H, dtype=F)[:, None]
    x = np.arange(W, dtype=F)[None]
    V = P.max(2)
    warm = P[..., 2] - P[..., 0]
    red = (P[..., 2] - P[..., 1] > 40) & (V > 120)
    sea = sea > 0
    snow = np.where(
        y > 744,
        (V > 86) & (warm < 0),
        ((V > 88) & (warm < -10) & (P.mean(2) > 74) | (V > 100) & (warm <= 8)) & (y > np.where(x > 2560, 326, 300)),
    )
    snow |= (y > 1560) & (V > 150) & (np.abs(warm) < 46) & (x < 2520) & ~((x > 640) & (x < 770) & (y > 1690))
    snow &= ~((y > 744) & sea) & ~((y > 744) & (P[..., 1] >= P[..., 0] - 3) & (V < 140))
    snow &= poly(*WALLS) == 0
    snow |= (poly(*[q["cap"] for q in LANTERN]) > 0) & (V > 96) & (warm < 6)
    light = (
        np.where(y < 760, ((warm > 8) & (V > 70)) | red, (warm > 34) & (V > 140))
        & ~((y > 752) & sea)
        & ~((y > 1660) & (poly(*POST) > 0))
    )
    light |= (poly(*STRIP) > 0) & (warm > 4)
    near = np.max([1 - sm(0.78, 1, np.hypot(x - a, y - b) / r) for a, b, r in LAMPS], 0).astype(
        F
    )  # 石柱右边那面自己就是暖的，不算灯
    ch = D[..., 2] - D[..., 0]
    lead = ((ch > 30) & (y < 700)) | ((ch > 66) & (y > 860) & (y < 1140) & (x > 2480)) | ((D.max(2) < 96) & (y < 420))
    return (
        snow.astype(np.uint8),
        light.astype(np.uint8),
        near,
        cv2.morphologyEx(lead.astype(np.uint8), cv2.MORPH_OPEN, el(3)) | poly(*CANOPY),
    )


def rank(v):
    o = np.sort(v[::4, ::4].ravel())
    return np.interp(v, o[::64], np.linspace(0, 1, len(o[::64]))).astype(F)


def noise(seed, s, asp=1.0):
    return cv2.resize(
        cv2.GaussianBlur(
            np.random.default_rng(seed).normal(size=(H // 2, W // 2)).astype(F),
            (0, 0),
            sigmaX=s / 2 * asp,
            sigmaY=s / 2,
        ),
        (W, H),
        interpolation=cv2.INTER_LINEAR,
    )


def settle(sn, D):
    """每个有雪的像素第几帧积上雪。
      树、灌木上的雪团：一团一团先后慢慢变白，中间比边上早一点
      屋顶、坡地：细细的雪粉均匀落上去，越落越密
      墙顶、石柱、栏杆：先在本来的上表面铺薄薄一层（石缝最后填满），再从那条边往上、往外长厚，所以不会有雪悬在半空
    返回（第几帧开始，几帧变白）。"""
    even = lambda q, m: np.interp(q, (o := np.sort(q[m])[::23]), np.linspace(0, 1, len(o)))
    d = cv2.distanceTransform(sn, cv2.DIST_L2, 5)
    big = G(cv2.dilate(d, el(9)), 6)
    core = np.clip(d / np.maximum(big, 2.0), 0, 1)
    fine, mid, wide, lump = (
        rank(noise(6, 2.2, 2.0)),
        rank(noise(14, 26, 1.7)),
        rank(noise(4, 90)),
        rank(noise(17, 34, 1.4)),
    )
    on = sn > 0
    flat = G((poly(*ROOFS) | poly(*HOUSES[2:]) | poly(*FIELD)).astype(F), 16)
    st = flat * (290 + 100 * even(0.50 * fine + 0.22 * mid + 0.28 * wide, on & (flat > 0.5))) + (1 - flat) * (
        286 + 92 * even(0.62 * lump + 0.38 * wide, on & (flat <= 0.5)) + 16 * (1 - core)
    )
    ln = 40 * flat + 48 * (1 - flat)
    crack = 1 - sm(70, 130, G(D.max(2), 1.0))
    for zone, top, (a0, a1), (b0, b1) in LEDGE:
        z = (poly(zone) > 0) & on
        r = poly(top)
        far = cv2.distanceTransform(1 - r, cv2.DIST_L2, 5)
        m = G(cv2.dilate((far * z).astype(F), el(34)), 14)
        st = np.where(
            z,
            np.where(
                r > 0,
                a0 + (a1 - a0) * even(0.52 * fine + 0.20 * mid + 0.28 * crack, z & (r > 0)),
                b0 + (b1 - b0) * np.clip(far / np.maximum(m, 3), 0, 1) ** 0.9 + 9 * (mid - 0.5),
            ),
            st,
        )
        ln = np.where(z, np.where(r > 0, 24, 14), ln)
    return np.where(on, st, 999).astype(F), ln.astype(F)


def maps(P, D, snow, light, near, sea, crown):
    """落叶、积雪、亮灯的时间图（过渡里的第几帧，60 帧一秒）。"""
    y = np.arange(H, dtype=F)[:, None]
    x = np.arange(W, dtype=F)[None]
    r = np.random.default_rng(5)
    post, house, body = (poly(*q) for q in (POST, HOUSES, BODY))
    fol = cv2.morphologyEx(
        ((D[..., 2] - D[..., 0] > 16) & (y > 744)).astype(np.uint8) * (1 - post) * (1 - sea), cv2.MORPH_OPEN, el(3)
    )
    sat = fol * (D[..., 2] - D[..., 0] > 0.30 * D[..., 2])
    hs = house * (
        1 - fat(cv2.morphologyEx(sat.astype(np.uint8), cv2.MORPH_OPEN, el(2)), 4)
    )  # 米白的屋顶不是树叶：颜色要够浓才算
    tree = (G(fol.astype(F), 26) > 0.16).astype(np.uint8) * poly(TREES) * (1 - post) * (1 - sea) * (
        1 - hs
    ) | crown * poly(TREES) * (1 - post)  # 伸到海面前面的树冠也会掉叶子
    # 落叶：细一层噪声管叶子大小的洞，粗一层管哪片树先秃，靠右（迎风）的先落。树是第 96–236 帧；其余的地方形状一样，之后悄悄换过去；一直被她挡着的那块趁早换
    t = 0.46 * rank(noise(1, 7, 1.3)) + 0.34 * rank(noise(2, 60)) + 0.20 * (1 - x / W)
    leaf = 96 + rank(t) * 140
    early = 150 + 40 * rank(noise(9, 90))
    wb = G(body.astype(F), 9)
    leaf = np.where(tree > 0, leaf, (236 + 56 * rank(noise(3, 220))) * (1 - wb) + early * wb)
    hl = G(poly(HILL).astype(F), 9)
    leaf = (leaf * (1 - hl) + (138 + 12 * rank(noise(9, 90))) * hl).astype(F)
    for q, d, c in zip(LANTERN, LAMP, CHANGE):
        r0 = fat(head(q, d[1], "old", "cap", "body"), 3) > 0
        leaf[r0] = c
        tree = np.where(r0, 0, tree).astype(np.uint8)
    sn = cv2.morphologyEx(snow, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    st, ln = settle(sn, D)
    st = np.where((sn == 0) & (fat(sn, 2) > 0), cv2.erode(st, el(2)) + 4, st)  # 第 284–450 帧
    m = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, _, ce = cv2.connectedComponentsWithStats(fat(m, 2))
    on = np.where(ce[:, 1] < 744, 250 + 130 * r.beta(1.5, 1.6, n), 282 + 70 * r.random(n))
    for x0, y0, v in np.load(
        Path(__file__).with_name("lamp_times.npy")
    ):  # 哪块灯光几时亮是随机排的，排好以后固定下来：改别处不会让整幅的灯光重新排一遍
        d = np.hypot(ce[:, 0] - x0, ce[:, 1] - y0)
        d[0] = 1e9
        k = int(d.argmin())
        on[k] = v if d[k] < 24 else on[k]
    on[0] = 999
    for i in range(1, n):  # 灯柱、灯旁边被照暖的地方跟着那盏灯
        q = [(np.hypot(ce[i][0] - a, ce[i][1] - b) / R, j) for j, (a, b, R) in enumerate(LAMPS)] + [
            (0.9 * np.hypot((ce[i][0] - a) * 4, max(ce[i][1] - b, 0) * 0.5) / R, j)
            for j, (a, b, R) in enumerate(LAMPS)
            if ce[i][1] > b
        ]
        q = min(q)
        if q[0] < 1:
            on[i] = LAMP_ON[q[1]]
    return dict(树=tree, 叶=leaf, 雪=st, 雪慢=ln, 灯=on.astype(F)[lb], 雪有=sn, 灯有=m)


def unlit(bn, P, N):
    """没点亮的冬灯：灯身照冬天那张画的形状，玻璃是暗的，灯帽上没有雪；秋天那盏的帽子拿左右两边的背景补掉。"""
    bn = bn.copy()
    for q, d in zip(LANTERN, LAMP):
        al = fat(head(q, d[1], "old", "cap", "body"), 2)
        ys, xs = np.where(al)
        c = N.copy()
        for y in range(ys.min(), ys.max() + 1):
            x = np.where(al[y])[0]
            a, b = x.min() - 3, min(x.max() + 3, W - 1)
            l, r = (
                N[y - 1 : y + 2, max(a - 9, 0) : a].mean((0, 1)),
                N[y - 1 : y + 2, b : min(b + 9, W) + 1].mean((0, 1)),
            )
            k = np.linspace(0, 1, b - a)[:, None]
            c[y, a:b] = l * (1 - k) + r * k
        c = cv2.GaussianBlur(c, (0, 0), 1.0)
        body, cap = (G(head(q, d[1], v).astype(F), 0.8)[..., None] for v in ("body", "cap"))
        v = P.mean(2, keepdims=True) / 255
        c = c * (1 - body) + F([74, 63, 52]) * (0.26 + 0.80 * v**1.2) * body
        c = c * (1 - cap) + F([66, 58, 52]) * (0.16 + 0.72 * v) * cap
        e = G(al.astype(F), 1.0)[..., None]
        bn = bn * (1 - e) + c * e
    return bn


def build(S):
    P = np.load(S / "winter/空背景.npy").astype(F)
    P[744:1840] = np.load(S / "winter/海.npy", mmap_mode="r")[0]
    night3(P)
    D = day(S).astype(F)
    sea = poly(*SEA)
    top, crown = tops(P, D, sea)
    sea = sea * (1 - top)
    g1, g2 = gaps(P, D)
    snow, light, near, lead = masks(P, D, sea)
    snow = snow * (1 - g1)
    z = maps(P, D, snow, light, near, sea, crown)
    sea, body = sea | (g1 | g2) * (1 - fat(z["雪有"], 4)), poly(*BODY)
    y = np.arange(H, dtype=F)[:, None]
    w = (
        1 - np.maximum.reduce([fat(snow, 4), fat(light, 5), fat(lead, 16), (near > 0).astype(np.uint8), body])
    ).astype(F)
    K = fit(D, P, w, 90, 4e-3)
    N = np.clip(use(K, D), 4, 255)
    N[:810] = np.clip(use(K[:810], cv2.bilateralFilter(D[:810], 11, 16, 4)), 4, 255)
    U = P  # 远山先去掉压缩留下的细颗粒，不然提亮成白天会放大成一片麻点
    # 夜枝：去掉雪和灯。树上用旁边没有雪的暗处补；墙、房子、远处的山用换了光的秋天（形状都在）；她身后用冬天自己的
    m = (fat(z["雪有"], 3) | fat(z["灯有"], 6)).astype(F)
    dark = (
        (U.max(2) < np.where(y < 760, 126, 112)).astype(F)
        * (1 - fat(poly(*POST), 3) * (y > 1560))
        * (1 - poly(*PILLAR))
    )
    fill = spread(U, cv2.erode(1 - m, el(3)) * dark, (9, 26, 80, 240))
    k = G(m, 1.2)[..., None]
    lg = np.log(G(D.max(2), 1.0) + 10)
    lg = np.roll(lg, (22, -34), (0, 1))
    hp = np.exp(0.62 * np.clip(lg - G(lg, 24), -0.8, 0.6))[..., None]
    bare = (
        U * (1 - k) + (fill * hp * 0.92 + 0.08 * np.minimum(U, fill * 1.6)) * k
    )  # 雪盖住的枝叶长什么样看不见：借秋天叶子的明暗，错开一点放，叶子掉了露出来的是后面另一层，不是一团雾
    pane = (poly(*WALLS) * (U.max(2) < 74)).astype(F)
    wl = G((poly(*WALLS) * fat(z["灯有"], 4)).astype(F), 1.0)[..., None]
    dkw = spread(U, pane, (7, 20, 60, 200))  # 没开灯的窗：旁边黑窗的颜色
    tr = G(np.maximum(z["树"], body).astype(F), 3)[..., None]
    ca = G((fat(lead, 8) * (y < 752)).astype(F), 4)[..., None]
    bn = bare * tr + (U * (1 - k) + (N * (1 - ca) + fill * ca) * k) * (1 - tr)
    bn = bn * (1 - wl) + dkw * wl  # 秋天那边被虚焦枫叶挡着的地方，换了光也不可信，改用旁边的颜色
    st = G(poly(*STRIP).astype(F), 1.5)[..., None] * (1 - near[..., None])
    bn = bn * (1 - st) + N * st
    bn = bn * (1 - near[..., None]) + N * near[..., None]
    bn = unlit(bn, P, N)
    # 昼比：白天 ÷ 夜里。三块分开算：远山和天、海、近处。树叶不算（要的是秃树、泥地、墙的比例）
    q8 = lambda v: cv2.resize(v, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    up = lambda v: cv2.resize(v, (W, H), interpolation=cv2.INTER_CUBIC)
    lg = np.log(np.clip(D, 6, 250) / N)
    fol = D[..., 2] - D[..., 0] > 6
    far = ((y < 752) | (y < 806) & (np.arange(W)[None] > 2050)) & (sea == 0)
    ok = [
        large(far & (fat(lead, 22) == 0)),
        (sea > 0) & (D.max(2) < 215) & (fat(lead, 10) == 0),
        (y > 760) & (sea == 0) & ~fol & (body == 0) & (snow == 0),
    ]
    lg = np.where(
        (sea > 0)[..., None],
        np.log(np.clip(D, 6, 250) / np.clip(P, 6, 255)),
        np.where(far[..., None], np.log(np.clip(D, 6, 250) / np.clip(bn, 4, 255)), lg),
    )  # 海和远山直接拿「秋天 ÷ 这里用的底图」，露出来的一块和旁边没被挡过的才接得上
    r = [
        up(
            spread(
                q8((lg * m[..., None]).astype(F)) / np.maximum(q8(m.astype(F)), 1e-3)[..., None],
                (q8(m.astype(F)) > 0.25).astype(F) * q8(m.astype(F)),
                (6, 18, 50, 140),
            )
        )
        for m in ok
    ]
    zf, zs = (G(m.astype(F), 1.5)[..., None] for m in (far, sea > 0))
    lr = r[2] * (1 - zf - zs) + r[0] * zf + r[1] * zs
    cl = (
        up(
            spread(
                q8((np.log(N / np.clip(bn, 4, 255)) * ok[0][..., None]).astype(F))
                / np.maximum(q8(ok[0].astype(F)), 1e-3)[..., None],
                (q8(ok[0].astype(F)) > 0.25).astype(F) * q8(ok[0].astype(F)),
                (6, 18, 50, 140),
            )
        )
        * zf
    )  # 远山：换了光的秋天比冬夜底图差多少
    lb = np.log(np.clip(bn, 4, 255))
    wo = q8(ok[0].astype(F))
    gap = (
        G(fat(poly(HUNG), 30).astype(F), 26)[..., None]
        * zf
        * (
            up(
                spread(
                    q8((lb * ok[0][..., None]).astype(F)) / np.maximum(wo, 1e-3)[..., None],
                    (wo > 0.25) * wo,
                    (6, 18, 50, 140),
                )
            )
            - G(lb, 46)
        )
    )
    lr = lr + gap
    cl = cl + gap  # 悬着的那片叶子后面，冬夜那张画偏蓝：天黑以前按四周山的颜色来
    lr = lr - zf * 0.5 * (lb - G(lb, 46))  # 远山隔着雾气，白天的明暗差只有夜里的一半
    d = np.exp(lr) * np.clip(bn, 4, 255)
    lr[..., 1] -= zf[..., 0] * np.log(
        np.maximum(d[..., 1] / ((d[..., 0] + d[..., 2]) / 2 + 9), 1)
    )  # 雾气不能太青，不然傍晚一加金光就发绿
    sky = np.zeros((H, W), np.uint8)
    g = G(P, 2.0)
    e = np.abs(cv2.Sobel(g.mean(2), cv2.CV_32F, 0, 1, ksize=3))
    for x in range(W):
        c = np.where(e[4:560, x] > 5.5)[0]
        sky[: (c[0] + 4 if len(c) and x > 505 else 0), x] = 1
    top = cv2.medianBlur((sky.sum(0)).astype(F)[None].repeat(3, 0), 5)[0]
    wide = median_filter(top, 81)
    top = np.where(np.abs(top - wide) > 14, wide, top)  # 枝条缝里的假山脊不算
    sky = (y < np.convolve(np.pad(top, 6, mode="edge"), np.ones(13) / 13, "valid")[None]).astype(np.uint8)
    O = S / "to_winter"
    O.mkdir(exist_ok=True)
    sv = lambda n, v: np.save(O / f"{n}.npy", v)
    sv("K", K)
    sv("夜枝", u8(bn))
    sv("昼比", lr.astype(np.float16))
    sv("暮差", cl[:800].astype(np.float16))
    sn = G(fat(z["雪有"], 2).astype(F), 1.5)
    rr = [np.hypot(np.arange(W, dtype=F)[None] - a, y - b) / r for a, b, r in LAMPS]
    sv(
        "灯圈",
        (np.max([np.maximum(1 - sm(0.30, 0.46, v), (1 - sm(0.78, 1, v)) * (1 - sn)) for v in rr], 0) * 255).astype(
            np.uint8
        ),
    )  # 圈里的雪不跟灯一起出来，按它自己的时间积
    sv("海前叶", crown)
    sv("灯帽", z["雪有"] * poly(*[q["cap"] for q in LANTERN]))
    sv("枝叶", poly(*CANOPY))
    sv("叶", z["叶"].astype(np.float16))
    sv("雪", z["雪"].astype(np.float16))
    sv("雪慢", np.uint8(np.rint(z["雪慢"])))
    sv("灯", z["灯"].astype(np.float16))
    sv("树", z["树"])
    sv("海", sea)
    sv("天", sky)
    return D, N, bn, bn * np.exp(lr), z, sky


if __name__ == "__main__":
    S = WORK
    T = time.time()
    D, N, bn, Wd, z, sky = build(S)
    s = lambda v, k=0.44: cv2.resize(u8(v), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    jpg = lambda n, v: write(TO_WINTER / f"预览/{n}.jpg", v)
    q = lambda v, a, b: np.repeat(np.clip((v - a) / (b - a) * 255, 0, 255)[..., None], 3, 2)
    jpg("底子", np.vstack([np.hstack([s(D), s(Wd)]), np.hstack([s(N), s(bn)])]))
    jpg(
        "时间图",
        np.vstack(
            [
                np.hstack([s(q(z["叶"], 90, 290)), s(q(z["雪"], 280, 460))]),
                np.hstack([s(q(z["灯"], 240, 400)), s(np.dstack([z["树"] * 255, sky * 255, z["雪有"] * 255]))]),
            ]
        ),
    )
    P = np.load(S / "winter/空背景.npy")
    jpg(
        "关灯",
        np.hstack(
            [
                np.vstack(
                    [
                        v[max(b - 150, 0) : b + 150, max(a - 150, 0) : max(a - 150, 0) + 242].astype(np.uint8)
                        for v in (P, bn, Wd.clip(0, 255), N)
                    ]
                )
                for a, b, _ in LAMPS
                if b < 2018
            ]
        ),
    )
    print(round(time.time() - T, 1), "秒")
