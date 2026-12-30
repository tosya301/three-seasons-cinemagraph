"""秋天的五盏路灯换成冬天那种提灯，白天，没亮。镜头一直不动，同一盏灯不该换了季就变样。

灯帽、玻璃、底座的形状照冬天那张画；颜色从秋天那盏上取：灯帽朝天的一面晒着太阳，玻璃半透，看得见后面的景。飘过灯前面的枫叶仍旧在灯前面。灯柱在 poles.py。

用法：python -m film.to_winter.lamps      算好五张小图放进 work/to_winter/路灯.npy
"""

import cv2, numpy as np
from pathlib import Path
from film.to_winter.poles import Poles
from film.common.files import TO_WINTER, WORK

F = np.float32
W, H = 2880, 2168


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# old 是秋天那盏的圆盘帽和喇叭口，cap、body 是冬天的灯帽和灯身
LANTERN = [
    dict(old=[(592, 720), (704, 720), (704, 764), (672, 788), (663, 802), (663, 935), (641, 935), (641, 802), (634, 788), (592, 764)], cap=[(604, 742), (606, 736), (616, 722), (636, 710), (668, 708), (690, 721), (702, 738), (698, 744), (684, 744), (622, 744)], body=[(618, 741), (690, 741), (672, 798), (668, 808), (661, 815), (661, 935), (645, 935), (645, 815), (638, 806), (634, 797)]),
    dict(old=[(608, 1115), (650, 1115), (650, 1142), (608, 1142)], cap=[(600, 1121), (603, 1114), (614, 1106), (628, 1102), (640, 1108), (649, 1117), (646, 1123), (606, 1124)], body=[(605, 1121), (648, 1121), (641, 1160), (632, 1166), (632, 1300), (622, 1300), (622, 1166), (613, 1160)]),
    dict(old=[(2588, 1481), (2636, 1481), (2636, 1506), (2620, 1508), (2615, 1530), (2615, 1640), (2592, 1640), (2592, 1508), (2588, 1506)], cap=[(2575, 1499), (2578, 1485), (2591, 1473), (2606, 1467), (2617, 1472), (2628, 1484), (2637, 1496), (2624, 1501), (2600, 1498), (2582, 1501)], body=[(2584, 1497), (2626, 1497), (2617, 1540), (2610, 1546), (2609, 1654), (2594, 1654), (2595, 1548), (2588, 1544)]),
    dict(old=[(2094, 1551), (2136, 1551), (2136, 1575), (2124, 1577), (2124, 1650), (2109, 1650), (2109, 1577), (2094, 1575)], cap=[(2095, 1567), (2098, 1558), (2110, 1548), (2118, 1547), (2128, 1554), (2136, 1563), (2131, 1569), (2100, 1569)], body=[(2101, 1566), (2131, 1566), (2124, 1597), (2120, 1600), (2120, 1690), (2111, 1690), (2111, 1600), (2107, 1597)]),
    dict(old=[(2764, 1836), (2814, 1836), (2814, 1860), (2806, 1862), (2796, 1894), (2796, 1920), (2782, 1920), (2782, 1894), (2772, 1862), (2764, 1860)], cap=[(2762, 1850), (2765, 1843), (2776, 1833), (2790, 1825), (2802, 1832), (2814, 1846), (2812, 1852), (2768, 1853)], body=[(2768, 1849), (2813, 1849), (2805, 1892), (2796, 1897), (2793, 1900), (2792, 1928), (2778, 1928), (2780, 1900), (2773, 1892)])
]
# 每盏灯：玻璃到哪一行为止、底座到哪一行为止（再往下是秋天的灯柱）；从秋天那盏上取深色、晒亮的颜色的两个小框
DAY = [
    (797, 816, (646, 776, 656, 794), (622, 730, 680, 737)),
    (1161, 1168, (616, 1146, 632, 1160), (620, 1126, 640, 1134)),
    (1544, 1551, (2600, 1514, 2608, 1534), (2600, 1489, 2624, 1497)),
    (1597, 1602, (2112, 1580, 2121, 1600), (2106, 1558, 2120, 1566)),
    (1892, 1900, (2785, 1866, 2797, 1886), (2778, 1845, 2800, 1852)),
]


class Lamps:
    def __init__(s, S):
        f = Path(S) / "to_winter/路灯.npy"
        if not f.exists():
            f.parent.mkdir(exist_ok=True)
            np.save(
                f, np.array([make(i, *base(S, q)) for i, q in enumerate(LANTERN)], dtype=object), allow_pickle=True
            )
        s.it = np.load(f, allow_pickle=True)
        s.poles = Poles(S, [q["ink"] for q in s.it], [q["sun"] for q in s.it])

    def __call__(s, f):
        """画进一整幅秋天的画面（就地改）：先换灯杆，再画灯。画面里要是正好有枫叶飘在前面，叶子留在上面。"""
        was = [f[y : y + h, x : x + w].astype(F) for (x, y), (h, w) in ((q["at"], q["a"].shape) for q in s.it)]
        s.poles.day(f)  # 有没有叶子要看没动过的画面，不然刚画上的杆子顶会被当成叶子的描边
        for q, u in zip(s.it, was):
            x, y = q["at"]
            h, w = q["a"].shape
            z = f[y : y + h, x : x + w]
            v = z.astype(F)
            a = q["a"][..., None]
            k = leaf(u, q["med"], q["ch"])
            c = q["c"]
            if k is not None:
                k = k[..., None]
                c = c * (1 - k) + np.clip(u - q["med"] * (1 - k), 0, 255 * k)
            z[:] = np.clip(np.rint(v * (1 - a) + c * a), 0, 255).astype(np.uint8)
        return f


def leaf(v, med, ch):
    """灯前面有没有飘过的枫叶：没有返回 None，有就返回每个像素被叶子盖住多少（0–1）。拿“没有叶子时的样子”作对照，看颜色往叶子那边偏了多少。"""
    b, r = v[..., 0], v[..., 2]
    d = v - med
    hot = ((r - b > 40) & (r - v.min(2) > 0.36 * r) & (np.abs(d).max(2) > 22) & (ch < 60)).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if hot.sum() < 12:
        return None
    w = hot.astype(F)
    g = lambda u, n: cv2.GaussianBlur(u, (0, 0), n)
    near = cv2.dilate(hot, np.ones((31, 31), np.uint8))
    col = (g(v * w[..., None], 4) + 1e-3 * g(v * w[..., None], 24)) / (g(w, 4) + 1e-3 * g(w, 24) + 1e-9)[..., None]
    e = col - med
    k = np.clip((d * e).sum(2) / np.maximum((e * e).sum(2), 400), 0, 1)
    dark = (
        np.clip((-d.mean(2) - 14) / 46, 0, 1)
        * cv2.dilate(hot, np.ones((9, 9), np.uint8))
        * (1 - sm(96, 150, v.max(2)))
    )
    return cv2.GaussianBlur(
        np.clip(np.maximum(sm(0.06, 0.82, k), dark) * near, 0, 1).astype(F), (0, 0), 0.8
    )  # dark：叶子的描边。要真的够黑才算：半透明的叶子压在米白的旧灯帽上也会变暗，那不是描边


def base(S, q):
    """灯周围那一小块：冬天的画、秋天一整圈的中位数（没有飘过的叶子）。"""
    S = Path(S)
    p = np.concatenate([q["old"], q["cap"], q["body"]])
    x0, y0 = p.min(0) - 10
    x1, y1 = p.max(0) + 11
    o = np.load(S / "autumn/原片.npy", mmap_mode="r")
    return (
        np.load(S / "winter/空背景.npy", mmap_mode="r")[y0:y1, x0:x1].astype(F),
        np.median(np.stack([o[t][y0:y1, x0:x1] for t in range(0, len(o), 8)]), 0).astype(F),
        x0,
        y0,
    )


def make(i, P, med, x0, y0):
    q = LANTERN[i]
    yb, yc, dk, lt = DAY[i]
    h, w = med.shape[:2]
    k = 4
    pick = lambda b: np.median(med[b[1] - y0 : b[3] - y0, b[0] - x0 : b[2] - x0].reshape(-1, 3), 0).astype(F)
    y = (np.arange(h * k, dtype=F)[:, None] + 0.5) / k - 0.5 + y0
    x = (np.arange(w * k, dtype=F)[None] + 0.5) / k - 0.5 + x0

    # 先画成四倍大再缩回来，边缘才没有锯齿
    def ply(p):
        m = np.zeros((h * k, w * k), np.uint8)
        cv2.fillPoly(m, [np.int32(np.rint((np.array(p, float) - [x0, y0] + 0.5) * k * 16))], 255, cv2.LINE_AA, 4)
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(F) / 255

    big = lambda v: cv2.resize(v, (w * k, h * k), interpolation=cv2.INTER_CUBIC)
    low = lambda v: cv2.GaussianBlur(cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.7)
    cap, body = ply(q["cap"]), ply(q["body"])
    old = low(ply(q["old"]))
    ink, sun = pick(dk), pick(lt)
    all_ = low(np.maximum(cap, body))
    ring = (
        (cv2.dilate(low(np.maximum(cap, body * (y < yb))), np.ones((17, 17), np.uint8)) > 0.5)
        & (all_ < 0.02)
        & (old < 0.02)
    )
    bg = np.median(med[ring], 0).astype(F)
    ink = ink * min(1.0, 58 / float(ink.mean()))  # 树荫里那两盏颜色太浅，看不出边框，压深一点
    # 玻璃：冬天亮着的那一整块，四周至少留 2 个像素的边框；中间更亮的一块留一点点明暗
    v = (
        (big(cv2.GaussianBlur(P.max(2), (0, 0), 0.7)) > 166)
        * (y < yb)
        * (cv2.erode(body, np.ones((17, 17), np.uint8)) > 0.5)
        * (cap < 0.5)
    )
    n, lb, st, ce = cv2.connectedComponentsWithStats(v.astype(np.uint8))
    gl = cv2.morphologyEx(
        (lb == 1 + np.argmax(st[1:, 4])).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)
    ).astype(F)
    gl = (cv2.GaussianBlur(gl, (0, 0), 3.0) > 0.5).astype(F)
    xs = x[0, gl.max(0) > 0]
    u = np.clip((x - xs.min()) / np.ptp(xs), 0, 1)
    core = sm(168, 222, big(cv2.GaussianBlur(P[..., 0], (0, 0), 1.2)))
    glass = (0.60 * bg + 0.40 * sun) * (0.90 + 0.12 * u + 0.07 * core)[..., None]
    # 灯帽：深色，上半面受天光浅一点，朝太阳的右上边一条亮线
    on = cap > 0.5
    cols = on.any(0)
    top = np.where(cols, on.argmax(0), 0)
    bot = np.where(cols, h * k - 1 - on[::-1].argmax(0), 1)
    n = (np.arange(h * k, dtype=F)[:, None] - top) / k
    g = np.maximum(bot - top, 1) / k
    ux = np.clip((x - x[0, cols].min()) / np.ptp(x[0, cols]), 0, 1)
    up = 1 - sm(-0.6, 0.6, n - g * (0.50 + 0.16 * ux))
    rim = (
        sm(0.9, 1.7, n)
        * (1 - sm(-0.5, 0.5, n - 1.6 - g * 0.17 * sm(0.18, 0.62, ux)))
        * sm(0.10, 0.34, ux)
        * (1 - sm(0.94, 0.99, ux))
    )
    c = np.broadcast_to(ink, (h * k, w * k, 3)).copy()
    c = c * (1 - gl[..., None]) + glass * gl[..., None]
    m = cap[..., None]
    tone = ink * 0.86 * (1 - up[..., None]) + (ink * 0.74 + bg * 0.26) * up[..., None]
    c = c * (1 - m) + (tone * (1 - rim[..., None]) + sun * rim[..., None]) * m
    a = np.maximum(cap, body * (1 - sm(yc - 2, yc + 2, y)))
    a, c = low(a), low(c.astype(F) * a[..., None])
    # 左边那盏的圆盘帽比新灯帽宽一点，伸出来的两头拿旁边的背景补上
    out = 0 * a
    if i == 0:
        yy, xx = np.mgrid[y0 : y0 + h, x0 : x0 + w]
        out = cv2.GaussianBlur(((np.abs(yy - 733) < 12) & (np.abs(xx - 649) < 53)).astype(F), (0, 0), 1.2) * (1 - a)
    row = np.where(
        (np.arange(w)[None] < w / 2)[..., None], med[:, 5:10].mean(1)[:, None], med[:, -10:-5].mean(1)[:, None]
    )
    t = a + out
    c = (c + row * out[..., None]) / np.maximum(t, 1e-4)[..., None]
    return dict(
        ink=ink,
        sun=sun,
        at=(int(x0), int(y0)),
        a=np.clip(t, 0, 1).astype(F),
        c=c.astype(F),
        med=med.astype(F),
        ch=(med[..., 2] - med[..., 0]),
    )


if __name__ == "__main__":
    f = TO_WINTER / "路灯.npy"
    f.unlink(missing_ok=True)
    print([(q["at"], q["a"].shape) for q in Lamps(WORK).it])
