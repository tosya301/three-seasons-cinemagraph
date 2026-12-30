"""不动的背景（栏杆、木桩、房子、山坡）。

每一帧里没被人物挡住的像素取中位数，拼成一张干净的底；一直被挡着的窄边顺着周围的线条补。

用法：python -m film.autumn.plate      写 work/autumn/底图.npz（底、有）
"""

import cv2, numpy as np
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from film.autumn import scene as Q
from film.common.files import AUTUMN

S = str(AUTUMN)
TS = list(range(0, 840, 7))
el = Q.el


def part(ts):
    cv2.setNumThreads(1)
    s = Q.Scene(S, 2)
    s.st = None
    I = np.empty((len(ts), Q.H2, Q.W2, 3), np.uint8)
    M = np.empty((len(ts), Q.H2, Q.W2), bool)
    for i, t in enumerate(ts):
        f = np.ascontiguousarray(s.src[t][Q.RY0 * 2 : Q.RY1 * 2, Q.RX0 * 2 : Q.RX1 * 2])
        fl = s.M.fields(t)
        inv = {n: Q.invert(v) for n, v in fl.items()}
        _, _, h = s.clean(t, f, inv)
        I[i] = f
        M[i] = cv2.dilate(h.astype(np.uint8), el(2)) > 0
    return I, M


def rail(base, has):
    """白栏杆和深色横木：从左边一直露着的一段量出斜率，原样接长到裙子底下。"""
    o = np.load(Path(S) / "原片.npy", mmap_mode="r")
    m = np.median(
        np.stack([o[t][Q.RY0 * 2 + 980 : Q.RY1 * 2, Q.RX0 * 2 + 200 : Q.RX0 * 2 + 400] for t in range(0, 840, 12)]), 0
    ).astype(np.float32)
    g = m.mean(2)
    ys = []
    for i in range(0, 200, 4):  # 每一列里白栏杆的中心
        c = g[:110, i]
        w = np.clip(c - 170, 0, None)
        ys.append((w * np.arange(len(c))).sum() / max(w.sum(), 1e-3))
    k, b = np.polyfit(np.arange(0, 200, 4) + 200.0, np.array(ys) + 980.0, 1)
    xx = np.arange(340, 600)
    yc = k * xx + b
    H = Q.H2
    prof = np.median(
        np.stack(
            [
                np.stack(
                    [
                        np.interp(np.arange(-14, 62) + k * x + b - 980, np.arange(m.shape[0]), m[:, x - 200, c])
                        for c in range(3)
                    ],
                    1,
                )
                for x in range(250, 396)
            ]
        ),
        0,
    )
    base = base.copy()
    has = has.copy()
    for x, y in zip(xx, yc):
        u = np.arange(int(np.ceil(y - 9)), min(H, int(y + 44)))
        base[u, x] = np.stack([np.interp(u - y, np.arange(-14, 62), prof[:, c]) for c in range(3)], 1)
        has[u, x] = 1
    # 横木下面那道浅色边和它底下的黑线，斜率和栏杆不一样，各量各的，再接长到裙子底下
    raw = np.zeros((H, Q.W2, 3), np.float32)
    raw[1070:1140, 320:450] = np.median(
        np.stack(
            [o[t][Q.RY0 * 2 + 1070 : Q.RY0 * 2 + 1140, Q.RX0 * 2 + 320 : Q.RX0 * 2 + 450] for t in range(0, 840, 8)]
        ),
        0,
    )
    fu, fd = np.float64([0.0867, 1068.3]), np.float64([0.0950, 1080.75])  # 两条线的位置是在原片放大图上量的
    s = np.linspace(-1.2, 1.7, 150)
    ref = np.median(
        np.stack(
            [
                np.stack(
                    [
                        np.interp(
                            np.polyval(fu, x) + s * (np.polyval(fd, x) - np.polyval(fu, x)),
                            np.arange(H),
                            raw[:, x, c],
                        )
                        for c in range(3)
                    ],
                    1,
                )
                for x in range(396, 430, 2)
            ]
        ),
        0,
    )
    for x in range(330, 560):
        a, d = np.polyval(fu, x), np.polyval(fd, x)
        u = np.arange(int(np.ceil(a - 0.3 * (d - a))), min(H, int(a + 1.3 * (d - a))))
        v = np.stack([np.interp((u - a) / (d - a), s, ref[:, c]) for c in range(3)], 1)
        k2 = np.clip((x - 424) / 8, 0, 1)
        v = v * k2 + raw[u, x] * (1 - k2)
        w = np.where(has[u, x] > 0, np.clip((1.3 - (u - a) / (d - a)) / 0.12, 0, 1), 1.0)[:, None]
        base[u, x] = base[u, x] * (1 - w) + v * w
        has[u, x] = 1
    yy, xx = np.mgrid[0:H, 0 : Q.W2]
    hz = (xx >= 424) & (xx < 476) & (yy >= 1112) & (has == 0)
    kn = (has > 0).astype(np.float32)
    fb = (
        sum(c * cv2.GaussianBlur(base * kn[..., None], (0, 0), g) for g, c in ((3, 1), (14, 1e-3)))
        / np.maximum(sum(c * cv2.GaussianBlur(kn, (0, 0), g) for g, c in ((3, 1), (14, 1e-3))), 1e-7)[..., None]
    )
    base = np.where(hz[..., None], fb, base)
    has[hz] = 1  # 横木底下零星没量到的小点
    print(
        "栏杆斜率",
        round(float(k), 4),
        "偏差",
        round(float(np.abs(np.array(ys) + 980 - (k * (np.arange(0, 200, 4) + 200) + b)).max()), 2),
    )
    return base, has


def beside(base, has):
    """右肩旁边的橙枝和屋檐：旧丝带最靠左的那几十帧（664–704）里全露出来了，直接取那一段的中位数；还差的窄边从旁边接过去。"""
    o = np.load(Path(S) / "原片.npy", mmap_mode="r")
    x0, y0, x1, y1 = 915, 345, 1045, 475
    m = np.median(
        np.stack(
            [o[t][Q.RY0 * 2 + y0 : Q.RY0 * 2 + y1, Q.RX0 * 2 + x0 : Q.RX0 * 2 + x1] for t in range(664, 706, 3)]
        ),
        0,
    ).astype(np.float32)

    def poly(q):
        k = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(k, [np.int32(np.float32(q) - [x0, y0])], 1)
        return k > 0

    see = poly(
        [(956, 356), (949, 368), (943, 379), (937, 392), (941, 404), (945, 413), (981, 413), (986, 420), (992, 426), (995, 433), (1001, 446), (1000, 452), (1009, 467), (1044, 467), (1044, 406), (1000, 406), (1000, 356)]
    )
    want = poly(
        [(946, 352), (928, 378), (924, 392), (926, 418), (938, 430), (986, 430), (994, 446), (998, 470), (1044, 470), (1044, 406), (1000, 406), (1000, 352)]
    )
    iy, ix = nd.distance_transform_edt(~see, return_indices=True)[1]
    f = np.where(see[..., None], m, cv2.GaussianBlur(m[iy, ix], (0, 0), 2))
    w = np.clip(cv2.distanceTransform((want | see).astype(np.uint8), cv2.DIST_L2, 5) / 4, 0, 1)[..., None]
    base, has = base.copy(), has.copy()
    b, h = base[y0:y1, x0:x1], has[y0:y1, x0:x1]
    w = np.where((h == 0)[..., None] & (w > 0), 1, w)
    b[:] = b * (1 - w) + f * w
    h[see] = 1
    h[want & ~see] = 2
    return base, has


def corner(base, has):
    """左边房子的窗角：150–261 帧里头发被吹开，每个像素都露过脸，取那几帧的中位数。"""
    o = np.load(Path(S) / "原片.npy", mmap_mode="r")
    x0, y0, x1, y1 = 300, 560, 384, 650
    I = np.stack(
        [o[t][Q.RY0 * 2 + y0 : Q.RY0 * 2 + y1, Q.RX0 * 2 + x0 : Q.RX0 * 2 + x1] for t in range(150, 262)]
    ).astype(np.float32)
    for i in I:
        bad = ((i[..., 2] - i[..., 0] > -14) | (i.max(2) < 88)).astype(np.uint8)
        i[
            cv2.dilate(cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((5, 5), np.uint8))
            > 0
        ] = np.nan
    m = np.nanmedian(I, 0)
    w = np.zeros((y1 - y0, x1 - x0), np.float32)
    w[1:-1, 1:-1] = 1
    w = np.clip(cv2.distanceTransform(w.astype(np.uint8), cv2.DIST_L2, 5) / 8, 0, 1)[..., None]
    base, has = base.copy(), has.copy()
    b = base[y0:y1, x0:x1]
    b[:] = b * (1 - w) + m * w
    has[y0:y1, x0:x1][w[..., 0] > 0] = 1
    return base, has


def rail_right(base, has):
    """右边的白栏杆：没被人挡住的一段直接取中位数，被裙边挡住的左头顺着上下两条线接过去。线的位置是在原片上量的。"""
    o = np.load(Path(S) / "原片.npy", mmap_mode="r")
    x0, x1, y0, y1 = 948, 1066, 1090, 1126
    m = np.median(
        np.stack([o[t][Q.RY0 * 2 + y0 : Q.RY0 * 2 + y1, Q.RX0 * 2 + x0 : Q.RX0 * 2 + x1] for t in range(0, 840, 8)]),
        0,
    ).astype(np.float32)
    up = lambda x: 1096.7 + 0.0755 * (x - 955)
    lo = lambda x: 1113.5 + 0.0556 * (x - 1016)
    base, has = base.copy(), has.copy()
    r = np.arange(y0, y1)
    s = np.linspace(-0.3, 2.0, 140)
    ref = np.median(
        np.stack(
            [
                np.stack([np.interp(up(x) + s * (lo(x) - up(x)), r, m[:, x - x0, c]) for c in range(3)], 1)
                for x in range(993, 1009, 2)
            ]
        ),
        0,
    )
    for x in range(x0, x1):
        k = np.clip((x - 986) / 8, 0, 1)
        q = (r - up(x)) / (lo(x) - up(x))
        v = np.stack([np.interp(q, s, ref[:, c]) for c in range(3)], 1) * (1 - k) + m[:, x - x0] * k
        on = (r > up(x) - 1.6) & (r < lo(x) + 9)
        w = np.clip((lo(x) + 9 - r) / 5, 0, 1)[:, None]
        w = np.where((has[y0:y1, x] == 0)[:, None], 1, w)
        base[r[on], x] = (base[y0:y1, x] * (1 - w) + v * w)[on]
        has[r[on], x] = 1
    return base, has


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        r = list(ex.map(part, [TS[i::10] for i in range(10)]))
    I = np.concatenate([a for a, _ in r])
    M = np.concatenate([b for _, b in r])
    ever = M.any(0)
    near = cv2.dilate(ever.astype(np.uint8), el(26)) > 0
    y, x = np.where(near)
    v = I[:, y, x]
    m = M[:, y, x]
    n = (~m).sum(0)
    at = lambda q, f: np.take_along_axis(
        np.sort(q, 0), np.minimum((n * f).astype(int), len(q) - 1).reshape((1, -1) + (1,) * (q.ndim - 2)), 0
    )[0]  # 被挡住的当 255 排到最后，再按有效个数取中位数
    v = np.where(m[..., None], 255, v)
    med = at(v, 0.5)
    df = np.abs(v.astype(np.int16) - med).max(2).astype(np.uint8)
    df[m] = 255
    good = (n >= 6) & (at(df, 0.5) < 5) & (at(df, 0.85) < 11)
    base = np.zeros((Q.H2, Q.W2, 3), np.float32)
    ok = np.zeros((Q.H2, Q.W2), np.uint8)
    base[y, x] = med
    ok[y, x] = good
    ok = cv2.morphologyEx(ok, cv2.MORPH_OPEN, el(2))
    # 一直被挡住的窄边：贴着静止像素的，顺着线条补 14 像素
    lack = n < 6
    L = np.zeros_like(ok)
    L[y, x] = lack
    dn = cv2.distanceTransform((ok == 0).astype(np.uint8), cv2.DIST_L2, 5)
    mov = np.zeros_like(ok)
    mov[y, x] = (~good) & ~lack
    dm = cv2.distanceTransform((mov == 0).astype(np.uint8), cv2.DIST_L2, 5)
    rim = (L > 0) & (dn < 16) & (dn < dm)
    iy, ix = nd.distance_transform_edt(ok == 0, return_indices=True)[1]
    fill = cv2.GaussianBlur(base[iy, ix], (0, 0), 1.0)
    base = np.where(rim[..., None], fill, base)
    # 和头发底下补好的那块背景合成一份：量得到的优先，边上渐变过去
    o = np.load(Path(S) / "旧人物.npz")
    x0, y0 = (400 - Q.RX0) * 2, (Q.RY0 - 480) * 2
    hh = min(Q.H2, 1284 - y0)
    j = np.zeros_like(base)
    jw = np.zeros((Q.H2, Q.W2), bool)
    j[:hh, x0 : x0 + 1208] = o["景"][y0 : y0 + hh]
    jw[:hh, x0 : x0 + 1208] = o["景有"][y0 : y0 + hh] > 0
    w = np.clip(cv2.distanceTransform(ok, cv2.DIST_L2, 5) / 7, 0, 1)[..., None]
    w[~jw] = 1
    base = np.where(((ok > 0) | rim | jw)[..., None], base * w + j * (1 - w), base)
    has = np.where(ok > 0, 1, np.where(rim | jw, 2, 0)).astype(np.uint8)
    # 靠近外套的地方残留着旧衣服和旧发梢的颜色：那一带只有海水和山坡，偏红的都不是背景
    yy, xx = np.mgrid[0 : Q.H2, 0 : Q.W2]
    z = (
        ((xx > 430) & (xx < 720) & (yy > 560) & (yy < 780)) | ((xx > 560) & (xx < 720) & (yy > 440) & (yy < 780))
    ) & (has > 0)
    rr = np.clip(base[..., 2], 0, 255).astype(np.uint8)
    bad = (
        cv2.dilate(
            (z & ((rr > 98) | ((rr.astype(int) - cv2.medianBlur(rr, 71) > 9) & (yy > 600) & (xx < 600)))).astype(
                np.uint8
            ),
            el(5),
        )
        > 0
    )
    good = ((has > 0) & ~bad).astype(np.float32)
    f = np.zeros_like(base)
    d = np.zeros((Q.H2, Q.W2), np.float32)
    for sg, k in ((4, 1), (12, 0.02), (40, 3e-4)):
        f += k * cv2.GaussianBlur(base * good[..., None], (0, 0), sg)
        d += k * cv2.GaussianBlur(good, (0, 0), sg)
    base = np.where((bad & z)[..., None], f / np.maximum(d, 1e-7)[..., None], base)
    sm = np.zeros((Q.H2, Q.W2), np.uint8)
    cv2.ellipse(sm, (1100, 713), (12, 32), 0, 0, 360, 1, -1)
    cv2.ellipse(sm, (482, 526), (20, 14), 0, 0, 360, 1, -1)
    cv2.line(sm, (1078, 632), (1094, 664), 1, 9)
    g = 1 - sm.astype(np.float32)
    sel = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 2)[..., None]
    base = (
        base * (1 - sel)
        + cv2.GaussianBlur(base * g[..., None], (0, 0), 9)
        / np.maximum(cv2.GaussianBlur(g, (0, 0), 9), 1e-4)[..., None]
        * sel
    )  # 旧发丝留下的两小块影子
    base, has = rail_right(*corner(*beside(*rail(base, has))))
    np.savez(Path(S) / "底图.npz", 底=np.clip(base, 0, 255).astype(np.uint8), 有=has)
    print("静止", int(ok.sum()), "补边", int(rim.sum()))
