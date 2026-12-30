"""原片的海面上有枫叶飞过。春天借这片海，得先知道每一帧叶子在哪。

认三样：橙的、红的叶子；侧过来以后剩的灰影、黑影和叶柄（比这个点平时暗，又比平时偏暖；水纹变深是偏蓝的）；中间认不出来的几帧，照前后的路连上。
连叶柄、虚影一起往外放宽一圈，叶子越大放得越宽。宽了没关系：sea.py 会拿每个点自己前后最近的干净时刻补。

用法：python -m film.spring.find_leaves      写 assets/spring/sea_leaves.npz（一行一帧，一位是 4 像素见方的一格），约一分钟
"""

import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2, numpy as np
from film.spring.sea import Sea, Y0, Y1, N, W, LEFT, TAIL, CELL, SWAY, el, F, G
from film.common.files import ASSETS, WORK

OUT = ASSETS / "spring/sea_leaves.npz"
H = Y1 - Y0
# 上面的办法漏掉的几片，直接点名：(原片第几帧, x, y) 飞到 (第几帧, x, y)，盖多大。再有漏的往这里加一行，别去放宽颜色，放宽会把晃着的枝叶也盖住
MISS = [
    ((248, 2200, 779), (267, 1948, 787), 46), ((221, 2115, 1124), (226, 2045, 1112), 34),
    ((116, 2882, 1270), (124, 2770, 1284), 36)
]
# 还有一片正好飞过右上挂着的枫叶旁边，前后都找不到干净的时刻，这三帧把借来的水盖满。x 2345 以左别盖：那里借的是杉树那块，会把枝条印到水面上
FULL = ((185, 2392, 982), (187, 2366, 982), 36, 2345)


def zone(S):
    """用得着的海：sea.py 盖上去的范围，加上补右上角时借的来源，再加左边借水的来源。"""
    B = cv2.imdecode(np.fromfile(ASSETS / "spring/scene_empty.png", np.uint8), 1)
    s = Sea(S, B, 75)
    m = (s.m[..., 0] > 0.03).astype(np.uint8)
    m[LEFT] |= cv2.dilate(s.src[LEFT], el(3))
    h = (s.h[..., 0] > 0.02).astype(np.uint8) * m
    src = np.zeros_like(m)
    for d in (420, 300, 530):
        src |= np.roll(h, -d, 1)
    return cv2.dilate(m * (s.h[..., 0] < 0.6) | src * m, el(2)).astype(np.uint8)


def usual(a):
    """每个点平时有多亮、多暖（不算闪光的时候），还有多少帧是橙的。"""
    S, ts = a
    cv2.setNumThreads(1)
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    n = np.zeros((H, W), np.int32)
    l, w, hot = n.copy(), n.copy(), n.copy()
    for t in ts:
        v = np.array(o[t][Y0:Y1]).astype(np.int16)
        L = v.sum(2) // 3
        d = v[..., 2] - v[..., 0]
        ok = L < 190
        n += ok
        l += L * ok
        w += d * ok
        hot += (d > 26) & (v[..., 0] < 178)
    return n, l, w, hot


def seed(v, L0, W0, z):
    """这一帧里是叶子的点。z 是用得着的海里、不是一直橙着的地方。"""
    v = cv2.GaussianBlur(v, (0, 0), 0.8).astype(np.int16)
    b, g, r = v[..., 0], v[..., 1], v[..., 2]
    L = v.sum(2) // 3
    spot = cv2.dilate((L > 196).astype(np.uint8), el(4))
    hot = ((r - b > 26) & (b < 178)) | ((r - g > 34) & (r > 190))
    dim = (L < L0 - 9) & (r - b > W0 + 9) & (spot == 0)
    op = lambda q: cv2.morphologyEx(q.astype(np.uint8) * z, cv2.MORPH_OPEN, el(1))
    return op(hot), op(dim)


def often(a):
    """每个点有多少帧被认成叶子。同一处十帧里有一帧以上都在的，是粉色的光点、光点的黑边、晃着的枝叶，不是飞过的叶子。"""
    S, ts, L0, W0, z = a
    cv2.setNumThreads(1)
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    return sum(np.maximum(*seed(np.array(o[t][Y0:Y1]), L0, W0, z)).astype(np.int16) for t in ts)


def look(a):
    """每一帧认出来的一块一块：(帧, 中心 x, 中心 y, 有多大, 有没有橙的红的, 形状的左上角, 形状, 橙的有几格)。形状按格子存。"""
    S, ts, L0, W0, z = a
    cv2.setNumThreads(1)
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    out = []
    for t in ts:
        hot, dim = seed(np.array(o[t][Y0:Y1]), L0, W0, z)
        m = hot | dim
        n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(5)))
        for i in range(1, n):
            x, y, w, h, k = st[i]
            x0, y0, x1, y1 = x // CELL, y // CELL, (x + w - 1) // CELL + 1, (y + h - 1) // CELL + 1
            q = np.s_[y0 * CELL : y1 * CELL, x0 * CELL : x1 * CELL]
            g = ((lb[q] == i) & (m[q] > 0)).astype(np.uint8)
            if g.sum() >= 7:
                out.append(
                    (
                        t,
                        x + w / 2,
                        y + h / 2,
                        float(max(w, h)),
                        int((g & hot[q]).sum()) >= 5,
                        x0,
                        y0,
                        cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                        | (g.reshape(y1 - y0, CELL, x1 - x0, CELL).max((1, 3))),
                        int((g & hot[q]).sum()) // CELL**2,
                    )
                )
    return out


def paths(r):
    """把一块一块连成一条一条路，只留飞着的。叶子一直往前飞；光点的黑边、晃着的枝叶待在原地，不算。
    断了几帧又接上的（正好侧过来，只剩一点影子），中间照前后的路补；两头各多补两帧。放宽多少，看这片叶子前后几帧里最大有多大。一大块橙的不管连没连上，都算。"""
    at = [[] for _ in range(N)]
    [at[b[0]].append(b) for b in r]
    P = lambda b: np.array(b[1:3])
    far = lambda a, b: float(np.hypot(*(P(a) - P(b))))
    nxt, prv = {}, {}
    dt = lambda a, b: (b[0] - a[0] + N // 2) % N - N // 2

    def go(b, way, d):
        k = [b]
        while len(k) <= d and id(k[-1]) in way:
            k.append(way[id(k[-1])])
        return k

    def speed(b, way, d=3):
        k = go(b, way, d)[-1]
        return (P(b) - P(k)) / dt(k, b) if k is not b else None  # 往回看几帧（或往后看），每帧挪多少

    def miss(p, q):  # 照前几帧的走法，差多少才到那里
        g = dt(p, q)
        v, w = speed(p, prv), speed(q, nxt)
        e = [float(np.hypot(*(P(p) + k * g - P(q)))) for k in (v, w) if k is not None]
        return min(e) if e else far(p, q) * 0.6

    for g in range(1, 10):  # 先连挨着的，再连断开的
        for t in range(N):
            a = [b for b in at[t] if id(b) not in nxt]
            c = [b for b in at[(t + g) % N] if id(b) not in prv]
            wide = lambda p, q: 0.4 * max(p[3], q[3])
            for _, i, j in sorted(
                (miss(p, q), i, j)
                for i, p in enumerate(a)
                for j, q in enumerate(c)
                if far(p, q) <= (70 + wide(p, q)) * g
                and miss(p, q) <= (45 + wide(p, q) if g == 1 else 18 + 9 * g)
                and (g == 1 or p[4] or q[4])
            ):
                if id(a[i]) not in nxt and id(c[j]) not in prv:
                    nxt[id(a[i])] = c[j]
                    prv[id(c[j])] = a[i]
    out = [[] for _ in range(N)]
    put = lambda t, p, b, wide: out[t % N].append(
        (int(round(b[5] + (p[0] - b[1]) / CELL)), int(round(b[6] + (p[1] - b[2]) / CELL)), b[7], wide)
    )
    good = []
    gaps = lone = 0
    for b in r:
        if id(b) in prv:
            continue
        k = go(b, nxt, N)
        p = np.array([P(c) for c in k])
        n = len(k)
        net = far(k[0], k[-1])
        long = max(sum(dt(a, c) for a, c in zip(k, k[1:])), 1)
        way = net / max(np.hypot(*np.diff(p, axis=0).T).sum() if n > 1 else 1, 1)
        hot = sum(c[4] for c in k)
        big = max(c[7].sum() * c[4] for c in k)
        m = p.mean(0)
        hang = SWAY[0] < m[0] < 2890 and m[1] < SWAY[3] - Y0
        fly = hot > 0 and n >= 4 and net >= 45 and way >= 0.7 and not (hang and net / long < 9)
        size = lambda c: max(q[3] for q in go(c, nxt, 6) + go(c, prv, 6))
        if not fly and not (big >= 40 and not hang and (n <= 3 or net / long >= 4)):
            for c in k:
                if c[8] >= 18 and not hang:
                    put(c[0], P(c), c, 22 + 0.45 * size(c))
                    lone += 1
            continue
        good.append((n, net, p))
        for c in k:
            put(c[0], P(c), c, 22 + 0.45 * size(c))
            if id(c) in nxt:
                e = nxt[id(c)]
                g = dt(c, e)
                gaps += g > 1
                for u in range(1, g):
                    put(
                        c[0] + u,
                        P(c) * (1 - u / g) + P(e) * u / g,
                        c if u < g / 2 else e,
                        32 + 0.45 * max(size(c), size(e)),
                    )
        for c, way, d in ((k[-1], prv, 1), (k[0], nxt, -1)):
            v = speed(c, way)
            if v is not None:
                [put(c[0] + d * u, P(c) + v * d * u, c, 26 + 0.45 * size(c)) for u in (1, 2)]
    print(
        "认出",
        len(r),
        "块；飞着的",
        len(good),
        "片，共",
        sum(k[0] for k in good),
        "块，零散的大块",
        lone,
        "；连上断档",
        gaps,
        "处",
    )
    return out


def hung(a):
    """右上挂着的那几片：这一帧在哪，连周围一圈橙色的光晕。"""
    S, t = a
    x0, y0, x1, y1 = SWAY
    v = np.array(np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")[t][y0:y1, x0:x1]).astype(np.int16)
    m = cv2.morphologyEx(((v[..., 2] - v[..., 0] > 26) & (v[..., 0] < 178)).astype(np.uint8), cv2.MORPH_OPEN, el(3))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(lb, [i for i in range(1, n) if st[i, 4] > 500])
    return cv2.resize(
        cv2.dilate(m.astype(np.uint8), el(32)), ((x1 - x0) // CELL, (y1 - y0) // CELL), interpolation=cv2.INTER_AREA
    )


def paint(a):
    """第 t 帧叶子盖住的格子。"""
    q, z = a
    h, w = z.shape
    m = np.zeros((h, w), np.uint8)
    for x, y, g, r in q:
        e = int(np.ceil(r / CELL)) + 1
        k = np.pad(1 - g, e, constant_values=1)
        d = (cv2.distanceTransform(k, cv2.DIST_L2, 5) <= r / CELL).astype(np.uint8)
        y0, x0 = y - e, x - e
        a0, b0, a1, b1 = max(y0, 0), max(x0, 0), min(y0 + d.shape[0], h), min(x0 + d.shape[1], w)
        if a1 > a0 and b1 > b0:
            m[a0:a1, b0:b1] |= d[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0]
    return m * z


if __name__ == "__main__":
    S = WORK
    t0 = time.time()
    own = (cv2.imdecode(np.fromfile(ASSETS / "spring/sea_left.png", np.uint8), 0)[LEFT] >> 5) & 1
    with ProcessPoolExecutor(8) as ex:
        n, l, w, hot = [sum(k) for k in zip(*ex.map(usual, [(S, range(a, N, 32)) for a in range(0, 32, 4)]))]
        z = zone(S)
        use = z * (hot < N / 4 * 0.2).astype(np.uint8)
        use[LEFT] &= cv2.erode(own, el(2))
        L0, W0 = [(k / np.maximum(n, 1)).astype(np.int16) for k in (l, w)]  # 左边只认水面上的，秋天的树在晃
        use *= (
            sum(ex.map(often, [(S, range(a, N, 32), L0, W0, use) for a in range(0, 32, 4)])) < N / 4 * 0.1
        ).astype(np.uint8)
        q = paths(sum(ex.map(look, [(S, range(a, a + 21), L0, W0, use) for a in range(0, N, 21)]), []))
        for (t0, x0, y0), (t1, x1, y1), r in MISS:
            [
                q[t].append(
                    (
                        int((x0 + (x1 - x0) * (t - t0) / (t1 - t0)) / CELL),
                        int((y0 + (y1 - y0) * (t - t0) / (t1 - t0) - Y0) / CELL),
                        np.ones((1, 1), np.uint8),
                        r,
                    )
                )
                for t in range(t0, t1 + 1)
            ]
        h = np.array(list(ex.map(hung, [(S, t) for t in range(N)], chunksize=20)))
        c = cv2.dilate((z.reshape(H // CELL, CELL, W // CELL, CELL).max((1, 3))).astype(np.uint8), el(3))
        m = np.array(list(ex.map(paint, [(k, c) for k in q], chunksize=20)))
    m[N - TAIL :] |= m[0]
    h[N - TAIL :] |= h[0]  # 最后 20 帧慢慢变回第 0 帧，第 0 帧的叶子也会跟着出现
    k = 10
    ring = lambda f, v, r: f([np.roll(v, d, 0) for d in range(-r, r + 1)], 0)
    h = ring(np.mean, ring(np.max, h, k).astype(F), k)
    h = np.array([G(v, 1.5) for v in h])
    h[h < 0.02] = 0  # 来去都用二十帧慢慢换，不一闪一闪
    (t0, x0, y0), (t1, x1, y1), r, left = FULL
    gy, gx = np.mgrid[: h.shape[1], : h.shape[2]]
    ok = np.clip((gx * CELL + SWAY[0] - left) / 8, 0, 1)
    for t in range(t0, t1 + 1):
        u = (t - t0) / (t1 - t0)
        e = np.clip(
            (
                r / CELL
                + 3
                - np.hypot(gx - (x0 + (x1 - x0) * u - SWAY[0]) / CELL, gy - (y0 + (y1 - y0) * u - SWAY[1]) / CELL)
            )
            / 6,
            0,
            1,
        )
        h[t] = np.maximum(h[t], e * e * (3 - 2 * e) * ok)
    out = OUT
    np.savez_compressed(out, 叶=np.packbits(m.reshape(N, -1), 1), 挂=np.rint(h * 255).astype(np.uint8))
    run = np.zeros(c.shape, int)
    worst = run.copy()
    for k in np.concatenate([m, m]):
        run = (run + 1) * k
        worst = np.maximum(worst, run)
    print(
        "平均盖住海面",
        round(100 * m.sum() / N / c.sum(), 1),
        "%；一个点最久连着盖",
        int(worst.max()),
        "帧，超过 40 帧的格子",
        int((worst > 40).sum()),
        "；",
        round(out.stat().st_size / 2**10),
        "KB；",
        round(time.time() - t0),
        "秒",
    )
