"""春天清晨会闪的海面：用原片自己的海（闪光的位置和春天的底图一样），逐像素换成清晨的颜色，一明一灭的节奏不变。

原片里挡在海前面的枫叶不要：挂着不走的那几片，用同一行往左 DX 像素的海补；起风时甩到上面那片亮光里的，用同一处 AWAY 帧以后的海补；飞过去的，连叶柄和虚影一大圈都不要，每个点用它自己前后最近的干净时刻补。每一帧叶子在哪，存在 assets/spring/sea_leaves.npz（find_leaves.py 做的）。
太阳底下那一大片白光（右上）照春天的底图，不换；白光里那些细缝一小块一小块地淡出淡入，底下几道横的亮光一道一道明灭，看着就在闪。
路灯和灯杆在海前面，不动。

用法：Sea(work 目录, 春天的空背景).draw(画面, t)      只改海面
"""

from pathlib import Path

import cv2, numpy as np
from film.common.files import ASSETS, SPRING

F = np.float32
W = 2880
Y0, Y1 = 740, 1840
N, TAIL = 840, 20
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
CUTS, SPAN = (
    (179, 249, 359, 499, 539, 719, 749), 14
)  # 秋天原片是 180 帧一段接起来的，这几帧和下一帧之间，线条会一起挪一点点；249、499、749 是它自己压缩的关键帧，整片水会极轻地闪一下


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


DX, DX2, DX3 = 420, 300, 530
HANG = [
    [(2440, 930), (2520, 880), (2600, 850), (2740, 850), (2890, 900), (2890, 1150), (2640, 1160), (2500, 1130), (2415, 1080), (2415, 965)]
]  # 右上挂着的几片枫叶，连晃动的范围和左边那圈橙色的光晕
NEAR = (1 - sm(2480, 2560, np.arange(W, dtype=F)))[None, :, None].astype(F)
FAR = sm(2740, 2810, np.arange(W, dtype=F))[None, :, None].astype(F)
borrow = lambda v: (
    np.roll(v, DX, 1) * (1 - NEAR - FAR) + np.roll(v, DX2, 1) * NEAR + np.roll(v, DX3, 1) * FAR
)  # 左边从近一点的地方借，躲开杉树的树尖；最右边从远一点的地方借，躲开光晕


def coef(A, B, w, s=40, eps=50.0):
    """每个颜色通道局部线性 B = k·A + c，只看 w 里的像素；返回 k、c 两张图。"""
    h_, w_ = w.shape
    q = 0.25
    dn = lambda v: cv2.resize(v, (w_ // 4, h_ // 4), interpolation=cv2.INTER_AREA)
    up = lambda v: cv2.resize(v.astype(F), (w_, h_), interpolation=cv2.INTER_CUBIC)
    Q = dn(w)
    r = s * q
    f = lambda v: G(v, r) + 2e-3 * G(v, r * 3) + 1e-6 * G(v, r * 9)
    n = f(Q) + 1e-9
    K, C = [], []
    for i in range(3):
        a, b = dn(A[..., i] * w) / np.maximum(Q, 1e-3), dn(B[..., i] * w) / np.maximum(Q, 1e-3)
        ma, mb = f(a * Q) / n, f(b * Q) / n
        va, cv = f(a * a * Q) / n - ma * ma, f(a * b * Q) / n - ma * mb
        k = np.clip((cv + 0.8 * eps) / (va + eps), 0.3, 1.5)
        K.append(up(k))
        C.append(up(mb - k * ma))
    return np.dstack(K), np.dstack(C)


SUN = [
    (2350, 790), (2420, 784), (2890, 772), (2890, 952), (2700, 938), (2400, 934), (2350, 930)
]  # 太阳照着的那片白光
GLOW = (2430, 2600)  # 这片白光左边从哪里开始换成底图、到哪里全换：中间是会闪的光点，越往右越亮
POLES = [(2574, 1470, 2650, 1840), (590, 740, 716, 1010)]  # 挡在海前面的灯：左上角到右下角
SHORE = [
    (0, 740, 700, 1010), (620, 770, 1560, 1010), (2160, 1380, 2500, 1650)
]  # 岸上的花和树伸到海面前的几处；这里凡是底图上不是海的，照底图
SOFT = [
    [(1955, 1022), (1880, 1158), (1788, 1128)], [(2140, 1330), (2178, 1427), (2240, 1490), (2335, 1506)],
    [(1650, 955), (1713, 1038)]
]  # 海面范围的边有三段是直线（树旁边），水纹到这里慢慢淡出，不然像被刀切断
TIPS = [
    (1676, 990), (1745, 984), (1806, 1018), (1850, 1070), (1850, 1142), (1690, 1142)
]  # 黄绿树右边伸到海上的那几根枝尖：照底图，不然秋天晃着的枝尖叠上来，变成两根


def shore(B, m):
    """m 里多圈进来的花、树、深色的线。只算连着边界的，水面上单独的闪光不算。"""
    p = G(B, 1.0)
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    sea = ((b - r > -4) & (p.max(2) > 118)) | ((p.min(2) > 200) & (r - g < 20))
    box = np.zeros_like(m)
    for x0, y0, x1, y1 in SHORE:
        box[y0 - Y0 : y1 - Y0, x0:x1] = 1
    bad = cv2.morphologyEx(((~sea) & (m > 0) & (box > 0)).astype(np.uint8), cv2.MORPH_CLOSE, el(2)) * m
    edge = cv2.dilate(1 - m, el(3))
    n, lb = cv2.connectedComponents(bad)
    hit = np.unique(lb[(edge > 0) & (bad > 0)])
    return np.isin(lb, hit[hit > 0]).astype(np.uint8)


def main(m):
    """只留开阔的水面。树缝里露出来的一小块一小块海照底图，不动：秋天的树在晃，树干的边会在春天不动的树缝里晃来晃去，像玻璃上的反光。"""
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.erode(m, el(4)))
    o = cv2.dilate((lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8), el(6)) * m
    n, lb, st, _ = cv2.connectedComponentsWithStats(m * (1 - o))
    for i in range(1, n):
        if st[i, 1] + Y0 < 862 and st[i, 4] > 500:
            o[lb == i] = 1  # 左上角路灯左边那一条，也是开阔的水面
    return o


X1 = 1440
LEFT, JOIN = (
    np.s_[0:320, 0:X1],
    1400,
)  # 左边那片开阔的水，灯杆两旁、樱花树后面：sea_left.py 找出来的。到 JOIN 为止；再往右用冬天那份海面范围，中间 40 像素慢慢过渡


def left(p=ASSETS / "spring/sea_left.png"):
    """露出水的、原片一直是水的、会闪的光点、其中整颗留着的；还有整支的平均。"""
    q = cv2.imdecode(np.fromfile(str(p), np.uint8), 0)[LEFT]
    return *((q >> k) & 1 for k in (4, 5, 6, 7)), cv2.imdecode(np.fromfile(str(SPRING / "海_左均.png"), np.uint8), 1)[
        LEFT
    ].astype(F)


class Fill:
    """樱花树、灯杆旁边那一圈：秋天的树晃到这里，原片的水不能用。从旁边平着挪一段水过来，一样会动、一样有深有浅；照底图不动的话，起风时水一变深，这一圈像光晕。
    只平移，不镜像、不转：水纹要一直是横的。只从没有光点的地方借。从哪里借、哪颗光点留，全是定死的，每一帧都一样，不会一帧有一帧没有。"""

    def __init__(s, own, see, dot, whole, mean):
        h, w = own.shape
        far = lambda q: cv2.distanceTransform(q, cv2.DIST_L2, 5)
        top = own.argmax(0)
        sky = ((np.arange(h)[:, None] < top) & (top < 40)).astype(np.uint8)
        wide = cv2.copyMakeBorder(own | sky, 1, 1, 1, 60, cv2.BORDER_REPLICATE)
        gone = dot * (1 - whole)  # 海平线和右边缘不是岸，海还接着
        s.keep = np.maximum(
            sm(3, 20, far(wide)[1:-1, 1:-60]) * sm(5, 16, far(1 - gone)), G(cv2.dilate(whole, el(3)).astype(F), 1.0)
        ).astype(F)
        good = own * (1 - cv2.dilate(dot, el(5)))
        src = [(sm(3, 20, far(np.pad(q, 1))[1:-1, 1:-1]) * good).astype(F) for q in (good | sky, good)]
        low = s.wash(mean, good.astype(F), 22)
        need = cv2.dilate(see, el(3)) * (1 - s.keep)
        left, s.part, s.off = np.ones_like(need), [], np.zeros_like(mean)
        for x, y in s.pick(src, need):
            k = left * s.shift(src[y < 0], x, y)
            left = left - k
            s.part.append((x, y, k))
            s.off += k[..., None] * (low - s.shift(low, x, y))  # 越靠海平线水色越深，挪过来要补上这一点差
        s.cover = np.maximum(1 - left, s.keep)
        n = np.maximum(1 - left, 1e-3)
        s.off *= ((1 - s.keep) / n)[..., None]
        part, s.part = s.part, []
        for x, y, k in part:
            k = k / n * (1 - s.keep) * (need > 0)
            r, c = np.where(k > 1e-3)
            if len(r):
                z = np.s_[r.min() : r.max() + 1, c.min() : c.max() + 1]
                s.part.append(
                    (
                        z,
                        np.s_[z[0].start + y : z[0].stop + y, z[1].start + x : z[1].stop + x],
                        k[z][..., None].astype(F),
                    )
                )
        s.keep = s.keep[..., None]

    def pick(s, src, need, most=20):
        """从哪里借：左右、上下挪多少像素。每次挑能多补上最多地方的那一种，上下挪得少的优先，补齐为止。从上面借的时候离海平线远一点，那里有一道深色。"""
        h, w = need.shape
        f = lambda v: cv2.resize(v.astype(F), (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        a, b = [f(q) for q in src], f(need)
        out, all_ = [], b.sum()
        C = [
            (x, y, s.shift(a[y < 0], x, y) * max(1 - abs(y) * 8 / 260, 0.3))
            for x in range(-126, 127, 3)
            for y in range(-14, 15)
            if abs(x) > 5 or abs(y) > 3
        ]
        while len(out) < most and b.sum() > 0.0008 * all_:
            x, y, k = max(C, key=lambda c: float((c[2] * b).sum()))
            out.append((x * 8, y * 8))
            b = b * (1 - s.shift(a[y < 0], x, y))
        return out

    def shift(s, v, x, y):
        h, w = v.shape[:2]
        o = np.zeros_like(v)
        o[max(-y, 0) : h - max(y, 0), max(-x, 0) : w - max(x, 0)] = v[
            max(y, 0) : h - max(-y, 0), max(x, 0) : w - max(-x, 0)
        ]
        return o

    def wash(s, v, w, r):
        """只看 w 里的像素，抹成一片匀的颜色；远处够不着的，用更大的范围补。缩小了算，快。"""
        h_, w_ = w.shape
        dn = lambda q: cv2.resize(q, (w_ // 4, h_ // 4), interpolation=cv2.INTER_AREA)
        up = lambda q: cv2.resize(q, (w_, h_), interpolation=cv2.INTER_LINEAR)
        a, b = dn(v * w[..., None]), dn(w)
        g = lambda k: (G(a, k / 4), G(b, k / 4))
        (n1, d1), (n2, d2) = g(r), g(4 * r)
        return up(((n1 + 1e-3 * n2) / (d1 + 1e-3 * d2 + 1e-7)[..., None]).astype(F))

    def __call__(s, v):
        o = v * s.keep + s.off
        for z, q, k in s.part:
            o[z] += v[q] * k
        x = sm(JOIN, X1, np.arange(X1, dtype=F))[None, :, None].astype(F)
        return o * (1 - x) + v * x


CELL, REACH, SWAY, AWAY = (
    4, 24, (2280, 740, 2720, 1192), 198
)  # 叶子的范围按 4 像素一格存；一个点最多往前、往后找这么多帧；右上挂着的枫叶起风时甩到的地方；起风两回，错开这么多帧正好都没有枫叶甩过来


def leaves(p=ASSETS / "spring/sea_leaves.npz"):
    """每一帧叶子在哪。飞过的：一行一帧，一位一格。挂着的：只有 SWAY 那一块，0 到 255，前后几帧慢慢变。"""
    q = np.load(p)
    return q["叶"], q["挂"]


def cutter(m, x0, y0, x1, y1, e=70):
    """灯杆、树边上的一块：碰到它们的光点要整颗去掉。认光点时四周多看 e 像素，免得光点跨在框边上，只去掉半颗。"""
    q = np.s_[max(y0 - Y0 - e, 0) : min(y1 - Y0 + e, Y1 - Y0), max(x0 - e, 0) : min(x1 + e, W)]
    land = (m[q] == 0).astype(np.uint8)
    st = np.zeros_like(land)
    z = np.s_[y0 - Y0 - q[0].start : y1 - Y0 - q[0].start, x0 - q[1].start : x1 - q[1].start]
    st[z] = cv2.erode(land, el(1))[z]
    return q, st > 0, cv2.dilate(land, el(5))


class Sea:
    def __init__(s, S, plate, shift=0):
        s.o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
        s.shift = shift
        s.step = {}
        s.leaf, s.hang = leaves()
        z = s.z = np.s_[Y0:Y1]
        m = np.load(Path(S) / "to_winter/海.npy")[z].astype(np.uint8)
        see, own, dot, whole, mean = left()
        s.src = m.copy()
        m[LEFT][:, :JOIN] = own[:, :JOIN]
        s.src[LEFT] |= own
        s.src[:320, :JOIN] = own[:, :JOIN]
        s.near = np.where(np.arange(X1) < JOIN, cv2.dilate(own, el(2)), 1).astype(np.uint8)
        h = np.zeros_like(m)
        for p in HANG:
            cv2.fillPoly(h, [np.int32(p) - [0, Y0]], 1)
        # 借来的那块海往外 70 像素慢慢过渡，不留竖边；借的地方有树尖，那里不过渡
        far = 1 - sm(0, 70, cv2.distanceTransform(1 - h, cv2.DIST_L2, 5))
        src = G(cv2.erode((borrow(m[..., None].astype(F))[..., 0] > 0.99).astype(np.uint8), el(8)).astype(F), 4.0)
        s.h = np.maximum(far * src, G(h.astype(F), 5.0))[..., None].astype(F)
        B = plate[z].astype(F)
        A = s.raw(0)
        ok = m * (1 - cv2.dilate(h, el(9)))
        e = np.abs(G(A, 2) - G(B, 2)).max(2)
        ok = ok * (e < 60).astype(np.uint8)
        s.k, s.c = coef(A, B, cv2.erode(ok, el(2)).astype(F))
        lamp = np.zeros_like(m)
        for x0, y0, x1, y1 in POLES:
            q = np.s_[y0 - Y0 : y1 - Y0, x0:x1]
            d = (plate[y0:y1, x0:x1].max(2) < 118).astype(np.uint8)
            n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(d, cv2.MORPH_CLOSE, el(9)))
            b = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
            c, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(b, c, -1, 1, -1)
            lamp[q] = b
        still = cv2.dilate(lamp, np.ones((9, 14), np.uint8), anchor=(4, 4)) | cv2.dilate(shore(B, m), el(5))
        n, lb, st, _ = cv2.connectedComponentsWithStats(((B.min(2) > 188) * m).astype(np.uint8))
        hit = [
            i for i in np.unique(lb[(still > 0) & (lb > 0)]) if st[i, 4] < 5000
        ]  # 贴着灯杆和树的光点，整颗照底图，不切开
        m = main(cv2.erode(m, el(2)) * (1 - (still | cv2.dilate(np.isin(lb, hit).astype(np.uint8), el(4)))))
        s.fill = Fill(own, see, dot, whole, mean)
        m[LEFT][:, :JOIN] = (see * (s.fill.cover > 0.9))[:, :JOIN]
        s.cut = [cutter(m, *v) for v in ((2500, 1440, 2720, 1810), (2110, 1180, 2200, 1450))]
        sun = np.zeros_like(m)
        cv2.fillPoly(sun, [np.int32(SUN) - [0, Y0]], 1)
        sun = G(sun.astype(F), 12.0)
        s.sun = (sun * sm(*GLOW, np.arange(W, dtype=F))[None])[..., None]
        s.m = G(m.astype(F), 1.5)[..., None]
        s.m[LEFT] *= sm(46, 110, np.arange(X1, dtype=F))[None, :, None]
        r = np.random.default_rng(5)
        q = s.bx = np.s_[772 - Y0 : 964 - Y0, 2320:W]
        h_, w_ = s.sun[q].shape[:2]
        g = lambda: cv2.resize(
            r.uniform(0, 1, (h_ // 16, w_ // 34)).astype(F), (w_, h_), interpolation=cv2.INTER_CUBIC
        )
        s.ph = [(g() * 1.5, int(r.integers(9, 17))) for _ in range(2)]
        s.full = G(cv2.morphologyEx(B[q], cv2.MORPH_CLOSE, el(5)), 1.0)
        s.patch = s.full + 0.42 * (B[q] - s.full)  # 细缝调淡，不然放大看像橙色、黑色的划痕
        line = np.ones_like(m)
        [cv2.polylines(line, [np.int32(p) - [0, Y0]], False, 0, 3) for p in SOFT]
        cv2.fillPoly(line, [np.int32(TIPS) - [0, Y0]], 0)
        q = np.s_[880 - Y0 : 1580 - Y0, 1580:2410]
        tip = np.ones_like(m)
        cv2.fillPoly(tip, [np.int32(TIPS) - [0, Y0]], 0)
        s.soft = (
            q,
            sm(8, 60, cv2.distanceTransform(line, cv2.DIST_L2, 5)[q])[..., None].astype(F),
            sm(0, 14, cv2.distanceTransform(tip, cv2.DIST_L2, 5)[q])[..., None].astype(F),
        )
        q = np.s_[928 - Y0 : 1200 - Y0, 2370:W]
        v = B[q]
        n, lb, st, _ = cv2.connectedComponentsWithStats(((v.min(2) > 218) & (sun[q] < 0.4)).astype(np.uint8))
        s.dash = []  # 白光底下几道横的亮光，一道一道明灭
        for i in range(1, n):
            x, y, w, h, k = st[i]
            if 14 < k < 1500:
                x0, y0, x1, y1 = max(x - 5, 0), max(y - 5, 0), min(x + w + 5, v.shape[1]), min(y + h + 5, v.shape[0])
                a = G(cv2.dilate((lb[y0:y1, x0:x1] == i).astype(F), np.ones((3, 3))), 0.9)[..., None]
                s.dash.append(
                    (
                        np.s_[q[0].start + y0 : q[0].start + y1, q[1].start + x0 : q[1].start + x1],
                        a,
                        v[y0:y1, x0:x1].copy(),
                        r.uniform(0, 1),
                        int(r.integers(5, 11)),
                    )
                )

    def soften(s, v):
        """三段直边旁边，水纹越靠边越淡，光点还是整颗；枝尖那一圈（TIPS）里全照底图。返回这一帧海面盖多少。"""
        q, k, tip = s.soft
        d = G(cv2.dilate((v[q].min(2) > 186).astype(np.uint8), el(4)).astype(F), 1.5)[..., None] * tip
        m = s.m.copy()
        m[q] *= k + (1 - k) * d
        return m

    def whole(s, v):
        """被灯杆、树切掉一角的单个光点整颗不画，水面补平；旁边不靠岸的光点不碰。"""
        for q, st, land in s.cut:
            u = v[q]
            hi = (u.min(2) > 186).astype(np.uint8)
            n, lb, k, _ = cv2.connectedComponentsWithStats(hi)
            hit = [i for i in np.unique(lb[st & (lb > 0)]) if k[i, 4] < 950]
            if hit:
                free = 1 - np.isin(lb, np.unique(lb[land > 0])).astype(np.uint8)
                a = G(
                    (
                        cv2.dilate(np.isin(lb, hit).astype(np.uint8), el(4)) * (1 - cv2.dilate(hi * free, el(3)))
                    ).astype(F),
                    1.2,
                )[..., None]
                w = 1 - (cv2.dilate(hi, el(4)) | land).astype(F)
                f = (G(u * w[..., None], 9) + 1e-3 * G(u * w[..., None], 30)) / (G(w, 9) + 1e-3 * G(w, 30) + 1e-7)[
                    ..., None
                ]
                v[q] = u * (1 - a) + f * a
        return v

    def glint(s, v, t):
        u = 2 * np.pi * t / N
        a = np.clip(0.5 + 0.42 * sum(np.sin(2 * np.pi * p + n * u) for p, n in s.ph), 0.06, 1)[..., None]
        q = s.bx
        k = s.sun[q] * s.m[q]
        v[q] = v[q] * (1 - k) + (s.full * (1 - a) + s.patch * a) * k
        for z, a, c, p, n in s.dash:
            k = a * float(sm(0.25, 0.8, 0.5 + 0.5 * np.sin(2 * np.pi * p + n * u)))
            v[z] = v[z] * (1 - k) + c * k

    def mask(s, t):
        return np.unpackbits(s.leaf[t % N]).reshape((Y1 - Y0) // CELL, W // CELL)

    def busy(s, t):
        m = s.mask(t)
        x0, y0, x1, y1 = [k // CELL for k in SWAY]
        m[y0 - Y0 // CELL : y1 - Y0 // CELL, x0:x1] |= s.hang[t % N] > 0
        return m

    def jump(s, j):
        """原片第 j 帧到下一帧，线条一起挪了多少：减掉水纹自己动的那部分；飞着叶子的地方不算，不然会留下淡淡的影子。"""
        q = [np.array(s.o[i][Y0:Y1]).astype(F) for i in range(j - 1, j + 3)]
        leaf = cv2.morphologyEx(
            np.max([((c[..., 2] - c[..., 0] > 26) & (c[..., 0] < 178)) for c in q], 0).astype(np.uint8),
            cv2.MORPH_OPEN,
            el(1),
        ) | cv2.resize(
            np.max([s.mask(i) for i in range(j - 1, j + 3)], 0), (W, Y1 - Y0), interpolation=cv2.INTER_NEAREST
        )
        return (q[2] - q[1] - 0.5 * (q[1] - q[0] + q[3] - q[2])) * (1 - G(cv2.dilate(leaf, el(9)).astype(F), 3.0))[
            ..., None
        ]

    def bare(s, t, z=np.s_[:, :]):
        """秋天原片第 t 帧的海，只取 z 这一块，叶子还在。段和段之间差的那一点，摊到前后各 14 帧里；原片首尾不完全接得上，最后 20 帧慢慢变回第 0 帧。"""
        t %= N
        v = np.array(s.o[t][Y0:Y1][z]).astype(F)
        u = t - (N - TAIL) + 1
        for j in CUTS:
            x = t - j - 0.5
            if abs(x) < SPAN:
                if j not in s.step:
                    s.step[j] = s.jump(j)
                v += s.step[j][z] * (float(sm(-SPAN, SPAN, x)) - (x > 0))
        if u > 0:
            w = u / (TAIL + 1)
            w = w * w * (3 - 2 * w)
            v = v * (1 - w) + s.o[0][Y0:Y1][z].astype(F) * w
        return v

    def film(s, t, box=(0, Y0, W, Y1)):
        """擦掉飞过的叶子，只算 box 那一块。叶子盖住的每个点，往前、往后各找它自己最近的干净时刻，越近的占得越多；边上的点刚被盖住或者马上露出来，自然接得上。"""
        x0, y0, x1, y1 = [(a - b) // CELL for a, b in zip(box, (0, Y0) * 2)]
        at = lambda x, y, w, h: np.s_[(y0 + y) * CELL : (y0 + y + h) * CELL, (x0 + x) * CELL : (x0 + x + w) * CELL]
        v = s.bare(t, at(0, 0, x1 - x0, y1 - y0))
        m = s.mask(t)[y0:y1, x0:x1]
        n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, el(2)))
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            q = np.s_[y : y + h, x : x + w]
            z = at(x, y, w, h)
            big = lambda k: cv2.resize(k.astype(F), (w * CELL, h * CELL), interpolation=cv2.INTER_LINEAR)[..., None]
            me = lb[q] == i
            new, sure = 0, 1e-6
            for d in (-1, 1):
                left = me.copy()
                for k in range(1, REACH + 1):
                    free = left & (s.busy(t + d * k)[y0:y1, x0:x1][q] == 0)
                    left &= ~free
                    if free.any():
                        a = big(free) / k
                        new = new + a * s.bare(t + d * k, z)
                        sure = sure + a
                    if not left.any():
                        break
            k = G(big(m[q] * me)[..., 0], 2.0)[..., None] * np.clip(sure * REACH * 2, 0, 1)
            z = np.s_[y * CELL : (y + h) * CELL, x * CELL : (x + w) * CELL]
            v[z] = v[z] * (1 - k) + new / sure * k
        return v

    def raw(s, t):
        v = s.film(t)
        x0, y0, x1, y1 = SWAY
        b = np.s_[y0 - Y0 : y1 - Y0, x0:x1]
        k = cv2.resize(s.hang[t % N].astype(F) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)[..., None]
        low = sm(825, 850, np.arange(y0, y1, dtype=F))[:, None, None].astype(F)
        up = k * (1 - low)
        if up.any():
            v[b] = v[b] * (1 - up) + s.film(t + AWAY, SWAY) * up
        if hasattr(s, "h"):
            h = s.h.copy()
            h[b] = np.maximum(h[b], k * low)
            v = v * (1 - h) + borrow(v) * h
        red = ((v[..., 2] - v[..., 1] > 34) & (v[..., 2] > 190)).astype(np.uint8)
        red[LEFT] *= s.near
        red = cv2.morphologyEx(red, cv2.MORPH_OPEN, el(1))
        if red.any():
            g = cv2.dilate(red, el(5)).astype(F)
            w = 1 - g
            f = (G(v * w[..., None], 6) + 0.01 * G(v * w[..., None], 20)) / (G(w, 6) + 0.01 * G(w, 20) + 1e-6)[
                ..., None
            ]
            g = G(g, 1.2)[..., None]
            v = v * (1 - g) + f * g  # 原片水面上的小红点
        if hasattr(s, "fill"):
            v[LEFT] = s.fill(v[LEFT])  # 左边树和灯杆旁边那一圈
        return v

    def draw(s, im, t):
        v = im[s.z].astype(F)
        u = s.whole(s.k * s.raw(t + s.shift) + s.c)
        m = s.soften(u)
        v = v * (1 - m) + u * m
        s.glint(v, t)
        im[s.z] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
        return im
