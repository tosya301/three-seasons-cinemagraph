"""冬天那几根雪枝是从整张夜景上抠下来的，边上带着夜空的颜色，还压着五颗虚焦的暖光斑。天一亮，夜空那圈颜色就成了深蓝的描边，光斑就成了灰圆片。

这里只从上面取两样：光斑（量出颜色和浓淡，从枝条上除掉）和雪（比夜空亮的地方）。雪只留明暗，颜色照整张画里雪的规律配，边上的明暗从里面往外延。
木头不从夜景上抠：用春天那份干净的枝干（bare_branches.bare），冬天才有的四小段照着补画（extra）。

clean(ba, bc, sky, wood) 返回 (雪的蒙版, 雪夜里的颜色, 离外面多远 0–1（贴着木头的那一边不算外面）, 光斑)。光斑每颗是 (x, y, 半径, 颜色, 浓淡图, 左上角)。
"""

import cv2, numpy as np

F = np.float32
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
EL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
SPOTS = [
    (1175, 172, 31, 0.60), (1752, 180, 43, 0.41), (2130, 63, 45, 0.38), (1919, 76, 48, 0.25), (2382, 197, 44, 0.25)
]  # 圆心、半径、有多浓（逐颗试出来的：除掉以后里外一样）
SHOW = [0.82, 0.41, 0.38, 0.25, 0.25]  # 画回去的时候有多浓。第一颗其实浓得多，按上面那个数画回去会从橙变成黄绿
UNDER = [
    (1124, 150), (1146, 155), (1172, 167), (1194, 177), (1210, 183), (1216, 200), (1200, 226), (1150, 230),
    (1122, 212), (1112, 180)
]  # 第一颗几乎不透光，雪下面那半边量不准，直接当成夜空
EXTRA = [
    [(2425, 203, 6), (2490, 185, 8), (2545, 172, 11), (2625, 140, 13)],
    [(2688, 88, 12), (2730, 46, 13), (2768, 2, 14), (2790, -26, 15)], [(2350, -10, 9), (2385, 9, 9), (2414, 24, 6)],
    [(2566, 266, 9), (2505, 308, 8), (2447, 350, 5)]
]  # 冬天才有的几段枝：中线和半宽


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def extra(h, w, blur=4.2):
    m = np.zeros((h + 80, w), np.uint8)
    for q in EXTRA:
        q = np.array(q, float)
        t = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]
        n = np.linspace(0, t[-1], 80)
        x, y, r = (np.interp(n, t, q[:, i]) for i in range(3))
        x, y = (
            cv2.GaussianBlur(np.pad(v, 12, "reflect", reflect_type="odd").astype(np.float64)[None], (0, 0), 5)[0][
                12:-12
            ]
            for v in (x, y)
        )
        for a, b, c in zip(x, y, r):
            cv2.circle(m, (int(a * 16), int((b + 40) * 16)), int(c * 16), 255, -1, cv2.LINE_AA, 4)
    return G(m.astype(F) / 255, blur)[40 : 40 + h]


def disc(c, X, Y, x, y, e, a):
    """返回 (光斑颜色, 每个像素盖了多少)。边有多虚照画面里量：一圈一圈的平均颜色从里到外怎么落下来。"""
    d = np.hypot(X - x, Y - y)
    k = np.arange(0, e + 17)
    v = np.stack([c[(np.abs(d - i) < 0.8)].mean(0) for i in k])
    A, B = v[e - 15 : e - 9].mean(0), v[e + 11 : e + 17].mean(0)
    ch = int(np.argmax(np.abs(A - B)))
    f = np.clip((v[:, ch] - B[ch]) / (A[ch] - B[ch]), 0, 1)
    f[: e - 10] = 1
    f = np.minimum.accumulate(f)
    f[-1] = 0
    return np.clip((A - (1 - a) * B) / a, 0, 255).astype(F), (np.interp(d, k, f) * a).astype(F)


def inside(a, r):
    return np.clip(cv2.distanceTransform((a > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / r, 0, 1)


def clean(ba, bc, sky, wood, log=None, frac=0.70):
    h, w = ba.shape
    c = sky * (1 - ba[..., None]) + bc * ba[..., None]
    X, Y = np.meshgrid(np.arange(w, dtype=F), np.arange(h, dtype=F))
    out = []
    rim, inn = np.zeros((h, w), F), np.zeros((h, w), F)
    for (x, y, e, a), a2 in zip(SPOTS, SHOW):
        (col, m), (col2, m2) = disc(c, X, Y, x, y, e, a), disc(c, X, Y, x, y, e, a2)
        z = np.s_[max(y - e - 18, 0) : y + e + 19, x - e - 18 : x + e + 19]
        c[z] = np.clip((c[z] - m[z][..., None] * col) / (1 - m[z][..., None]), 0, 255)
        out.append((x, y, e, col2, m2[z], (z[1].start, z[0].start)))
        d = np.hypot(X - x, Y - y)
        rim = np.maximum(rim, np.clip((12 - np.abs(d - e - 2)) / 4, 0, 1))
        inn = np.maximum(inn, np.clip((e + 14 - d) / 8, 0, 1))
        if log is not None:
            log.append((x, y, e, a, np.round(col)))
    med = cv2.medianBlur(cv2.medianBlur(np.clip(c, 0, 255).astype(np.uint8), 21), 9).astype(F)
    c = c + (med - c) * rim[..., None]
    hole = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hole, [np.int32(UNDER)], 1)
    near = (
        np.clip(cv2.dilate(ba, EL(3)) * 3, 0, 1)
        * np.clip((np.hypot(X - 2192, Y - 38) - 30) / 6, 0, 1)
        * (1 - G(hole.astype(F), 1.5))
    )
    V = G(c.max(2), 0.8)
    d = np.maximum(V - sky.max(2) - 7 * inn, 0)
    top = np.maximum(G(cv2.dilate(d, EL(12)), 6), 13)
    snow = np.clip((d - 4) / (top * frac - 4), 0, 1)  # 虚得不一样，都按自己最亮的地方算盖满
    o = cv2.morphologyEx(snow, cv2.MORPH_OPEN, EL(8))
    o = G(cv2.morphologyEx(o, cv2.MORPH_OPEN, EL(11)) * 0.5 + o * 0.5, 2.0)
    snow += (np.minimum(o, snow) - snow) * inn  # 光斑边上切出来的尖角磨圆
    n, lb, st, _ = cv2.connectedComponentsWithStats((snow * near > 0.3).astype(np.uint8))
    snow = snow * G(
        cv2.dilate(np.isin(lb, [i for i in range(1, n) if st[i, 4] > 520]).astype(np.uint8), EL(7)).astype(F), 1.5
    )
    snow = G((snow * near).astype(F), 1.0)
    gap = (
        cv2.morphologyEx(np.maximum(snow, wood), cv2.MORPH_CLOSE, EL(9))
        * G(
            (
                cv2.dilate((snow > 0.5).astype(np.uint8), EL(13)) & cv2.dilate((wood > 0.4).astype(np.uint8), EL(13))
            ).astype(F),
            2.0,
        )
        * (1 - wood)
    )
    gap = G(gap.astype(F), 2.0)
    own = snow.copy()
    snow = G(
        np.maximum(snow, np.minimum(gap * 1.3, 1)), 1.4
    )  # 春天那份枝干细一点，雪和它之间的空档也算雪，化的时候才不会悬着
    k = (cv2.erode((own > 0.9).astype(np.uint8), EL(2)) > 0).astype(F) + 1e-4 * (own > 0.6)
    num = den = 0
    for s_, q in ((1.5, 1.0), (5.0, 1e-2), (14.0, 1e-5)):
        num, den = num + q * G(V * k, s_), den + q * G(k, s_)
    v = np.where(den > 1e-9, (f := num / np.maximum(den, 1e-12)) + (V - f) * sm(0.15, 0.75, inside(own, 12)), V)
    v = G(v.astype(F), 1.2)  # 边上的明暗从里面延出来
    on = (own > 0.95) & (inn < 0.02)
    q = np.arange(60, 236, 8)
    tab = np.array(
        [
            [
                np.median(c[on & (np.abs(V - b) < 9)][:, i]) if (on & (np.abs(V - b) < 9)).sum() > 60 else np.nan
                for i in range(3)
            ]
            for b in q
        ]
    )
    ok = ~np.isnan(tab[:, 0])
    col = np.stack([np.interp(v, q[ok], tab[ok, i]) for i in range(3)], -1).astype(F)  # 雪从背光到受光，颜色怎么走
    return snow, col, G(inside(np.maximum(snow, wood), 13).astype(F), 1.2), out
