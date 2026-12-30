"""冬夜树枝上那些虚焦的小灯：一颗一颗慢慢亮起来，过几秒再慢慢暗下去，每次换个地方。

夜景底图上画死了五颗，从头到尾一动不动。clear() 把它们从树枝那一层上擦掉，draw() 画会亮灭的。
时间一律用冬天的帧号（840 帧一圈，首尾相接）：入冬第 t 帧用 360 + t，化雪第 t 帧就用 t，所以三段接在一起时同一颗灯是连着的。
"""

import cv2, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized

F = np.float32
N, W, TOP = 840, 2880, 664
T2 = 2 * np.pi
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
EL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)  # 两头都很缓，看不出是从哪一帧开始亮的


# —— 擦掉画死的那五颗 ——
OLD = [
    (1752, 180, 33, 54), (2131, 63, 39, 52), (1919, 76, 32, 62), (2382, 197, 33, 56)
]  # 圆心；半径从哪里到哪里是虚边
FULL = (
    [(1175, 172, 37), (1170, 177, 45)], 25.5
)  # 几乎不透光的那颗（外面还有一圈淡的）：盖住的地方，底下那根枝条斜多少度
BLANK = [
    (2158, -20), (2200, -20), (2196, 56), (2186, 82), (2166, 90), (2152, 62)
]  # 第二颗右上方还叠着一颗更淡的，只剩一弯印子：这一块是夜空


def along(c, m, deg, k=0.02):
    """m 圈住的地方用四周的颜色补，顺着 deg 这个方向延过去（枝条接着枝条，天接着天）。"""
    ys, xs = np.nonzero(m)
    at = np.full(m.shape, -1)
    at[ys, xs] = np.arange(len(ys))
    cs, sn = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    a, b, d = cs * cs + k * sn * sn, (1 - k) * cs * sn, sn * sn + k * cs * cs
    I = np.arange(len(ys))
    rows, cols, val = [I], [I], [np.full(len(ys), -2 * (a + d))]
    rhs = np.zeros((len(ys), c.shape[2]))
    for dx, dy, w in (
        (1, 0, a), (-1, 0, a), (0, 1, d), (0, -1, d), (1, 1, b / 2), (-1, -1, b / 2), (1, -1, -b / 2),
        (-1, 1, -b / 2)
    ):
        j = at[ys + dy, xs + dx]
        q = j >= 0
        rows.append(I[q])
        cols.append(j[q])
        val.append(np.full(q.sum(), w))
        rhs[~q] -= w * c[ys[~q] + dy, xs[~q] + dx]
    f = factorized(coo_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols)))).tocsc())
    c[ys, xs] = np.stack([f(rhs[:, i]) for i in range(c.shape[2])], 1)


def lift(c, x, y, r0, r1, log=None):
    """揭掉一颗半透明的光斑：虚边里外同一个方向上成对取样，量出里面 = 外面 × g + h，倒着算回去；虚边那一圈顺着半径从里接到外。"""
    th = np.radians(np.arange(0, 360, 1.0))
    ring = lambda r: cv2.remap(
        c,
        (x + r * np.cos(th))[None].astype(F),
        (y + r * np.sin(th))[None].astype(F),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[0]
    ok = y + r1 * np.sin(th) > 1
    a = np.mean([ring(r0 - q)[ok] for q in (0, 2, 4)], 0)
    b = np.mean([ring(r1 + q)[ok] for q in (0, 2, 4)], 0)
    keep = np.ones(len(a), bool)
    for _ in range(6):
        g = np.sqrt(a[keep].var(0).sum() / b[keep].var(0).sum())
        h = a[keep].mean(0) - g * b[keep].mean(0)
        e = np.abs(a - (b * g + h)).max(1)
        keep = e <= np.percentile(e, 72)
    if log is not None:
        log.append((x, y, round(float(g), 2), h.round(0)))
    X, Y = np.meshgrid(np.arange(c.shape[1], dtype=F), np.arange(c.shape[0], dtype=F))
    d = np.hypot(X - x, Y - y)
    v = np.clip((c - h) / g, 0, 255).astype(F)
    z = np.s_[max(y - r1 - 8, 0) : y + r1 + 9, x - r1 - 8 : x + r1 + 9]
    o = c.copy()
    o[z] = np.where((d[z] <= r0)[..., None], v[z], c[z])
    q = (d[z] > r0) & (d[z] < r1)
    ux, uy = (X[z] - x) / np.maximum(d[z], 1), (Y[z] - y) / np.maximum(d[z], 1)
    at = lambda im, r: cv2.remap(
        im, x + r * ux, np.maximum(y + r * uy, 0), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    k = np.clip((d[z] - r0) / (r1 - r0), 0, 1)[..., None]
    k = k * k * (3 - 2 * k)
    o[z] = np.where(q[..., None], at(v, r0 - 1) * (1 - k) + at(c, r1 + 1) * k, o[z])
    return o


def clear(ba, bc, sky, log=None):
    """ba、bc：树枝那一层的蒙版和颜色；sky：没有树枝的夜空。返回擦掉光斑以后的 (ba, bc)，光斑以外的地方一个数都不变。"""
    sky = sky.astype(F)
    h, w = ba.shape
    X, Y = np.meshgrid(np.arange(w, dtype=F), np.arange(h, dtype=F))
    c = sky * (1 - ba[..., None]) + bc * ba[..., None]
    near = np.zeros((h, w), F)
    for q in OLD:
        c = lift(c, *q, log)
        near = np.maximum(near, np.clip((q[3] + 34 - np.hypot(X - q[0], Y - q[1])) / 8, 0, 1))
    m = np.zeros((h, w), bool)
    for x, y, r in FULL[0]:
        d = np.hypot(X - x, Y - y)
        m |= d < r
        near = np.maximum(near, np.clip((r + 22 - d) / 8, 0, 1))
    along(c, m, FULL[1])
    x, y, _ = FULL[0][0]
    v = (Y - y) * np.cos(np.radians(FULL[1])) - (X - x) * np.sin(np.radians(FULL[1]))
    k = np.clip(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) / 9, 0, 1) * np.clip((v - 20) / 12, 0, 1)
    cv2.fillPoly(q := np.zeros((h, w), np.uint8), [np.int32(BLANK)], 1)
    k = np.maximum(k, G(q.astype(F), 3.0))[..., None]
    c = c * (1 - k) + sky * k
    D = c - sky
    e = np.abs(G(D, 1.5)).max(2)
    c = (
        sky + D * (1 - near * (1 - np.clip((e - 5) / 11, 0, 1)))[..., None]
    )  # 离夜空只差一点点的，是没揭干净的印子，直接当成夜空
    q = (np.abs(G(c, 1.2) - G(sky, 1.2)).max(2) > 7).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(q)
    q = np.r_[False, st[1:, 4] > 150][lb].astype(np.uint8)
    q = G(
        cv2.dilate(cv2.morphologyEx(q, cv2.MORPH_CLOSE, EL(12)), EL(4)).astype(F), 3.0
    )  # 光斑底下没有树枝的地方要重新变透明，不然飘过的雪会在那里缺一块
    return ba + (np.minimum(ba, q) - ba) * near, (bc + (c - bc) * near[..., None]).astype(F)


# —— 新的灯 ——
AMBER, GOLD, CREAM, EMBER = (
    F([92, 172, 252]), F([116, 200, 254]), F([152, 216, 252]), F([34, 100, 244])
)  # BGR。底下是蓝的夜空，暖光淡淡地盖上去会发灰，所以像钨丝灯调暗那样：越暗越红，亮起来才转金
# 从第几帧开始亮；亮起来、停住、暗下去各多少帧；位置；半径；边有多虚；最亮时多浓；颜色；一辈子慢慢飘多远。大的淡、小的亮，先后两颗离得远
LIGHTS = [
    (0, 176, 52, 204, 1176, 176, 29, 6, 0.78, GOLD, (16, -7)),
    (62, 196, 40, 222, 2566, 322, 38, 9, 0.56, AMBER, (-22, 8)),
    (118, 170, 60, 196, 470, 104, 25, 6, 0.74, GOLD, (12, 10)),
    (181, 188, 48, 214, 1606, 96, 27, 6, 0.74, CREAM, (13, 8)),
    (238, 174, 56, 200, 2392, 204, 27, 6, 0.76, CREAM, (14, 9)),
    (300, 198, 38, 226, 884, 334, 40, 10, 0.52, AMBER, (20, -10)),
    (361, 172, 62, 198, 2050, 398, 28, 7, 0.74, GOLD, (-16, 8)),
    (418, 202, 36, 230, 1470, 236, 47, 12, 0.48, AMBER, (24, 9)),
    (482, 178, 54, 206, 2716, 206, 31, 7, 0.68, GOLD, (-14, -10)),
    (540, 186, 46, 212, 704, 214, 34, 8, 0.62, CREAM, (18, 8)),
    (598, 204, 40, 228, 2134, 72, 49, 12, 0.46, AMBER, (26, 7)),
    (662, 190, 44, 218, 1748, 176, 44, 11, 0.50, AMBER, (-26, -8)),
    (722, 180, 52, 208, 132, 168, 43, 11, 0.50, AMBER, (22, -8)),
    (778, 172, 58, 200, 1912, 470, 24, 6, 0.78, GOLD, (-12, -9)),
]
_u = lambda i: (i * 0.618) % 1


def dusk(t):
    """入冬第 t 帧：天黑透以后一颗一颗亮起来，到第 474 帧就和冬天那段里的一样了。"""
    return lambda i, age: 1.0 if t - age >= 288 else float(sm(288 + 74 * _u(i), 400 + 74 * _u(i), t))


def dawn(t, q):
    """化雪第 t 帧（q 是景的钟）：起风以后不再有新的亮起来，天亮以前剩下的一颗一颗暗掉。"""
    return lambda i, age: 0.0 if t - age >= 0 else 1 - float(sm(84 + 28 * _u(i), 128 + 28 * _u(i), q))


def draw(im, k, dx, dy, gate=None, L=None):
    """画到 im 的上半截（uint8 或 float32 都行）。k：冬天的帧号；dx、dy：这一帧树枝各处挪了多少，灯挂在枝上，跟着走。
    gate(第几颗, 这一颗已经亮了多少帧) 返回 0–1，两段过渡用它让灯晚点来、早点走；L：天亮了多少，天亮以后光不会把身后压暗。"""
    for i, (b, up, stay, down, x, y, r, soft, a, col, go) in enumerate(LIGHTS):
        age = (k - b) % N
        life = up + stay + down
        if age >= life:
            continue
        on = float(sm(0, up, age) * (1 - sm(up + stay, life, age))) * (1.0 if gate is None else gate(i, age))
        a = a * on * (1 + 0.07 * np.sin(T2 * (5 + i % 4) * k / N + i * 2.4))
        col = EMBER + (col - EMBER) * on
        if a < 0.003:
            continue
        u = age / life - 0.5
        q = 0.92 + 0.10 * float(sm(0, up, age)) + 0.05 * float(sm(up + stay, life, age))
        R = r * q
        X, Y = x + dx[y, x] + go[0] * u, y + dy[y, x] + go[1] * u
        e = int(R * 2.4 + soft)
        x0, x1, y0, y1 = max(int(X) - e, 0), min(int(X) + e + 2, W), max(int(Y) - e, 0), min(int(Y) + e + 2, TOP)
        z = np.s_[y0:y1, x0:x1]
        d = np.hypot(np.arange(x0, x1, dtype=F)[None] - F(X), np.arange(y0, y1, dtype=F)[:, None] - F(Y))
        v = np.clip((R - d) / soft + 0.5, 0, 1)
        v = v * v * (3 - 2 * v) * (0.93 + 0.10 * np.clip((d / R - 0.55) / 0.4, 0, 1))
        w = (
            np.exp(-((d / (R * 1.3)) ** 2)) * 0.20 * (1 - np.clip((d / R - 1.7) / 0.65, 0, 1))
        )  # 圆片平平的，最外圈稍亮一点；外面一层很淡的光晕
        o = im[z].astype(F)
        t = col if L is None else col + np.maximum(o - col, 0) * np.minimum(F(L) * 2.5, 1)
        o += (t - o) * np.minimum(a * (v + w * (1 - v)), 1)[..., None]
        im[z] = np.clip(np.rint(o), 0, 255) if im.dtype == np.uint8 else o
