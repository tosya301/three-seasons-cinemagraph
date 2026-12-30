"""从参考片段逐帧量出来的动作（motion.npz），变成每一层在任意一帧的变形。

坐标：参考片段 1440×1084 的像素。u 坐标是人物区放大到 2048 宽的坐标，X = u · 604 / 2048 + (400, 480)。
"""

import cv2, numpy as np
from pathlib import Path

K = 604 / 2048
RX0, RY0, RX1, RY1 = 336, 496, 1064, 1084  # 人物会碰到的范围
STEP = 2
GX = np.arange(RX0 - 24, RX1 + 25, STEP, dtype=np.float32)
GY = np.arange(RY0 - 24, RY1 + 49, STEP, dtype=np.float32)


def U(x, y):
    return x * K + 400, y * K + 480


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _basis(u, n):
    s = np.clip(u, 0, 1 - 1e-6) * (n - 3)
    k = np.floor(s).astype(int)
    f = s - k
    B = np.zeros((len(u), n), np.float32)
    w = np.stack([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], 1) / 6
    for j in range(4):
        B[np.arange(len(u)), k + j] = w[:, j]
    return B


CUT = [(534, 1074), (562, 1040), (612, 1037), (640, 1015), (700, 1010), (780, 985), (860, 952), (960, 930)]
# 左边头发塞进外套的那条边。量动作时头发只看得到边的左侧，贴着边的一条是外推出来的，风猛时会甩出去，所以越靠近外套越跟着外套走
EDGE = [
    (893, 728), (880, 745), (852, 785), (836, 815), (846, 845), (855, 866), (865, 901), (885, 930), (877, 956),
    (845, 962), (827, 990), (816, 1009), (803, 1042), (789, 1072), (760, 1108), (726, 1131)
]
# 眼睛闭了多少（0 睁 1 闭）：照原片一帧一帧看着定的，五次，没有连眨
BLINK = [
    (0, 0), (38, 0), (39, 0.08), (40, 0.38), (41, 1), (46, 1), (47, 0.84), (48, 0.55), (49, 0.3), (50, 0.17),
    (51, 0.08), (52, 0), (106, 0), (107, 0.07), (108, 0.35), (109, 0.86), (110, 1), (224, 1), (225, 0.76),
    (226, 0.36), (227, 0.2), (228, 0.1), (229, 0.04), (230, 0), (338, 0), (339, 0.1), (340, 0.4), (341, 1), (347, 1),
    (348, 0.66), (349, 0.36), (350, 0.18), (351, 0.08), (352, 0), (448, 0), (449, 0.15), (450, 0.5), (451, 1),
    (458, 1), (459, 0.8), (460, 0.5), (461, 0.36), (462, 0.27), (463, 0.18), (464, 0.1), (465, 0.04), (466, 0),
    (735, 0), (736, 0.05), (737, 0.24), (738, 0.85), (739, 1), (745, 1), (746, 0.85), (747, 0.52), (748, 0.3),
    (749, 0.17), (750, 0.07), (751, 0), (839, 0)
]
# 眼睛往哪边看：[开始帧, 用几帧转过去, 左右, 上下]（u，负数是往左、往上）。幅度照原片量的“眼珠比鼻子多走了多少”，按我们的眼睛大小放大。
# 看镜头时眼珠完全不动：哪怕跳一两个像素，都一眼看得出来。只在有东西可看时转：抬眼看叶子、目送叶子往左飞；回到镜头的那一下藏在闭眼里
GAZE = [(458, 13, 0.6, -8.6), (526, 24, 0.6, -6.8), (639, 11, -7.6, -3.6), (688, 30, -7.2, -1.8), (739, 5, 0, 0)]
# 头是一整块：这条线以上（脸、刘海、头饰）只整体移动和转动，往下 80 格里慢慢过渡到围巾和外套自己的动作
JAW = [
    (840, 690), (900, 705), (950, 716), (985, 730), (1010, 744), (1040, 755), (1070, 764), (1110, 759), (1150, 747),
    (1190, 730), (1220, 717), (1260, 707), (1320, 705), (1420, 700)
]
SKULL = [
    (905, 440), (930, 360), (1000, 320), (1100, 300), (1200, 310), (1290, 350), (1335, 440), (1335, 560),
    (1310, 690), (1200, 700), (1110, 748), (1070, 756), (1010, 722), (985, 696), (925, 690), (900, 560)
]
NECK, FACE = (1085, 770), (1085, 600)  # 转动的支点、脸的正中
BOWS = [(958, 757), (1318, 757)]  # 两个发圈蝴蝶结正好在过渡带里，各自当一整块


class Motion:
    def __init__(s):
        z = np.load(Path(__file__).with_name("motion.npz"))
        s.z = {k: z[k] for k in z.files}
        s.n = 840
        s.L = {}
        for n in ("左上", "左下", "右", "丝", "主体", "衣摆"):
            b = z[n + "_框"]
            nx, ny = z[n + "_格"]
            s.L[n] = (
                _basis((GY - b[1]) / (b[3] - b[1]), ny),
                _basis((GX - b[0]) / (b[2] - b[0]), nx),
                z[n + "_C"].reshape(840, ny, nx, 2),
            )
        X, Y = np.meshgrid(GX, GY)
        s.X, s.Y = X, Y
        near = lambda ux, uy, a, b: 1 - smooth(a, b, np.hypot(X - U(ux, uy)[0], Y - U(ux, uy)[1]))
        cy = np.interp(X, [U(*p)[0] for p in CUT], [U(*p)[1] for p in CUT])
        s.wcut = 1 - smooth(0, 42, Y - cy)
        s.wroot = near(880, 600, 12, 50)
        s.wr = near(1462, 900, 10, 42)
        s.ws = near(1568, 1050, 8, 32)
        s.wm = 1 - smooth(1182, 1312, (Y - 480) / K)
        jy = np.interp(X, [U(885, 0)[0], U(960, 0)[0], U(995, 0)[0]], [U(0, 905)[1], U(0, 921)[1], U(0, 926)[1]])
        s.wflap = 1 - smooth(2, 26, Y - jy)  # 衣摆在领口处跟身体对齐，往下才放开
        ux, uy = (X - 400) / K, (Y - 480) / K
        e = np.float32(EDGE)
        xe = np.interp(uy, e[:, 1], e[:, 0])
        h = xe - ux
        s.gx = ((U(np.minimum(ux, xe - 62), 0)[0] - GX[0]) / STEP).astype(np.float32)
        s.gy = ((Y - GY[0]) / STEP).astype(np.float32)
        on = smooth(690, 760, uy)
        s.hold = {"左上": 1 - on * (1 - smooth(4, 100, h)), "左下": 1 - 0.35 * on * (1 - smooth(4, 100, h))}
        s.non = on
        jw = np.interp(ux, [q[0] for q in JAW], [q[1] for q in JAW])
        s.whead = 1 - smooth(0, 84, uy - jw)
        s.dome = np.clip(
            1 - ((ux - FACE[0]) / 200) ** 2 - np.where(uy < FACE[1], (uy - FACE[1]) / 300, (uy - FACE[1]) / 230) ** 2,
            0,
            None,
        )
        s.head = s.fit_head()
        # 头饰自己的小摆动：离根部越远动得越多
        s.acc = []

        def add(name, ax, ay, box, r0, r1):
            x0, y0 = U(box[0], box[1])
            x1, y1 = U(box[2], box[3])
            w = (
                smooth(x0 - 6, x0 + 4, X)
                * (1 - smooth(x1 - 4, x1 + 6, X))
                * smooth(y0 - 14, y0 - 4, Y)
                * (1 - smooth(y1 - 4, y1 + 4, Y))
            )
            a = U(ax, ay)
            d = np.hypot(X - a[0], Y - a[1])
            s.acc.append((name, a, w * smooth(r0 * K, r1 * K, d)))

        add("呆毛", 1098, 312, (1040, 150, 1215, 296), 8, 90)
        add("左羽", 905, 392, (880, 205, 1010, 378), 40, 150)
        add("右羽", 1318, 384, (1235, 205, 1345, 372), 40, 150)
        add("左枝", 882, 428, (820, 340, 884, 432), 10, 70)
        add("右枝", 1352, 425, (1352, 340, 1420, 430), 10, 70)
        add("左垂", 890, 488, (830, 498, 880, 552), 14, 70)
        add("右垂", 1358, 490, (1364, 495, 1412, 552), 14, 70)  # 只圈到小枝，旁边的头发不能跟着歪
        add("耳坠", 1246, 645, (1215, 655, 1290, 712), 6, 40)
        # 风：用右边头发实际被吹动的量当风力，晚一点传到头饰上
        c = s.L["右"][2][:, 5:8, 3:6].mean((1, 2))
        f = -c[:, 0]
        f = f / np.abs(f).max()
        s.wind = f
        g = lambda k, d: np.roll(f, d) * k
        hx = s.D0("主体", *U(1130, 312))
        old = s.z["呆毛"]
        da = old[:, 0] - hx[:, 0]
        da -= da[:2].mean()
        k = np.arange(840)
        flut = lambda p, a, ph: a * np.sin(2 * np.pi * p * k / 840 + ph)
        s.ang = {
            "呆毛": np.clip(da / 26, -0.17, 0.1) - g(0.05, 3) + flut(6, 0.012, 0.4),
            "左羽": -g(0.085, 9) + flut(5, 0.008, 1.0), "右羽": -g(0.085, 2) + flut(5, 0.008, 2.4),
            "左枝": -g(0.12, 8) + flut(7, 0.014, 0.2), "右枝": -g(0.12, 1) + flut(7, 0.014, 1.7),
            "左垂": g(0.05, 10) + flut(6, 0.016, 2.0), "右垂": g(0.05, 3) + flut(6, 0.016, 0.9),
            "耳坠": g(0.14, 6) + flut(8, 0.02, 0.3)
        }
        for n in s.ang:
            s.ang[n] = (
                s.ang[n] - s.ang[n][0] * (1 - smooth(0, 30, k)) - s.ang[n][-1] * smooth(800, 839, k)
            )  # 首尾都回到原位
        c = np.interp(k, *np.float32(BLINK).T)
        s.eye = c
        ip = lambda t, a, b: np.interp(k, a, b)
        s.wide = smooth(
            0, 1, ip(k, [461, 475, 690, 734, 744], [0, 1, 1, 0.62, 0])
        )  # 抬着眼一直到第 737 帧眨眼，和原片一样
        g = np.zeros((840, 2))
        for a, d, x, y in GAZE:
            u = np.clip((k - a) / d, 0, 1)
            w = 1 - (1 - u) ** 2 * (1 + 2 * u) if d > 8 else np.sin(np.pi / 2 * u) ** 1.6
            g = g + (np.array([x, y]) - g) * w[:, None]  # 小跳动起得快、收得稍慢
        s.gaze = g
        s.omouth = ip(k, [464, 468, 475, 479, 537, 542, 548], [0, 0.3, 0.92, 1, 1, 0.7, 0])
        s.smile = smooth(0, 1, ip(k, [549, 562, 772, 788], [0, 1, 1, 0]))

    def D0(s, n, x, y):
        b = s.z[n + "_框"]
        nx, ny = s.z[n + "_格"]
        return np.einsum(
            "y,x,tyxk->tk",
            _basis(np.float32([(y - b[1]) / (b[3] - b[1])]), ny)[0],
            _basis(np.float32([(x - b[0]) / (b[2] - b[0])]), nx)[0],
            s.L[n][2],
        )

    def fit_head(s):
        """从原片量到的头部位移里拆出五个数：整体左右、上下、转角、脸朝左右、脸朝上下（每帧一组）。前三个照用，朝向只留一小点，免得脸被拉长、扯歪。"""
        q = np.array(
            [
                (u, v)
                for v in range(306, 757, 18)
                for u in range(900, 1337, 18)
                if cv2.pointPolygonTest(np.float32(SKULL), (u, v), False) >= 0
            ],
            np.float64,
        )
        b = s.z["主体_框"]
        nx, ny = s.z["主体_格"]
        x, y = U(q[:, 0], q[:, 1])
        D = np.einsum(
            "py,px,tyxk->tpk",
            _basis((y - b[1]) / (b[3] - b[1]), ny),
            _basis((x - b[0]) / (b[2] - b[0]), nx),
            s.L["主体"][2],
            optimize=True,
        )
        n = len(q)
        c = U(*NECK)
        z = np.clip(
            1
            - ((q[:, 0] - FACE[0]) / 200) ** 2
            - np.where(q[:, 1] < FACE[1], (q[:, 1] - FACE[1]) / 300, (q[:, 1] - FACE[1]) / 230) ** 2,
            0,
            None,
        )
        A = np.zeros((2 * n, 5))
        A[:n, 0] = A[n:, 1] = 1
        A[:n, 2] = -(y - c[1])
        A[n:, 2] = x - c[0]
        A[:n, 3] = A[n:, 4] = z
        r = np.linalg.lstsq(A, np.concatenate([D[..., 0], D[..., 1]], 1).T, rcond=None)[0].T
        g = np.exp(-0.5 * (np.arange(-15, 16) / 4.0) ** 2)
        g /= g.sum()
        r = np.stack([np.convolve(np.r_[v[-15:], v, v[:15]], g, "valid") for v in r.T], 1)
        lim = lambda v, m: m * np.tanh(0.45 * v / m)
        r[:, 3] = lim(r[:, 3], 1.6)
        r[:, 4] = lim(r[:, 4], 2.0)
        return r

    def whole(s, D, t):
        """头那一块换成整体动作，往下过渡到量出来的（围巾、外套）。"""
        tx, ty, th, yaw, pit = s.head[t]
        c = U(*NECK)
        X, Y = s.X - c[0], s.Y - c[1]
        cs, sn = np.cos(th) - 1, np.sin(th)
        H = np.stack([tx + cs * X - sn * Y + yaw * s.dome, ty + sn * X + cs * Y + pit * s.dome], -1)
        m = D + (H - D) * s.whead[..., None]
        for b in BOWS:
            bx, by = U(*b)
            i, j = (by - GY[0]) / STEP, (bx - GX[0]) / STEP
            v = m[int(round(i)), int(round(j))].copy()
            a = th * 0.6
            x, y = s.X - bx, s.Y - by
            w = 1 - smooth(52 * K, 88 * K, np.hypot(x, y * 1.15))
            r = np.stack([v[0] + (np.cos(a) - 1) * x - np.sin(a) * y, v[1] + np.sin(a) * x + (np.cos(a) - 1) * y], -1)
            m = m + (r - m) * w[..., None]
        return m.astype(np.float32)

    def raw(s, n, t):
        By, Bx, C = s.L[n]
        return np.einsum("ay,yxk,bx->abk", By, C[t], Bx, optimize=True).astype(np.float32)

    def layers(s, r, head):
        r = dict(r)
        mix = lambda a, b, w: a + (b - a) * w[..., None]
        o = {}
        for n in s.hold:
            c = cv2.remap(r[n], s.gx, s.gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            r[n] = mix(head, mix(r[n], c, s.non), s.hold[n])
        o["左上"] = mix(r["左上"], head, s.wroot)
        o["左下"] = mix(r["左下"], o["左上"], s.wcut)
        o["右"] = mix(r["右"], head, s.wr)
        o["丝"] = mix(r["丝"], o["右"], s.ws)
        o["中"] = mix(o["丝"], o["右"], s.wm)
        o["衣摆"] = mix(r["衣摆"], head, s.wflap)
        return o

    def fields(s, t):
        """每一层：第 0 帧的点在第 t 帧移动了多少（网格）。名字带“_旧”的是原片人物自己的动作，只用来擦掉她。"""
        r = {n: s.raw(n, t) for n in s.L}
        old = r["主体"]
        m = s.whole(old, t)
        o = s.layers(r, m)
        o.update({n + "_旧": v for n, v in s.layers(r, old).items() if n != "中"})
        m = m.copy()
        for n, a, w in s.acc:
            th = s.ang[n][t]
            c, sn = np.cos(th) - 1, np.sin(th)
            x, y = s.X - a[0], s.Y - a[1]
            m[..., 0] += w * (c * x - sn * y)
            m[..., 1] += w * (sn * x + c * y)
        o["主体"] = m
        o["主体_旧"] = old
        return o


def invert(D):
    """反过来：第 t 帧的点来自第 0 帧的哪里（返回位移，同一张网格）。"""
    D = D.astype(np.float32)
    h, w = D.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    d = -D.copy()
    for _ in range(28):
        v = cv2.remap(
            D, gx + d[..., 0] / STEP, gy + d[..., 1] / STEP, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        d = (d + 0.62 * (-v - d)).astype(np.float32)
    return d


_UP = {}


def _up(k):
    """把网格放大到像素用的权重（Catmull-Rom）。OpenCV 自带的三次插值遇到斜坡会一格一格地起波纹，发丝边会鼓包。"""
    if k not in _UP:
        a, b, n, g0, m = k
        u = (np.linspace(a, b, n) - 0.5 - g0) / STEP
        i = np.floor(u).astype(int)
        f = (u - i)[:, None]
        w = np.concatenate(
            [-0.5 * f + f**2 - 0.5 * f**3, 1 - 2.5 * f**2 + 1.5 * f**3, 0.5 * f + 2 * f**2 - 1.5 * f**3, -0.5 * f**2 + 0.5 * f**3],
            1
        )
        W = np.zeros((n, m), np.float32)
        for j in range(4):
            np.add.at(W, (np.arange(n), np.clip(i - 1 + j, 0, m - 1)), w[:, j])
        _UP[k] = W
    return _UP[k]


def maps(d, x0, y0, x1, y1, q, tx, ty, ts):
    """输出 [x0,x1)×[y0,y1)（1440 坐标）放大 q 倍的每个像素，对应贴图里的位置；贴图原点 (tx,ty)、每像素 ts 格。"""
    X = (np.arange((x1 - x0) * q, dtype=np.float32) + 0.5) / q + x0
    Y = (np.arange((y1 - y0) * q, dtype=np.float32) + 0.5) / q + y0
    e = (
        _up(tuple(Y[[0, -1]]) + (len(Y), GY[0], len(GY)))
        @ np.moveaxis(np.asarray(d, np.float32), 2, 0)
        @ _up(tuple(X[[0, -1]]) + (len(X), GX[0], len(GX))).T
    )
    e = np.moveaxis(e, 0, 2)
    return ((X[None] + e[..., 0] - tx) * ts - 0.5).astype(np.float32), (
        (Y[:, None] + e[..., 1] - ty) * ts - 0.5
    ).astype(np.float32)
