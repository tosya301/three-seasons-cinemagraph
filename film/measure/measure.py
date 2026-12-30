"""从参考片段里量动作：什么东西、第几秒、挪多少。

  python -m film.measure.measure 表        几十个小块各挪了多少，打印一张表。先看懂节奏，再决定自己的画面怎么动
  python -m film.measure.measure 层        每一层的变形，写 work/autumn/量到的动作.npz（格式和 film/common/motion.npz 一样），一两分钟
  python -m film.measure.measure 比        和 film/common/motion.npz 比一比

要先跑 film.autumn.prepare，里面会把参考片段解成 work/autumn/原片_小.npy。
motion.npz 是成片用的那份，头发那几层另外用整块画面反复对齐过，风最大的几帧更准；这个脚本是同一个思路的简明版。

思路：每一帧都和第 0 帧比，用上一帧的结果当起点。风大时头发一下挪几十像素，直接比会认错，一帧一帧接着比就跟得上。
"""

import sys, time
from concurrent.futures import ProcessPoolExecutor

import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from film.common.files import ASSETS, AUTUMN, LAYER, read

F = np.float32
N = 840
MOTION = ASSETS.parent / "film/common/motion.npz"

# 小块：名字 → 参考片段里的框（x0, y0, x1, y1）。灯杆、石柱这种不该动的也放两个，用来看量得准不准
PART = {
    "灯杆": (312, 560, 340, 700), "石柱": (180, 860, 330, 1000), "右前叶": (1275, 470, 1350, 540),
    "左前叶": (330, 80, 450, 200), "左树": (40, 520, 180, 680), "大树": (680, 440, 820, 540),
    "右灌木": (1180, 940, 1280, 1020), "左灌木": (400, 840, 480, 960), "脸": (695, 640, 755, 690),
    "蝴蝶结": (795, 625, 820, 680), "呆毛": (655, 570, 700, 590), "左发根": (640, 690, 665, 725),
    "左发中": (560, 760, 620, 800), "左发梢": (505, 790, 560, 850), "右发": (865, 820, 895, 870), "胸口": (735, 830, 790, 900),
    "衣摆": (540, 930, 610, 960), "裙摆": (560, 990, 600, 1040), "包": (830, 955, 875, 1000)
}
MEET = 405, 435  # 从头量的和从尾量的在这几帧里交接
# 每一层用多密的格子去描述它的弯曲：横、竖几个控制点。硬的东西少几个，软的多几个
GRID = {"左上": (11, 10), "左下": (8, 8), "右": (7, 10), "丝": (5, 8), "主体": (13, 20), "衣摆": (7, 10)}


def clip():
    return np.load(AUTUMN / "原片_小.npy", mmap_mode="r")


def gray(v):
    return cv2.cvtColor(np.ascontiguousarray(v), cv2.COLOR_BGR2GRAY)


def table():
    """小块里有线条的点，位移取中位数。"""
    o = clip()
    g0 = gray(o[0])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    edge = np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1)) > 40
    f = np.zeros(g0.shape + (2,), F)
    ts = range(0, N, 3)
    r = {k: [] for k in PART}
    for t in ts:
        f = dis.calc(g0, gray(o[t]), f.copy())
        for k, (x0, y0, x1, y1) in PART.items():
            q, m = f[y0:y1, x0:x1].reshape(-1, 2), edge[y0:y1, x0:x1].ravel()
            r[k].append(np.median(q[m] if m.sum() > 30 else q, 0))
    s = np.array(ts) / 60
    print("部位      最往左          最往右          上下")
    for k, v in r.items():
        x, y = np.array(v).T
        print(
            f"{k:5s}\t{x.min():6.1f}（{s[x.argmin()]:4.1f} 秒）\t{x.max():6.1f}（{s[x.argmax()]:4.1f} 秒）\t{y.min():5.1f} 到 {y.max():4.1f}"
        )


def bspline(u, n):
    """三次 B 样条：u 在 0–1，n 个控制点，每个点只受附近四个控制点影响。"""
    s = np.clip(u, 0, 1 - 1e-6) * (n - 3)
    k = np.floor(s).astype(int)
    f = s - k
    w = np.stack([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], 1) / 6
    b = np.zeros((len(u), n), F)
    for j in range(4):
        b[np.arange(len(u)), k + j] = w[:, j]
    return b


def basis(x, y, box, nx, ny):
    a, b = bspline((x - box[0]) / (box[2] - box[0]), nx), bspline((y - box[1]) / (box[3] - box[1]), ny)
    return (b[:, :, None] * a[:, None, :]).reshape(len(x), -1)


def smooth(nx, ny):
    """相邻的控制点别差太多：每三个连着的点，中间那个尽量在两头的中间。"""
    i = np.arange(nx * ny).reshape(ny, nx)
    rows = []
    for a in (i, i.T):
        for r in a:
            for p, q, s in zip(r, r[1:], r[2:]):
                v = np.zeros(nx * ny)
                v[p], v[q], v[s] = 1, -2, 1
                rows.append(v)
    return np.array(rows)


def solve(A, V, w0, R, lam=4e-3, cut=2.5, rounds=6):
    """最小二乘，一轮一轮把对不上的点（飞过的叶子、认错的地方）压掉。"""
    G = lam * len(A) * (R.T @ R) / len(R) + 1e-6 * np.eye(A.shape[1])
    w = w0.copy()
    for k in range(rounds):
        c = np.linalg.solve((A * w[:, None]).T @ A + G, (A * w[:, None]).T @ V)
        e = np.hypot(*(V - A @ c).T)
        w = w0 * np.clip(1 - (e / (cut * (3 if k < 2 else 1))) ** 2, 0, 1) ** 2
        if w.sum() < 0.05 * w0.sum():
            w = w0 * np.exp(-e / (2 * cut))
    return c


def where(name):
    """这一层在第 0 帧占哪些点：直接看贴图的透明度。"""
    a = read(ASSETS / f"autumn/figure/{LAYER[name]}.png", cv2.IMREAD_UNCHANGED)[..., 3]
    a = cv2.resize(a, (a.shape[1] // 4, a.shape[0] // 4), interpolation=cv2.INTER_AREA)
    m = np.zeros((1084, 1440), np.uint8)
    h, w = min(a.shape[0], 1084 - 480), a.shape[1]
    m[480 : 480 + h, 400 : 400 + w] = a[:h, :w] > 200
    return m


def follow(a):
    """一层，从头往后量前半段，或者从尾往前量后半段（这段片子首尾相接，第 839 帧和第 0 帧几乎一样，两头都能当起点）。"""
    name, back = a
    cv2.setNumThreads(1)
    o, m = clip(), where(name)
    ys, xs = np.where(m)
    x0, y0, x1, y1 = max(xs.min() - 90, 0), max(ys.min() - 60, 0), min(xs.max() + 40, 1440), min(ys.max() + 60, 1084)
    big = len(xs) > 30000
    up = 1 if big else 2  # 细的东西放大一倍再量；身体又大又稳，原大小就够
    crop = lambda t: cv2.resize(gray(o[t][y0:y1, x0:x1]), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    g0 = crop(0)
    line = cv2.GaussianBlur(np.hypot(cv2.Sobel(g0, 5, 1, 0), cv2.Sobel(g0, 5, 0, 1)), (0, 0), 2)
    keep = (xs + 2 * ys) % (5 if big else 2) == 0
    xs, ys = xs[keep], ys[keep]
    at = ((ys - y0) * up, (xs - x0) * up)
    w = np.clip(line[at] / 60, 0.02, 1).astype(F)  # 有线条的点说话算数，平涂的地方跟着走
    nx, ny = GRID[name]
    box = np.float32([xs.min() - 25, ys.min() - 25, xs.max() + 25, ys.max() + 25])
    A, R = basis(xs.astype(F), ys.astype(F), box, nx, ny), smooth(nx, ny)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setGradientDescentIterations(40)
    f = np.zeros(g0.shape + (2,), F)
    C, last = np.zeros((N, nx * ny, 2)), []
    for t in range(N - 1, MEET[0] - 1, -1) if back else range(MEET[1] + 1):
        f = dis.calc(g0, crop(t), f.copy())
        last = [*last, f][-5:]
        mid = np.median(np.stack(last), 0) if len(last) > 2 else f
        f = np.where((np.hypot(*np.moveaxis(f - mid, -1, 0)) > 6)[..., None], mid, f).astype(
            F
        )  # 叶子扫过的一两帧，别带歪后面
        C[t] = solve(A, f[at] / up, w, R)
    return name, back, C, box


def layers():
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        got = {(n, b): (c, box) for n, b, c, box in ex.map(follow, [(n, b) for n in GRID for b in (0, 1)])}
    k = np.clip((np.arange(N) - MEET[0]) / (MEET[1] - MEET[0]), 0, 1)[
        :, None, None
    ]  # 前半用从头量的，后半用从尾量的，中间慢慢换
    out = {}
    for n in GRID:
        c = got[n, 0][0] * (1 - k) + got[n, 1][0] * k
        c = median_filter(c, (5, 1, 1), mode="wrap")
        c = gaussian_filter1d(c, 1.8, axis=0, mode="wrap")
        out |= {n + "_C": (c - c[:1]).astype(F), n + "_框": got[n, 0][1], n + "_格": np.array(GRID[n])}
    np.savez(AUTUMN / "量到的动作.npz", **out)
    print("量好了", round(time.time() - t0), "秒")


def compare():
    a, b = np.load(MOTION), np.load(AUTUMN / "量到的动作.npz")
    for n in GRID:
        ys, xs = np.where(where(n))
        xs, ys = xs[::97].astype(F), ys[::97].astype(F)
        p, q = (np.einsum("pn,tnk->tpk", basis(xs, ys, z[n + "_框"], *z[n + "_格"]), z[n + "_C"]) for z in (a, b))
        d = np.hypot(*np.moveaxis(p - q, -1, 0))
        print(
            f"{n}\t最多挪 {np.hypot(*np.moveaxis(p, -1, 0)).max():5.1f} 像素；两份差：一半的点在 {np.median(d):.2f} 以内，九成五在 {np.percentile(d, 95):.1f} 以内"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    {"表": table, "层": layers, "比": compare}[sys.argv[1]]()
