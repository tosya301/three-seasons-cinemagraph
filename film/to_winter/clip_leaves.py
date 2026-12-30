"""把原片里飞过的叶子逐帧抠出来（过渡第 84–300 帧，人物区以外；人物区里的在 底_叶.npy）。

远山那一片（y < 752）：只拿「没被镜头前枫叶挡住的帧」取中位数，得到干净背景；差得出来、又一帧帧往前走的就是飞叶，连叶柄一起整片抠。枫叶边缘也差得出来，但它只在原地晃，靠轨迹分开。
下面（树、海）：背景一直在闪，只认明显更暖、又差得多的一块。

用法：python -m film.to_winter.clip_leaves      写 work/to_winter/ 里的
      远叶.npy（每帧一串小图：左上角 + 颜色乘过透明度的 BGRA，边缘里的背景色已经减掉）
      原叶.npy（217×2168×2880，下面那一截的蒙版）
      远景.npy（752×2880×4，第四层是「这里的背景可信吗」）
"""

import cv2, numpy as np, time
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from film.common.files import WORK

F = np.float32
W, H, Y = 2880, 2168, 752
T0, T1 = 84, 301
K = [*range(0, 60, 5), *range(84, 301, 5)]
_c = {}
HILL = [(2680, 752), (2750, 708), (2830, 694), (2880, 696), (2880, 752)]  # 右边缘那片枫叶的尖，一直在晃，不算背景


def can(S):
    if S not in _c:
        from film.to_winter.gust import Canopy

        _c[S] = Canopy(
            cv2.GaussianBlur(np.load(f"{S}/to_winter/枝叶.npy").astype(F), (0, 0), 10),
            Path(__file__).with_name("sway.npz"),
        )
    return _c[S]


def zones(a):
    S, ts = a
    cv2.setNumThreads(1)
    return [cv2.dilate(can(S).area(t)[:Y], np.ones((31, 31), np.uint8)) > 0.12 for t in ts]


def med(a):
    S, y0, y1 = a
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    return np.median(np.stack([o[t][y0:y1] for t in K]), 0).astype(np.uint8)


def med2(a):
    S, y0, y1 = a
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    z = np.load(Path(S) / "to_winter/_z.npy", mmap_mode="r")[:, y0:y1]
    n = (~z).sum(0)
    v = np.sort(np.where(z[..., None], 255, np.stack([o[t][y0:y1] for t in K])), 0)
    i = np.maximum((n - 1) // 2, 0)
    return np.dstack([np.take_along_axis(v, i[None, ..., None].repeat(3, -1), 0)[0], (n >= 5) * 255]).astype(np.uint8)


def diff(S, t):
    """远山那一片：这一帧比干净背景差多少，哪里能信。"""
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    b = np.load(Path(S) / "to_winter/远景.npy", mmap_mode="r")
    d = cv2.GaussianBlur(np.array(o[t][:Y]), (0, 0), 0.8).astype(np.int16)
    ok = (can(S).area(t)[:Y] < 0.12) & (np.array(b[..., 3]) > 0)
    h = np.zeros((Y, W), np.uint8)
    cv2.fillPoly(h, [np.int32(HILL)], 1)
    return np.abs(d - np.array(b[..., :3]).astype(np.int16)).max(2), ok & (h == 0)


def busy(a):
    S, ts = a
    cv2.setNumThreads(1)
    return sum(((v > 11) & ok).astype(np.uint16) for v, ok in (diff(S, t) for t in ts))


def comps(a):
    S, t = a
    cv2.setNumThreads(1)
    v, ok = diff(S, t)
    g = ((v > 11) & ok & ~np.load(f"{S}/to_winter/_b.npy", mmap_mode="r")).astype(np.uint8)
    n, lb, st, ce = cv2.connectedComponentsWithStats(cv2.dilate(g, np.ones((3, 3), np.uint8)))
    r = []
    for i in range(1, n):
        x, y, w, h, s = st[i]
        if s >= 110 and int((v[y : y + h, x : x + w][lb[y : y + h, x : x + w] == i] > 30).sum()) >= 30:
            r.append((float(ce[i][0]), float(ce[i][1]), int(w), int(h)))
    return t, r


def tracks(R):
    """前后帧连成轨迹，只留真的在飞的。"""
    tr = []
    for t in range(T0 - 12, T1):
        for c in R[t]:
            b = None
            for q in tr:
                u = t - q[-1][0]
                if 0 < u <= 4:
                    v = (
                        np.subtract(q[-1][1][:2], q[-2][1][:2]) / (q[-1][0] - q[-2][0])
                        if len(q) > 1
                        else np.array([-20, 0])
                    )
                    e = np.hypot(*(np.subtract(c[:2], q[-1][1][:2]) - v * u))
                    b = (e, q) if e < 34 + 8 * u and (b is None or e < b[0]) else b
            if b:
                b[1].append((t, c))
            else:
                tr.append([(t, c)])
    return [
        q
        for q in tr
        if len(q) >= 5
        and abs(q[-1][1][0] - q[0][1][0]) > 110
        and abs(q[-1][1][0] - q[0][1][0]) / (q[-1][0] - q[0][0]) > 4.5
    ]


def inside(a):
    S, t, box = a
    cv2.setNumThreads(1)
    ok = diff(S, t)[1]
    return [
        float(ok[max(int(y - h / 2), 0) : int(y + h / 2) + 1, max(int(x - w / 2), 0) : int(x + w / 2) + 1].mean())
        for x, y, w, h in box
    ]


def cut(S, t, box, gain):
    """把远山前面的飞叶剪成小图。透明度看它和背景差多少，再把边上混进来的背景色减掉。"""
    v, ok = diff(S, t)
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    b = np.load(Path(S) / "to_winter/远景.npy", mmap_mode="r")
    r = []
    for (x, y, w, h), g in zip(box, gain):
        if g <= 0:
            continue
        x0, x1, y0, y1 = (
            max(int(x - w / 2) - 16, 0),
            min(int(x + w / 2) + 17, W),
            max(int(y - h / 2) - 16, 0),
            min(int(y + h / 2) + 17, Y),
        )
        z = np.s_[y0:y1, x0:x1]
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        q = v[z] * ok[z]
        n, lb, st, _ = cv2.connectedComponentsWithStats(
            cv2.morphologyEx((q > 9).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        )
        on = np.array([i > 0 and st[i, 4] > 60 and q[lb == i].max() > 30 for i in range(n)])
        if not on.any():
            continue
        m = cv2.dilate(on[lb].astype(np.uint8), np.ones((5, 5), np.uint8))
        top = np.percentile(q[(m > 0) & (q > 24)], 85)
        a = np.clip((q - 5) / max(0.62 * top, 60), 0, 1).astype(F) * m
        a = np.maximum(
            a, cv2.morphologyEx(a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) * 0.98
        )
        a = cv2.GaussianBlur(a, (0, 0), 0.7)
        D, B = np.array(o[t][z]).astype(F), np.array(b[z][..., :3]).astype(F)
        f = np.clip(B + (D - B) / np.maximum(a, 0.14)[..., None], 0, 255)
        r.append((x0, y0, np.rint(np.dstack([f * a[..., None], a * 255]) * g).astype(np.uint8)))
    return r


def one(a):
    S, t, box, gain = a
    cv2.setNumThreads(1)
    far = cut(S, t, box, gain)
    S = Path(S)
    o = np.load(S / "autumn/原片.npy", mmap_mode="r")
    b = np.load(S / "to_winter/中位.npy", mmap_mode="r")
    out = np.load(S / "to_winter/原叶.npy", mmap_mode="r+")
    d = cv2.GaussianBlur(np.array(o[t]), (0, 0), 0.8).astype(np.int16)
    e = np.array(b).astype(np.int16)
    w = d[..., 2] - d[..., 0]
    v = np.abs(d - e).max(2)
    m = ((v > 34) & (w > 44) & (w - (e[..., 2] - e[..., 0]) > 26)).astype(np.uint8)
    m[:Y] = 0
    m[992:2168, 672:2128] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m[740:1190, 2360:] = 0
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((7, 7), np.uint8)))
    l = lb.ravel()
    on = m.ravel() > 0
    cnt = np.maximum(np.bincount(l[on], minlength=n), 1)
    mean = lambda v: np.bincount(l[on], v.ravel()[on].astype(np.float64), minlength=n) / cnt
    tr = mean(np.load(S / "to_winter/树.npy")) > 0.4
    keep = (st[:, 4] > 420) & (
        ~tr
        | (mean(d[..., 1]) / np.maximum(mean(d[..., 2]), 1) < 0.68)
        & (st[:, 4] > 900)
        & ~((st[:, 0] > 2160) & (st[:, 1] > 1700))
    )
    keep[0] = False  # 树上闪动的碎叶不要，只留飞着的
    m = m * keep[lb]
    m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.ones((3, 3), np.uint8))
    out[t - T0] = cv2.GaussianBlur(m.astype(F) * 255, (0, 0), 1.1).astype(np.uint8)
    return far


if __name__ == "__main__":
    S = str(WORK)
    T = time.time()
    O = Path(S) / "to_winter"
    with ProcessPoolExecutor(12) as ex:
        np.save(O / "中位.npy", np.vstack(list(ex.map(med, [(S, a, min(a + 140, H)) for a in range(0, H, 140)]))))
        z = [q for r in ex.map(zones, [(S, K[i::12]) for i in range(12)]) for q in r]
        o = [k for i in range(12) for k in K[i::12]]
        np.save(O / "_z.npy", np.stack([z[o.index(k)] for k in K]))
        np.save(O / "远景.npy", np.vstack(list(ex.map(med2, [(S, y, min(y + 63, Y)) for y in range(0, Y, 63)]))))
        A = list(range(T0, T1, 4))
        np.save(O / "_b.npy", sum(ex.map(busy, [(S, A[i::12]) for i in range(12)])) > 0.34 * len(A))
        R = dict(ex.map(comps, [(S, t) for t in range(T0 - 12, T1)], chunksize=5))
        tr = tracks(R)
        box = {t: [] for t in range(T0 - 12, T1)}  # _b：一直在闪、在晃的地方
        for q in tr:
            ts = [t for t, _ in q]
            c = np.array([c for _, c in q])
            big = [cv2.dilate(c[:, i : i + 1].astype(F), np.ones((9, 1), np.uint8))[:, 0] for i in (2, 3)]
            for t in range(ts[0], ts[-1] + 1):
                box[t].append(
                    (
                        np.interp(t, ts, c[:, 0]),
                        np.interp(t, ts, c[:, 1]),
                        np.interp(t, ts, big[0]),
                        np.interp(t, ts, big[1]),
                    )
                )
            q.append([(t, len(box[t]) - 1) for t in range(ts[0], ts[-1] + 1)])
        fr = dict(zip(box, ex.map(inside, [(S, t, box[t]) for t in box], chunksize=6)))
        gain = {
            t: [1.0] * len(box[t]) for t in box
        }  # 枫叶吹走以后，飞到它那块地方的叶子会被切掉一截：快到之前就淡掉，出来以后再淡进来
        for q in tr:
            on = np.array([fr[t][i] > 0.985 or t < 140 for t, i in q[-1]], float)
            g = uniform_filter1d(minimum_filter1d(on, 9, mode="nearest"), 7, mode="nearest")
            t, i = q[-1][-1]
            x, y, w, h = box[t][i]
            if t < T1 - 1 and x - w / 2 > 14 and y + h / 2 < Y - 6:
                g = g * np.clip(np.arange(len(g))[::-1] / 6, 0, 1)
            for (t, i), v in zip(q[-1], g):
                gain[t][i] = float(v)
        np.lib.format.open_memmap(O / "原叶.npy", mode="w+", dtype=np.uint8, shape=(T1 - T0, H, W)).flush()
        c = list(ex.map(one, [(S, t, box[t], gain[t]) for t in range(T0, T1)], chunksize=6))
        o = np.empty(len(c), object)
        o[:] = c
        np.save(O / "远叶.npy", o, allow_pickle=True)
    [(O / f).unlink() for f in ("_z.npy", "_b.npy")]
    print(len(tr), "片：", " ".join(f"{q[0][0]}–{q[-2][0]}" for q in tr))
    print("每帧几片：", [len(v) for v in c[::12]], round(time.time() - T, 1), "秒")
