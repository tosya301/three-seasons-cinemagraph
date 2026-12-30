"""冬：逐帧合成。只用仓库里的素材就能跑，不需要原片。

夜景底图 + 会闪的海面 → 远处和中间的雪 → 右边长头发、左边长头发、身体、围巾、耳侧那缕头发 → 身前的雪 → 镜头前虚焦的树枝和枝上慢慢亮灭的小灯 → 最近的雪。

用法：python -m film.winter.prepare                先把图和海面放进 work/winter/
      python -m film.winter.scene 静帧 0 230 610    几张静帧，写到 work/winter/预览/
      python -m film.winter.scene 视频 冬夜.mp4 [宽=1440]      边渲边压，不存中间帧
      python -m film.winter.scene 全片              写 work/winter/成片.npy（整幅，15 GB），接整片时用
"""

import cv2, numpy as np, sys, os, time
from pathlib import Path
from film.winter import night_light as 夜光
from film.common import strands as 发丝
from film.winter import bokeh as 灯斑
from film.common.motion import *
from film.winter.motion import Winter
from film.common.face import Face, TX0, TY0, TX1, TY1
from film.common.strands import Strands
from film.common.locks import Locks, ORDER, split
from film.winter.snow import Snow
from film.common.files import WINTER, figure, write

F = np.float32
N, W, H = 840, 2880, 2168
W2, H2 = (RX1 - RX0) * 2, (RY1 - RY0) * 2
HAIR = (*ORDER, "中", "丝")
SEA = (744, 1840)
TOP = 664
T2 = 2 * np.pi
REG = np.s_[RY0 * 2 : RY1 * 2, RX0 * 2 : RX1 * 2]
FACE = np.s_[TY0:TY1, TX0:TX1]
# 底图里画死的雪点（悬在半空的），抹掉：中心、半径；最后一个数是从上面几个像素处搬（灯柱上那颗）
DOTS = [
    (667, 1364, 15, 36), (941, 1406, 16, 0), (926, 1446, 14, 0), (2314, 1565, 10, 0), (2322, 1728, 14, 0),
    (2236, 1732, 13, 0), (1836, 1820, 15, 0), (2331, 1831, 13, 0), (1899, 1832, 14, 0), (2409, 1836, 13, 0),
    (1168, 1840, 11, 0), (2765, 1908, 16, 0), (1003, 1996, 17, 0), (169, 2093, 12, 0), (1203, 2135, 11, 0),
    (1083, 1240, 9, 0)
]
POST = [
    [(212, 1640), (236, 1604), (700, 1598), (752, 1640), (748, 1710), (742, 2168), (200, 2168)],
    [(736, 1978), (1892, 2078), (1892, 2168), (736, 2168)],
    [(1880, 1968), (1905, 1955), (2440, 1958), (2496, 2010), (2496, 2168), (1880, 2168)],
    [(0, 1945), (204, 1950), (204, 2042), (0, 2036)],
]


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def box_of(a, pad):
    y, x = np.where(a > 0)
    x0, x1, y0, y1 = (
        x.min() / 4 + 400 - pad[0],
        x.max() / 4 + 400 + pad[1],
        y.min() / 4 + 480 - pad[2],
        y.max() / 4 + 480 + pad[3],
    )
    return max(RX0, int(x0)), max(RY0, int(y0)), min(RX1, int(np.ceil(x1))), min(RY1, int(np.ceil(y1)))


class Scene:
    def __init__(s, S, q=4):
        s.q, S = q, Path(S)
        s.M = Winter()
        s.hair = Strands(s.M)
        s.locks = Locks(s.M, s.hair)
        s.snow = Snow(s.M.风)
        发丝.PAL = 夜光.palette(发丝.PAL)
        s.plate(S)
        old = figure("秋")
        r = split(old["右"])
        r["中"], r["丝"] = old["中"], old["丝"]
        s.tex = {n: 夜光.shade(r[n], 夜光.gain(r[n])) for n in HAIR}
        s.F = Face()
        s.memo = (None, None)
        a, b = figure("冬浅"), figure("冬深")  # 外套和围巾是深绿那套；脸和耳侧那缕头发两套共用，从浅绿那套取
        s.fa, s.fg = a["身"][FACE][..., 3:].copy(), 夜光.gain(a["身"], True)[FACE]
        s.tex["侧发"] = 夜光.shade(a["侧发"], 夜光.gain(a["侧发"]))
        s.tex["身"] = 夜光.shade(b["身"], 夜光.gain(b["身"], True))
        s.tex["围巾"] = 夜光.shade(b["围巾"], 夜光.gain(b["围巾"]))
        s.box = {
            **{n: box_of(s.tex[n][..., 3], (36, 14, 14, 16)) for n in HAIR},
            "身": box_of(s.tex["身"][..., 3], (18, 12, 14, 12)),
            "围巾": box_of(s.tex["围巾"][..., 3], (30, 18, 10, 14)),
            "侧发": box_of(s.tex["侧发"][..., 3], (12, 12, 12, 12)),
        }

    def plate(s, S):
        """底图：抹掉画死的雪点，把上面虚焦的树枝单独拆出来。"""
        p = np.array(np.load(S / "空背景.npy", mmap_mode="r"))
        a = np.array(np.load(S / "夜景.npy", mmap_mode="r")[:TOP])
        s.sea = np.load(S / "海.npy", mmap_mode="r")
        s.fix = []
        for x, y, r, up in DOTS:
            e = r + 22
            z = np.s_[y - e : min(y + e, H), max(x - e, 0) : x + e]
            m = np.zeros((H, W), np.uint8)[z]
            cv2.circle(m, (x - z[1].start, y - z[0].start), r, 1, -1)
            v = np.ascontiguousarray(p[z])
            n = np.array(p[y - e - up : min(y + e, H) - up, z[1]]) if up else cv2.inpaint(v, m, 5, cv2.INPAINT_TELEA)
            w = cv2.GaussianBlur(m.astype(F), (0, 0), 1.6)[..., None] if up else m[..., None]
            p[z] = np.rint(v * (1 - w) + n * w).astype(np.uint8)
            s.fix.append((z, p[z].copy()))
        s.P = p
        s.cover = np.zeros((H, W), np.uint8)
        for q in POST:
            cv2.fillPoly(s.cover, [np.int32(q)], 1)
        s.cover = cv2.GaussianBlur(s.cover.astype(F), (0, 0), 2)
        d = np.abs(cv2.GaussianBlur(a, (0, 0), 1.2).astype(F) - cv2.GaussianBlur(p[:TOP], (0, 0), 1.2).astype(F)).max(
            2
        )
        m = (d > 7).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m)
        m = np.r_[False, st[1:, 4] > 900][lb].astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        n, lb, st, _ = cv2.connectedComponentsWithStats(m)
        m = (np.r_[False, (st[1:, 1] < 420) & (st[1:, 4] > 2500)][lb]).astype(np.uint8)
        m[600:] = 0
        s.ba = cv2.GaussianBlur(
            cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(F), (0, 0), 3.0
        )
        q = p[:TOP].astype(int)
        n, lb, st, _ = cv2.connectedComponentsWithStats(
            ((q[..., 2] - q[..., 0] > -4) & (q.max(2) > 78)).astype(np.uint8)
        )
        hit = np.unique(lb[s.ba > 0.03])
        hit = [i for i in hit if i and 12 < st[i, 4] < 3000]
        m = cv2.dilate(np.isin(lb, hit).astype(np.uint8), np.ones((9, 9), np.uint8))
        p[:TOP] = cv2.inpaint(np.ascontiguousarray(p[:TOP]), m, 6, cv2.INPAINT_TELEA)
        a = cv2.inpaint(a, m, 6, cv2.INPAINT_TELEA)
        s.gone = len(hit)
        s.ba0, s.bc0 = s.ba, a.astype(F)
        s.ba, s.bc = 灯斑.clear(
            s.ba0, s.bc0, p[:TOP]
        )  # 树枝：蒙版、颜色。正好压在树枝边上的几盏小窗灯去掉，不然树枝一晃会出重影。ba0、bc0 还带着画死的五颗光斑，只有 to_spring 量颜色时用
        X, Y = np.meshgrid(np.arange(W, dtype=F), np.arange(TOP, dtype=F))
        s.BX, s.BY = X, Y
        right = sm(1500, 1950, X)
        s.bw = (1 - right) * np.clip(Y / 330, 0, 1.3) ** 1.2 + right * np.clip(
            np.hypot(X - 2720, Y + 40) / 900, 0, 1.3
        ) ** 1.3 * np.clip(Y / 60, 0, 1)

    def branches(s, im, t):
        """镜头前的树枝：根在画面外，越往梢晃得越多。"""
        p = T2 * t / N
        f = float(np.interp((t - 4) % N, np.arange(N + 1), np.r_[s.M.风, s.M.风[0]]))
        X = s.BX
        dx = s.bw * (
            -15 * f + 2.0 * np.sin(5 * p + X * 0.0035) + 1.0 * np.sin(11 * p + X * 0.008 + 1.0) * (0.6 + 1.2 * f)
        )
        dy = s.bw * (
            4.5 * f + 1.5 * np.sin(4 * p + X * 0.003 + 1.3) + 0.8 * np.sin(9 * p - X * 0.006 + 0.4) * (0.6 + 1.2 * f)
        )
        mx, my = (X - dx).astype(F), (s.BY - dy).astype(F)
        a = cv2.remap(s.ba, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None]
        c = cv2.remap(s.bc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        im[:TOP] = np.rint(im[:TOP] * (1 - a) + c * a).astype(np.uint8)
        灯斑.draw(im, t, dx, dy)

    def back(s, t):
        """人物身后的一切。"""
        f = s.P.copy()
        f[SEA[0] : SEA[1]] = s.sea[t % N]
        for z, v in s.fix:
            f[z] = v
        s.snow.draw(f, t, ("远",), s.cover)
        s.snow.draw(f, t, ("中",))
        return f

    def face(s, t):
        M = s.M
        k = (float(M.eye[t]), float(M.wide[t]), float(M.omouth[t]), float(M.smile[t]), *map(float, M.gaze[t]))
        if k != s.memo[0]:
            v = 夜光.shade(np.dstack([s.F.draw(*k), np.full(s.fa.shape[:2], 255, np.uint8)]), s.fg)[..., :3]
            s.memo = (k, np.clip(np.rint(夜光.nose(v)), 0, 255).astype(np.uint8))
        return s.memo[1]

    def put(s, c, tex, m, b):
        q = s.q
        v = cv2.remap(
            tex, *m, cv2.INTER_LINEAR if q > 2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        if q > 2:
            v = cv2.resize(v, None, fx=2 / q, fy=2 / q, interpolation=cv2.INTER_AREA)
        v = v.astype(F)
        a = v[..., 3:] / 255
        z = np.s_[(b[1] - RY0) * 2 : (b[3] - RY0) * 2, (b[0] - RX0) * 2 : (b[2] - RX0) * 2]
        c[z] = c[z] * (1 - a) + np.minimum(v[..., :3], v[..., 3:])

    def frame(s, t):
        f = s.back(t)
        M = s.M
        fl = M.fields(t)
        lk = s.locks.fields(t)
        mv = {**{n: fl["右"] + lk[n] for n in ORDER}, "丝": fl["丝"] + lk["丝"]}
        mv["中"] = mv["丝"] + (mv["主"] - mv["丝"]) * M.wm[..., None]
        mv["身"] = mv["侧发"] = fl["主体"]
        mv["围巾"] = fl["围巾"]
        inv = {n: invert(v) for n, v in mv.items() if n != "侧发"}
        inv["侧发"] = inv["身"]
        mp = {n: maps(inv[n], *s.box[n], s.q, 400, 480, 4) for n in s.box}
        B = fl["主体"]
        root = lambda x, y: (
            2
            * cv2.remap(
                B, F([[((672 + x) / 2 - GX[0]) / STEP]]), F([[((992 + y) / 2 - GY[0]) / STEP]]), cv2.INTER_LINEAR
            )[0, 0]
        )
        c = f[REG].astype(F)
        for n in HAIR:
            s.put(c, s.tex[n], mp[n], s.box[n])
        v = s.hair.draw(t, root)
        a = v[..., 3:] / 255
        c = c * (1 - a) + np.minimum(v[..., :3], v[..., 3:])
        fc = s.face(t)
        on = s.fa > 250
        x = s.tex["身"]
        x[FACE][..., :3] = np.where(on, fc, x[FACE][..., :3])
        for n in ("身", "围巾", "侧发"):
            s.put(c, s.tex[n], mp[n], s.box[n])
        f[REG] = np.clip(np.rint(c), 0, 255).astype(np.uint8)
        s.snow.draw(f, t, ("前",))
        s.branches(f, t)
        s.snow.draw(f, t, ("近",))
        return f


_SC = {}


def scene(S, q):
    cv2.setNumThreads(1)
    if q not in _SC:
        _SC[q] = Scene(S, q)
    return _SC[q]


def work(a):
    S, ts, q = a
    sc = scene(S, q)
    O = np.load(Path(S) / "成片.npy", mmap_mode="r+")
    for t in ts:
        O[t] = sc.frame(t)
    return len(ts)


def still(a):
    S, t = a
    write(WINTER / f"预览/{t:03d}.jpg", scene(S, int(os.environ.get("Q", 4))).frame(t))
    return t


def shot(a):
    S, t = a
    return scene(S, 4).frame(t).tobytes()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor

    S = str(WINTER)
    T = time.time()
    if sys.argv[1] == "静帧":
        ts = list(map(int, sys.argv[2:]))
        with ProcessPoolExecutor(min(len(ts), 12)) as ex:
            print(list(ex.map(still, [(S, t) for t in ts])), round(time.time() - T), "秒")
    elif sys.argv[1] == "视频":
        from film.common.video import export

        w = int(sys.argv[3]) if len(sys.argv) > 3 else 1440
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 8))) as ex:
            it = ex.map(shot, [(S, t) for t in range(N)], chunksize=4)
            n = export([sys.argv[2]], [w], (np.frombuffer(v, np.uint8).reshape(H, W, 3) for v in it), (W, H))
        print(sys.argv[2], n, "帧", round(time.time() - T), "秒")
    else:
        q = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        np.lib.format.open_memmap(f"{S}/成片.npy", mode="w+", dtype=np.uint8, shape=(N, H, W, 3)).flush()
        with ProcessPoolExecutor(15) as ex:
            print(sum(ex.map(work, [(S, range(i, N, 60), q) for i in range(60)])), "帧", round(time.time() - T), "秒")
