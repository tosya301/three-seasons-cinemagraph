"""换衣服那一阵花瓣怎么排。

身前那几十片从随机开始，一片一片地换位置、角度、快慢，换了更好就留下。好不好看三件事：每一帧都能从下巴到画面底走出一条被花瓣盖住的路（新旧衣服的交界就藏在那里）；三片以上叠在一起的地方越少越好；一小块里不能全是花瓣，得留出看见衣服和背景的缝。
排好以后再分颜色：挨着、叠着的几片尽量一深一浅。结果写进 arranged_petals.json，渲染只读这个文件。

用法：python -m film.to_spring.arrange_petals [几片=48] [每个进程跑多少秒=45]
"""

import sys, os, time, json
from pathlib import Path

ARG = sys.argv[1:]
from film.to_spring.scene import *
import numba
from film.to_spring.petal_storm import Sweep
from film.to_spring.petal_mesh import mesh, turn, rim
from film.to_spring.figure import REG as BODY

T2 = 2 * np.pi
A0, A1, ST, Q = 178, 238, 2, 8
TS = np.arange(A0, A1, ST)
BH, BW = 1176 // Q, 1456 // Q
CORE, SEC = int(ARG[0]) if ARG else 48, float(ARG[1]) if len(ARG) > 1 else 45.0
CHIN = 12


def two(t):
    """这一帧新旧两身哪里不一样（0–1），缩到八分之一。"""
    g = thaw().girl
    a, b = g.two(int(t), True, True)
    q = np.abs(a - b).max(2)
    return cv2.resize(
        np.clip((cv2.dilate(q, np.ones((5, 5), np.uint8)) - 5) / 30, 0, 1).astype(F),
        (BW, BH),
        interpolation=cv2.INTER_AREA,
    ), g.nod.copy()


@numba.njit(cache=True, fastmath=True)
def expose(D, cnt, line, K, FAR, STEP, out):
    """每一帧从上走到下，露在外面最少的那条路露出多少（一格 8 像素）。横着挪的那段也算。规矩和 change_clothes.py 一样：只往左走，一次最多走 STEP，离那一带的中线不超过 FAR。"""
    nt, h, w = D.shape
    best = np.empty((h, w), np.float32)
    via = np.empty((h, w), np.int16)
    P = np.empty(w, np.float32)
    prev = np.full(h, np.float32(w - 1))
    for t in range(nt):
        best[:] = 1e9
        for y in range(h):
            hi = int(max(min(prev[y], max(line[t, y] + FAR, prev[y] - STEP)), 0))
            lo = int(max(min(max(prev[y] - STEP, line[t, y] - FAR), hi), 0))
            s = np.float32(0.0)
            for x in range(w):
                s += D[t, y, x] if cnt[t, y, x] == 0 else 0.0
                P[x] = s
            for x in range(lo, hi + 1):
                c = P[x] - (P[x - 1] if x else 0.0) + 0.0015 * abs(x - line[t, y])
                if y == 0:
                    best[y, x] = c
                    continue
                m = np.float32(1e9)
                k = 0
                for d in range(max(-K, -x), min(K + 1, w - x)):
                    v = best[y - 1, x + d] + abs(P[x] - P[x + d]) + 0.004 * abs(d)
                    if v < m:
                        m = v
                        k = d
                best[y, x] = m + c
                via[y, x] = k
        x = int(np.argmin(best[h - 1]))
        out[t] = best[h - 1, x]
        for y in range(h - 1, -1, -1):
            prev[y] = min(prev[y], x)
            if y:
                x += via[y, x]
    return out


def stamp(o):
    """这一片在每一帧盖实了的格子：(第几帧, y0, x0, 小块)。边上虚的、顺着风糊开的那几个像素不算。"""
    P = rim(o["mesh"][0])
    u = TS - Sweep.TC
    x, y = Sweep.way(o, TS)
    r = []
    for i in range(len(TS)):
        q = (P @ turn(*(a + w * u[i] for a, w in zip(o["a0"], o["w"]))).T)[:, :2] * o["L"]
        g = np.array([6.5, 2.5]) + 1.5 * o["blur"]
        q = np.sign(q) * np.maximum(np.abs(q) - g, 0)
        q = (q + [x[i] - BODY[1].start, y[i] - BODY[0].start]) / Q
        a, b = np.floor(q.min(0)).astype(int), np.ceil(q.max(0)).astype(int) + 1
        a0, b0, a1, b1 = max(a[0], 0), max(a[1], 0), min(b[0], BW), min(b[1], BH)
        if a1 <= a0 or b1 <= b0:
            continue
        m = np.zeros((b1 - b0, a1 - a0), np.uint8)
        cv2.fillPoly(m, [np.int32(np.rint((q - [a0, b0] - 0.5) * 16))], 1, cv2.LINE_8, 4)
        r.append((i, b0, a0, m))
    return r


def hits(o):
    if o["row"]:
        return False
    t = np.arange(Sweep.T0, Sweep.T1 + 1)
    x, y = Sweep.way(o, t)
    d = o["L"] * 0.56 + o["blur"] * 1.6
    b = Sweep.BOX
    return bool(((x > b[0] - d) & (x < b[2] + d) & (y > b[1] - d) & (y < b[3] + d * 0.80)).any())


def bend(r, flat=1.0):
    return [
        float(r.choice([-1, 1], p=[0.35, 0.65]) * r.uniform(0.4, 1.4) * flat),
        float(r.uniform(1.0, 2.6) * flat),
        float(r.uniform(-0.7, 0.7) * flat),
    ]


def core(r, row=False, near=None):
    """随机一片。near：在这一片附近改一改。"""
    sg = lambda: r.choice([-1.0, 1.0])
    if near is not None and r.random() < 0.6:
        o = dict(near)
        k = r.random()
        o["a0"], o["w"] = list(near["a0"]), list(near["w"])
        if k < 0.45:
            o["off"] += r.normal(0, 40)
            o["y"] += r.normal(0, 40) * (0.3 if row else 1)
        elif k < 0.75:
            j = r.integers(3)
            o["a0"][j] += r.normal(0, 0.7)
            o["w"][j] *= r.uniform(0.6, 1.4)
        else:
            o["dv"] = float(np.clip(o["dv"] + r.normal(0, 0.05), -0.17, 0.17))
            o["vy"] += r.normal(0, 0.8) * (0.3 if row else 1)
        o["off"] = float(np.clip(o["off"], -270, 270))
        o["y"] = float(np.clip(o["y"], 1386, 1462 if row else 2230))
        return o
    if row:
        L = r.uniform(34, 58)
        return dict(
            off=float(r.normal(0, 90)),
            y=float(r.uniform(1390, 1462)),
            L=float(L),
            dv=float(r.uniform(-0.10, 0.10)),
            vy=float(r.uniform(-0.25, 0.4)),
            am=float(r.uniform(2, 7)),
            om=float(r.uniform(0.06, 0.13)),
            ph=float(r.uniform(0, T2)),
            ax=float(r.uniform(2, 7)),
            a0=[float(v) for v in r.uniform(-1, 1, 3) * [0.9, 0.5, 3.1]],
            w=[
                float(sg() * r.uniform(0.02, 0.06)),
                float(sg() * r.uniform(0.005, 0.03)),
                float(sg() * r.uniform(0.01, 0.05)),
            ],
            blur=0.0,
            row=True,
            bend=bend(r, 0.8),
        )
    L = float(np.clip(np.exp(r.normal(4.44, 0.28)), 50, 140))
    return dict(
        off=float(np.clip(r.normal(0, 115), -270, 270)),
        y=float(r.uniform(1400, 2220)),
        L=L,
        dv=float(r.uniform(-0.14, 0.14)),
        vy=float(r.uniform(-2.6, 3.4)),
        am=float(r.uniform(4, 18)),
        om=float(r.uniform(0.05, 0.12)),
        ph=float(r.uniform(0, T2)),
        ax=float(r.uniform(3, 14)),
        a0=[float(v) for v in r.uniform(-1, 1, 3) * [1.2, 0.7, 3.1]],
        w=[
            float(sg() * r.uniform(0.028, 0.085)),
            float(sg() * r.uniform(0.006, 0.045)),
            float(sg() * r.uniform(0.010, 0.050)),
        ],
        blur=float(r.uniform(2.0, 4.2)) if L > 116 else 0.0,
        row=False,
        bend=bend(r),
    )


def mk(o):
    return dict(o, mesh=mesh(1.0, *o["bend"], 4, 4))


def climb(a):
    seed, sec = a
    r = np.random.default_rng(seed)
    D = np.load(OUT / "存/两身.npy")
    nt = len(TS)
    y = (np.arange(BH) + 0.5) * Q + BODY[0].start
    line = np.stack([(Sweep.edge(t, y) - BODY[1].start) / Q for t in TS]).astype(F)
    on = np.array([(l > -30).any() and (l < BW + 30).any() for l in line])
    it = []
    while len(it) < CORE + CHIN:
        o = mk(core(r, len(it) < CHIN))
        if not hits(o):
            it.append(o)
    cnt = np.zeros((nt, BH, BW), np.int16)
    st = [stamp(o) for o in it]

    def put(s, k):
        for i, b, x, m in s:
            cnt[i, b : b + m.shape[0], x : x + m.shape[1]] += k * m.astype(np.int16)

    for s in st:
        put(s, 1)
    np.ones((9, 9), F) / 81
    e = np.empty(nt, F)

    def cost():
        expose(D, cnt, line, 6, 85 / 4, 10.0 * ST, e)
        x = e * on
        v = (cnt[::3] > 0).astype(F)
        full = sum(float(np.maximum(cv2.boxFilter(f, -1, (25, 25))[::4, ::4] - 0.60, 0).sum()) for f in v)
        return (
            float((x + x * x / 5).sum())
            + 0.016 * float(np.maximum(cnt - 2, 0).sum())
            + 0.0022 * float((cnt == 2).sum())
            + 0.45 * full
        )

    best = cost()
    n = 0
    t0 = time.time()
    first = best
    while time.time() - t0 < sec:
        i = (
            int(r.integers(len(it)))
            if r.random() < 0.6
            else int(r.integers(CHIN))
            if r.random() < 0.3
            else int(r.integers(CHIN, len(it)))
        )
        o = core(r, it[i]["row"], it[i])
        o = mk(o)
        if hits(o):
            continue
        s = stamp(o)
        put(st[i], -1)
        put(s, 1)
        c = cost()
        n += 1
        T_ = 0.6 * max(1 - (time.time() - t0) / sec / 0.75, 0)
        if c < best or r.random() < np.exp(-(c - best) / max(T_, 1e-6)):
            best = c
            it[i], st[i] = o, s
        else:
            put(s, -1)
            put(st[i], 1)
    cost()
    cov = [
        round(
            float(
                (cnt[i] > 0)[
                    max(int((1400 - 992) / Q), 0) :, max(int(line[i].mean()) - 22, 0) : int(line[i].mean()) + 22
                ].mean()
            ),
            2,
        )
        for i in range(10, nt - 6, 5)
        if 22 < line[i].mean() < BW - 22
    ]
    return (
        best,
        first,
        n,
        (e * on * Q).round().astype(int).tolist(),
        cov,
        int(np.maximum(cnt - 2, 0).sum()),
        [{k: v for k, v in o.items() if k != "mesh"} for o in it],
    )


def loose(r, it, n=150):
    """四周零散的，越远越稀，大小差得开；每片试几个地方，挑和别人叠得最少的。会碰到脸的从她身后过。"""
    q = []
    cnt = np.zeros((len(TS), BH, BW), np.int16)
    for o in it:
        for i, b, x, m in stamp(mk(o)):
            cnt[i, b : b + m.shape[0], x : x + m.shape[1]] += m
    for _ in range(n):
        c = [scatter(r) for _ in range(7)]
        st = [stamp(mk(o)) for o in c]
        k = int(
            np.argmin(
                [
                    sum(float((cnt[i, b : b + m.shape[0], x : x + m.shape[1]] * m).sum()) for i, b, x, m in s)
                    / max(o["L"], 1)
                    for s, o in zip(st, c)
                ]
            )
        )
        q.append(c[k])
        for i, b, x, m in st[k]:
            cnt[i, b : b + m.shape[0], x : x + m.shape[1]] += m
    return q


def scatter(r):
    q = []
    sg = lambda: r.choice([-1.0, 1.0])
    for i in range(1):
        big = r.random() < 0.16
        L = float(r.uniform(62, 104) if big else np.clip(np.exp(r.normal(3.42, 0.34)), 15, 58))
        y = float(np.clip(r.normal(1690, 430), 700, 2330))
        o = dict(
            off=float(r.normal(50, 230 if r.random() < 0.5 else 470) + (y - 1700) * 0.25),
            y=y,
            L=L,
            dv=float(r.uniform(-0.30, 0.30)),
            vy=float(r.uniform(-3.2, 5.0)),
            am=float(r.uniform(5, 26)),
            om=float(r.uniform(0.05, 0.13)),
            ph=float(r.uniform(0, T2)),
            ax=float(r.uniform(4, 20)),
            a0=[float(v) for v in r.uniform(-1, 1, 3) * [3.1, 0.8, 3.1]],
            w=[
                float(sg() * r.uniform(0.05, 0.15)),
                float(sg() * r.uniform(0.01, 0.07)),
                float(sg() * r.uniform(0.012, 0.065)),
            ],
            blur=0.0,
            row=False,
            bend=bend(r),
            rear=bool(r.random() < 0.35),
        )
        u, e = Sweep.TC - Sweep.T0, L * 1.2 + 14
        o["dv"] = max(
            o["dv"],
            (W + e - Sweep.XC - o["off"] - Sweep.SL * (y - 1750)) / (Sweep.V * u) - 1,
            (Sweep.XC + o["off"] + Sweep.SL * (y - 1750) + e) / (Sweep.V * (Sweep.T1 - Sweep.TC)) - 1,
        )  # 从画面外进来，到画面外去
        o["rear"] = o["rear"] or hits(o)
        q.append(o)
    return q[0]


def paint_order(it, r):
    """分颜色：叠得多的几片，深浅错开。"""
    pool = ["白"] * 30 + ["粉"] * 32 + ["玫"] * 22 + ["影"] * 16
    tone = {"白": 0.0, "粉": 1.0, "玫": 2.2, "影": 3.1}
    st = [stamp(mk(o)) for o in it]
    bx = [{s[0]: s for s in q} for q in st]
    n = len(it)
    near = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            for k in bx[i].keys() & bx[j].keys():
                a, b = bx[i][k], bx[j][k]
                h = min(a[1] + a[3].shape[0], b[1] + b[3].shape[0]) - max(a[1], b[1])
                w = min(a[2] + a[3].shape[1], b[2] + b[3].shape[1]) - max(a[2], b[2])
                if h > -1 and w > -1:
                    near[i, j] += (h + 1) * (w + 1)
                    near[j, i] = near[i, j]
    ink = [pool[int(k)] for k in np.linspace(0, len(pool) - 1, n)]
    r.shuffle(ink)
    bad = lambda: sum(near[i, j] * max(1.6 - abs(tone[ink[i]] - tone[ink[j]]), 0) for i in range(n) for j in range(i))
    b = bad()
    for _ in range(2600):
        i, j = r.integers(n, size=2)
        if ink[i] == ink[j]:
            continue
        ink[i], ink[j] = ink[j], ink[i]
        c = bad()
        if c < b:
            b = c
        else:
            ink[i], ink[j] = ink[j], ink[i]
    for o, k in zip(it, ink):
        o["ink"] = k
    return it


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    p = OUT / "存/两身.npy"
    J = int(os.environ.get("JOBS", 8))
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(J) as ex:
            R = list(ex.map(two, TS))
            np.save(p, np.stack([a for a, _ in R]))
            print("下巴挪了", R[0][1].round(1), R[-1][1].round(1), round(time.time() - t0), "秒")
    with ProcessPoolExecutor(J) as ex:
        R = sorted(ex.map(climb, [(s, SEC) for s in range(J)]), key=lambda q: q[0])
    for c, f, n, e, cov, tri, _ in R[:3]:
        print(
            round(f), "→", round(c, 1), n, "次；每两帧露出多少像素", e, "；那一带盖住几成", cov, "；叠三层的格子", tri
        )
    r = np.random.default_rng(6)
    it = [dict(o, rear=False) for o in R[0][-1]]
    it += loose(r, it)
    it = paint_order(it, r)
    rd = lambda v: [rd(x) for x in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v
    Path(__file__).with_name("arranged_petals.json").write_text(
        "[\n" + ",\n".join(json.dumps({k: rd(v) for k, v in o.items()}, ensure_ascii=False) for o in it) + "\n]\n"
    )
    print(len(it), "片，", round(time.time() - t0), "秒")
