"""换衣服的交界：每一帧在花瓣盖实的地方里，找一条从她下巴底下到画面底的路，路右边是春装，左边还是冬装。

路只往左走，不回头；只有新旧两身画得不一样的地方才要求盖住。结果是「每个像素第几帧换」。

用法：python -m film.to_spring.change_clothes      写 work/to_spring/存/换装.npy，最后打印每一帧露出来多少。petal_storm.py 一改就要重算
"""

import time, os
from film.to_spring.scene import *
import numba
from film.to_spring.figure import H2, W2, REG as BODY

A0, A1 = 176, 242
KEEP = 2
STEP, FAR = 40.0, 85.0  # 后两个是一半大小时的像素


def one(t):
    """这一帧：新旧两身差多少（0–1），花瓣盖了多少（0–1），都缩到一半大小。"""
    g = thaw().girl
    a, b = g.two(t, True, True)
    q = np.abs(a - b).max(2)
    d = np.clip((cv2.dilate(q, np.ones((5, 5), np.uint8)) - 5) / 30, 0, 1)
    v = cv2.erode(thaw().sweep.cover(t, g.nod, BODY), np.ones((2 * KEEP + 1, 2 * KEEP + 1), np.uint8))
    r = lambda x: cv2.resize(x.astype(F), (W2 // 2, H2 // 2), interpolation=cv2.INTER_AREA)
    return r(d), r(v)


@numba.njit(cache=True)
def path(cost, line, prev, K):
    """从上到下一行一行走，每行最多横着挪 K，横着挪的那一段也要盖住；不许超过上一帧的路，一帧最多往左走 STEP，离花瓣那一带的中线不超过 FAR（太靠前会绕到她身外去，衣服一下子全变；太靠后会有一小块旧衣服留在那里）。"""
    h, w = cost.shape
    best = np.full((h, w), 1e9, np.float32)
    via = np.zeros((h, w), np.int16)
    P = np.zeros(w, np.float32)
    for y in range(h):
        s = np.float32(0.0)
        for x in range(w):
            s += cost[y, x]
            P[x] = s
        hi = min(prev[y], max(line[y] + FAR, prev[y] - STEP))
        lo = min(hi, max(prev[y] - STEP, line[y] - FAR))
        for x in range(w):
            if x > hi or x < lo:
                continue
            c = cost[y, x] + 0.0006 * abs(x - line[y])
            if y == 0:
                best[y, x] = c
                continue
            m = np.float32(1e9)
            k = 0
            for d in range(-K, K + 1):
                if not 0 <= x + d < w:
                    continue
                v = best[y - 1, x + d] + 0.004 * abs(d) + abs(P[x] - P[x + d])
                if v < m:
                    m = v
                    k = d
            best[y, x] = m + c
            via[y, x] = k
    out = np.empty(h, np.float32)
    x = 0
    for i in range(w):
        if best[h - 1, i] < best[h - 1, x]:
            x = i
    for y in range(h - 1, -1, -1):
        out[y] = x
        x = x + via[y, x]
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    ts = list(range(A0, A1))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 8))) as ex:
        R = list(ex.map(one, ts, chunksize=2))
    h, w = H2 // 2, W2 // 2
    y = (np.arange(h) + 0.5) * 2 + BODY[0].start
    prev = np.full(h, w - 1, np.float32)
    t1 = np.full((h, w), 999.0, F)
    X = np.arange(w)[None]
    bad = {}
    sw = Sweep()
    for t, (d, v) in zip(ts, R):
        line = np.clip((sw.edge(t, y) - BODY[1].start) / 2, -400, w + 400)
        hole = d * (1 - v)
        full = cv2.boxFilter(hole, -1, (3, 1))
        if line.min() > w - 1 + 60:
            continue
        q = path(full.astype(np.float32), line.astype(np.float32), prev, 16)
        now = X >= q[:, None]
        now |= q[:, None] <= 0
        t1[(t1 == 999) & now] = t
        yy = np.arange(h)
        xi = np.clip(q.astype(int), 0, w - 1)
        e = hole[yy, xi]
        bad[t] = (
            round(float(e.sum() * 2), 1),
            int(BODY[0].start + 2 * np.argmax(e)),
            int(BODY[1].start + 2 * xi[np.argmax(e)]),
        )
        prev = np.minimum(prev, q)
    left = t1 == 999
    t1[left] = A1
    D = np.max([d for d, _ in R], 0)
    print("没轮到换的（按最后一帧算）", int((left & (D > 0.1)).sum()), "点")
    p = OUT / "存/换装.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(".tmp.npy")
    np.save(q, cv2.resize(t1, (W2, H2), interpolation=cv2.INTER_NEAREST).astype(F))
    q.replace(p)
    print("交界露出来的长度（像素，最宽处在哪）", {t: v for t, v in bad.items() if v[0] > 1.5})
    print(round(time.time() - t0), "秒")
