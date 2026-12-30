"""秋天那 14 秒的结尾怎么接回第 0 帧（也就是怎么进「入冬」）。

原片的树在接口两边是连着动的，首尾只差一点压缩画质（第 0 帧的线条更锐、边更深）。最后 K 帧照常动，只把这点画质差跟着树的摆动慢慢加进去，没有一样东西停下来。
不能用「慢慢换成第 0 帧那张不动的画面」：树、海面、光点会跟着一起减速、停住，再突然全速动起来，接到下一段时一眼就看得出来。
人物那一块：先取擦干净的背景，和外面一起修好，再用秋天自己的合成把人画上去。

用法：python -m film.to_winter.loop_tail      写 work/to_winter/秋尾.npy（第 840 − K … 839 帧，整幅，人已经合好，路灯还没换）
"""

import time

import cv2, numpy as np
from film.common.files import TO_WINTER, WORK

F = np.float32
N, W, H, K = 840, 2880, 2168, 40
REG = np.s_[992:2168, 672:2128]
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def flow(a, b, blur=6):
    """a 上每一点在 b 里的哪里：缩一半算，再抹匀，只要树怎么成片地挪，不要单颗光点的亮灭。"""
    g = lambda v: cv2.cvtColor(
        cv2.resize(np.ascontiguousarray(v), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(a), g(b), None)
    return cv2.resize(G(f, blur), (W, H), interpolation=cv2.INTER_LINEAR) * 2


_XY = []


def warp(v, f):
    if not _XY:
        _XY[:] = np.meshgrid(np.arange(W, dtype=F), np.arange(H, dtype=F))
    return cv2.remap(
        np.ascontiguousarray(v),
        _XY[0] + f[..., 0],
        _XY[1] + f[..., 1],
        cv2.INTER_LINEAR if v.dtype == F else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def scene(S):
    """秋天自己的合成。"""
    global _SC
    if "_SC" not in globals():
        cv2.setNumThreads(1)
        from film.autumn import scene as autumn_scene

        _SC = autumn_scene.Scene(S / "autumn")
    return _SC


def clean(a):
    """第 t 帧没有人的整幅背景。"""
    S, t = a
    s = scene(S)
    v = np.array(s.src[t])
    bg = s.cache[0][0] if t == 0 else np.clip(np.rint(s.plate(t, dbg=True)[0]), 0, 255)
    v[REG] = bg
    return v


def fix(a):
    """第 t 帧：照常动的背景 + 一部分画质差，再把人合上去。返回整幅。"""
    S, t, c, last, first, R = a
    w = float(sm(N - K - 1, N, t))
    g = flow(c, first)
    r = warp(R, g)
    e = np.abs(G(c.astype(F), 1.0) - G(warp(last, flow(c, last)), 1.0)).max(2)
    r *= (1 - sm(12, 34, G(cv2.dilate(e, np.ones((13, 13), np.uint8)), 2.0)))[
        ..., None
    ]  # 这一帧和最后一帧对不上的地方（光点还没亮、已经灭了）连同它的边都不加，不然会先冒出一圈淡淡的轮廓
    v = np.clip(np.rint(c + w * r), 0, 255).astype(np.uint8)
    s = scene(S)
    s.cache = [{t: v[REG]}, s.cache[1]]
    v[REG] = s.frame(t)
    return t, v


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    S = WORK
    T0 = time.time()
    ts = list(range(N - K, N))
    with ProcessPoolExecutor(12) as ex:
        c = dict(zip([0] + ts, ex.map(clean, [(S, t) for t in [0] + ts])))
        last, first = c[N - 1], c[0]
        R = first.astype(F) - warp(last, flow(first, last)).astype(F)
        print("首尾的画质差：平均", np.abs(R).mean().round(2), "级；背景擦好", round(time.time() - T0), "秒")
        o = np.lib.format.open_memmap(TO_WINTER / "秋尾.npy", mode="w+", dtype=np.uint8, shape=(K, H, W, 3))
        for t, v in ex.map(fix, [(S, t, c[t], last, first, R) for t in ts]):
            o[t - N + K] = v
    print("写好最后", K, "帧", round(time.time() - T0), "秒")
