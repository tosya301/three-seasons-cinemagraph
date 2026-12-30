"""春：逐帧合成。从后往前：

清晨的空背景 → 会闪的海面 → 会摇的树 → 远处、中间的飘花 → 右边长头发、左边长头发、后发、开衫、头、胸前那缕侧发 → 落在她身上的花瓣 → 身前的飘花 → 镜头前虚焦的樱花枝 → 最近那几片虚的花瓣
每一层怎么动见 motion.py，脸见 face.py，花瓣见 petals.py，花枝见 blossoms.py，海见 sea.py，树见 trees.py。

用法：python -m film.spring.scene 0 396 401      几张静帧，写到 work/spring/预览/
整段不单独存帧，film/join.py 导出时现渲。
"""

import json, sys, time
from pathlib import Path

import cv2, numpy as np
from film.winter import scene as winter_scene
from film.winter.scene import HAIR, ORDER, REG, box_of
from film.common.locks import Locks, split
from film.common.motion import *
from film.common.face import TX0, TY0, TX1, TY1
from film.spring.motion import Spring, Tail
from film.spring.face import Look
from film.spring.petals import Fall, Drift
from film.spring.blossoms import Boughs
from film.spring.sea import Sea
from film.spring.trees import Trees
from film.common.files import ASSETS, SPRING as OUT, WORK as S, figure, read, write

F = np.float32
W, H, N = 2880, 2168, 840
NEW = ("右后发", "左后发", "衣", "头", "侧发")
FACE = np.s_[TY0:TY1, TX0:TX1]
EMPTY = ASSETS / "spring/scene_empty.png"
HANG = [
    (996, 2124, 17), (959, 2142, 17), (1046, 2145, 19), (1026, 2157, 14), (1155, 2029, 12)
]  # 生图里画死的、停在半空的几片花瓣：中心、半径


def dawn(v):
    """太阳照着的那片海，生图左边是一道直直的硬边，像贴了一块白。从旁边光点的奶油色慢慢亮到全白；只动亮的地方，水不动。"""
    z = np.s_[764:980, 2396:2760]
    q = v[z].astype(F)
    y, x = np.mgrid[z].astype(F)
    k = np.clip((x + 20 * np.sin(y / 19) + 11 * np.sin(y / 7.7 + 1) - 2404) / 290, 0, 1)
    k = k * k * (3 - 2 * k)
    w = np.clip((q.min(2) - 196) / 44, 0, 1)
    w = w * w * (3 - 2 * w)
    c = F([223, 236, 250])
    v[z] = np.rint(q * (1 - w[..., None] * (1 - (c + (255 - c) * k[..., None]) / 255))).astype(np.uint8)
    return v


def tidy(v):
    """底图上三处小残留：右边石柱上两丁点秋天的橙色，她左边那段抠人留下的虚线。"""
    ys = np.arange(2070, 2104, dtype=F)
    c = v[2070:2104, 2317:2321].astype(F).mean(1)
    X = np.arange(2300, 2320)
    f = np.stack(
        [
            np.stack(
                [
                    np.interp(ys - np.interp(x, [2300, 2316], [2084.4, 2082.1]) + 2082.1, ys, c[:, i])
                    for i in range(3)
                ],
                1,
            )
            for x in X
        ],
        1,
    )
    a = (
        np.interp(X, [2300, 2303, 2316, 2319], [0, 1, 1, 0])[None, :, None]
        * np.clip((ys - 2076) / 2, 0, 1)[:, None, None]
    )
    z = np.s_[2070:2104, 2300:2320]
    v[z] = np.rint(v[z] * (1 - a) + f * a).astype(np.uint8)  # 压在石柱边线上的那一片：照旁边干净的一段把边线接回去
    x0, y0, x1, y1 = 2256, 2148, 2280, 2166
    q = v[y0:y1, x0:x1].astype(int)
    m = ((q[..., 2] - q[..., 0] > 70) & (q[..., 2] > 130)).astype(np.uint8)
    z = np.s_[y0 - 12 : H, x0 - 12 : x1 + 12]
    m = np.pad(cv2.dilate(m, np.ones((5, 5), np.uint8)), ((12, H - y1), (12, 12)))
    v[z] = cv2.inpaint(v[z], m, 5, cv2.INPAINT_TELEA)
    x0, y0, x1, y1 = 1130, 1742, 1210, 1782
    z = np.s_[y0 - 30 : y1 + 30, x0 - 30 : x1 + 30]
    w = np.pad(np.ones((y1 - y0, x1 - x0), F), 30)
    g = lambda u, k: cv2.GaussianBlur(u, (0, 0), k)
    u = v[z].astype(F)
    o = 1 - w
    f = (g(u * o[..., None], 12) + 1e-3 * g(u * o[..., None], 30)) / (g(o, 12) + 1e-3 * g(o, 30))[..., None]
    a = g(cv2.erode(w, np.ones((11, 11))), 4.0)[..., None]
    v[z] = np.rint(u * (1 - a) + f * a).astype(np.uint8)
    return v


SHIFT = 75  # 海面用秋天原片往后 75 帧的那一段，水面最干净


def empty():
    """没有人、没有樱花枝的清晨背景；没有就先做一张存着。"""
    if not EMPTY.exists():
        from film.spring.still import Still, plate
        from film.spring.clear_branches import clear

        im = cv2.resize(read(ASSETS / "spring/generated/cardigan.webp"), (W, H), interpolation=cv2.INTER_AREA)
        v = clear(plate(im, Still(im).alpha(0)))
        m = np.zeros((H, W), np.uint8)
        for x, y, r in HANG:
            cv2.circle(m, (x, y), r, 1, -1)
        cv2.imencode(".png", dawn(tidy(cv2.inpaint(v, m, 7, cv2.INPAINT_TELEA))))[1].tofile(str(EMPTY))
    return read(EMPTY)


def ready(L):
    """晃头时会露出来的两处：左边后发往脖子后面多铺一截；侧发底下那点皮肤收窄，侧发往左甩时不露在外面。平时都看不见。"""
    v = L["左后发"].copy()
    z = np.s_[846:985]
    col = v[z][:, 1236:1250].astype(F)
    a = col[..., 3:]
    ok = a[..., 0] > 250
    c = (col[..., :3] * ok[..., None]).sum(1) / np.maximum(ok.sum(1), 1)[:, None]
    good = ok.sum(1) > 4
    ys = np.arange(len(c))
    c = np.stack([np.interp(ys, ys[good], c[good, i]) for i in range(3)], 1)
    c = cv2.GaussianBlur(c[:, None], (1, 21), 5.0)[:, 0]
    w = np.clip((np.arange(1240, 1312) - 1240) / 14, 0, 1)[None, :, None]
    p = v[z][:, 1240:1312].astype(F)
    full = np.dstack([np.repeat(c[:, None], 72, 1), np.full((len(c), 72), 255, F)])
    full[:46] = full[:46] * 0 + full[46]
    v[z][:, 1240:1312] = 0
    q = v[846:985, 1240:1312]
    q[:] = np.rint(p * (1 - w) + full * w).astype(np.uint8)
    L["左后发"] = v
    b = L["衣"].copy()
    y, x = np.mgrid[800:925, 1380:1450].astype(F)
    k = np.clip(1404 + (y - 826) * -0.02 - x + 0.5, 0, 1)
    k = np.where(y < 915, k, 1.0)
    b[800:925, 1380:1450] = np.rint(b[800:925, 1380:1450] * k[..., None]).astype(np.uint8)
    L["衣"] = b
    return L


ARRAY = ("at", "p", "ang", "psi")  # 这几项读回来要变成数组


def frozen(name, make):
    """花瓣怎么排是随机的。排好以后存成文件，以后只读：代码里多取一个随机数，整片花瓣就全换了位置。要重排，先把文件挪走。"""
    p = Path(__file__).with_name(f"{name}.json")
    if not p.exists():
        p.write_text(json.dumps(make(), default=lambda v: v.tolist(), separators=(",", ":")), encoding="utf8")
    return json.loads(
        p.read_text(encoding="utf8"),
        object_hook=lambda d: {k: np.array(v) if k in ARRAY else v for k, v in d.items()},
    )


class Film(winter_scene.Scene):
    def __init__(s, q=4):
        s.q = q
        M = s.M = Spring()
        s.hair = Tail(M)
        s.locks = Locks(M, s.hair)
        old = figure("秋")
        r = split(old["右"])
        r["中"], r["丝"] = old["中"], old["丝"]
        L = ready(figure("春"))
        s.tex = {**{n: r[n] for n in HAIR}, **{n: L[n] for n in NEW}}
        pad = {"头": (30, 30, 20, 18), "侧发": (34, 34, 16, 20), "衣": (20, 14, 14, 16)}
        s.box = {n: box_of(v[..., 3], pad.get(n, (40, 36, 16, 24))) for n, v in s.tex.items()}
        s.look = Look()
        s.face0 = s.tex["头"][FACE].copy()
        a = np.pad((s.face0[..., 3] == 255).astype(np.uint8)[2:-2, 2:-2], 2)
        s.on = cv2.GaussianBlur(cv2.erode(a, np.ones((9, 9), np.uint8)).astype(F), (0, 0), 1.2)[..., None]
        s.memo = (None, None)
        s.P = empty()
        s.sea = Sea(S, s.P, SHIFT)
        s.trees = Trees(M.风, s.P)
        s.fall = Fall(M, frozen("petals_on_her", lambda: Fall(M).it))
        s.boughs = Boughs(M.风)
        own, gust = frozen(
            "petals_drifting", lambda: (lambda d: (d.it, d.gust))(Drift(M.风, s.boughs.cover(range(126, 366, 24))))
        )
        s.drift = Drift(M.风, gust=gust, own=own)
        X, Y = np.meshgrid(GX * 2 - 672, GY * 2 - 992)
        s.G = np.stack([X, Y], -1)

    def fields(s, t):
        """每一层：第 0 帧的点在第 t 帧挪了多少（参考片段的像素）。"""
        M, G = s.M, s.G
        th = float(M.head[t][2])
        lk = s.locks.fields(t)
        o = {"头": M.headmap(t), "衣": M.body(t)}
        right = lambda D: ((M.chain(M.axR, M.phR[t], M.bow["右"][t], th, G + 2 * D, M.uR) - G) / 2).astype(F)
        for n in ORDER:
            o[n] = right(lk[n])
        o["丝"] = right(lk["丝"])
        o["中"] = o["丝"] + (o["主"] - o["丝"]) * M.wm[..., None]
        o["右后发"] = right(0.0)
        o["左后发"] = (np.stack(M.rigid(t, M.X, M.Y), -1) - np.stack([M.X, M.Y], -1)).astype(F)
        o["侧发"] = ((M.chain(M.axS, M.phS[t], M.rtS[t], th, G, M.uS) - G) / 2).astype(F)
        return o

    def face(s, t):
        """头那一层贴图里的脸：里面整块换成这一帧的，靠边一圈还是原画。"""
        M = s.M
        k = (
            float(M.eye[t]),
            tuple(map(tuple, M.g2[t])),
            *(float(v[t]) for v in (M.arc, M.lid, M.lips, M.red, M.omouth)),
        )
        if k != s.memo[0]:
            v = s.face0.copy()
            v[..., :3] = np.rint(v[..., :3] * (1 - s.on) + s.look.draw(*k) * s.on).astype(np.uint8)
            s.memo = (k, v)
            s.tex["头"][FACE] = v

    def body(s, c, t):
        M = s.M
        mv = s.fields(t)
        s.face(t)
        put = lambda n: s.put(c, s.tex[n], maps(invert(mv[n]), *s.box[n], s.q, 400, 480, 4), s.box[n])
        B = mv["衣"]
        root = lambda x, y: 2 * M.at_grid(B, (672 + x) / 2, (992 + y) / 2)
        for n in HAIR:
            put(n)
        v = s.hair.draw(t, root)
        a = v[..., 3:] / 255
        c[:] = c * (1 - a) + np.minimum(v[..., :3], v[..., 3:])
        for n in NEW:
            put(n)
        return c

    def frame(s, t, only=None):
        f = s.trees.draw(s.sea.draw(s.P.copy(), t), t)
        d = s.drift
        d.draw(f, t, ("远",), "远")
        d.draw(f, t, ("中",))
        c = s.body(f[REG].astype(F), t)
        f[REG] = np.clip(np.rint(c), 0, 255).astype(np.uint8)
        s.fall.draw(f, t)
        d.draw(f, t, ("前",), "中")
        s.boughs.draw(f, t)
        d.draw(f, t, ("近",))
        return f


_F = {}


def film(q=4):
    cv2.setNumThreads(1)
    if q not in _F:
        _F[q] = Film(q)
    return _F[q]


def still(t):
    write(OUT / f"预览/{t:03d}.png", film().frame(t))
    return t


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor

    ts = list(map(int, sys.argv[1:]))
    empty(), film()
    t0 = time.time()
    with ProcessPoolExecutor(min(len(ts), 8)) as ex:
        print(list(ex.map(still, ts)), round(time.time() - t0), "秒")
