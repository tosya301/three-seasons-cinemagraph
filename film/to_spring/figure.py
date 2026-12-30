"""过渡这 8 秒里的她。

  0–138    冬天那身深绿外套；看镜头，第 58 帧眨一次眼
  138–262  风带着花瓣过来，她闭上眼；最密的一阵从身前扫过，深绿外套和围巾换成春装，交界藏在花瓣底下（change_clothes.py）
  262–     睁开眼看着镜头，384 眨一次。眼珠始终不动
  408–448  动作慢慢并到春天自己的动作上，448 以后直接用春天的画法，末尾和春天那段一模一样
头是同一张画（两季的头连像素都相同），换衣服时两套合成用同一个位移场，脸不会跳。夜里、白天两份颜色按 light.level 一个通道一个通道地混。
"""

import cv2, numpy as np

from film.common import strands as 发丝
from film.winter import night_light as 夜光
from film.common.motion import *
from film.winter.motion import Winter, late, soft, wave, SHUT
from film.spring.motion import Spring
from film.common.strands import Strands, N, T2
from film.common.locks import ORDER
from film.common.face import TX0, TY0, TX1, TY1
from film.to_winter.motion import Long, LongLocks, box_of
from film.to_spring.light import sm, level, sunup
from film.to_spring.wind import hit
from film.common.files import figure

F = np.float32
T, OFF = 480, 360
W2, H2 = (RX1 - RX0) * 2, (RY1 - RY0) * 2
REG = np.s_[RY0 * 2 : RY1 * 2, RX0 * 2 : RX1 * 2]
HAIR = (*ORDER, "中", "丝")
NEW = ("右后发", "左后发", "衣", "头", "侧发")
FACE = np.s_[TY0:TY1, TX0:TX1]
OLD = ("身", "围巾", "冬侧发")
CLOSE, OPEN, WINK, V0, V1 = 138, 262, 384, 408, 448
tau = np.arange(T)


def eyes():
    c = np.zeros(T)
    for b in (58, WINK):
        c = np.maximum(c, np.interp(tau - b, *np.float64(SHUT).T, left=0, right=0))
    return np.maximum(
        c,
        np.interp(tau, [CLOSE, CLOSE + 2, CLOSE + 4, CLOSE + 6, OPEN, OPEN + 2, OPEN + 4, OPEN + 6, OPEN + 7, OPEN + 8, OPEN + 9], [0, 0.1, 0.5, 1, 1, 0.84, 0.55, 0.3, 0.17, 0.08, 0])
    )


def wind(fw, fs):
    """衣服、围巾和头吃的风：冬天的慢慢换成春天的，中间加上带着花瓣过来的那阵，先起一点，换衣服时最大。"""
    h = lambda c, a, b: np.exp(-0.5 * ((tau - c) / np.where(tau < c, a, b)) ** 2)
    a = sm(120, 200, tau)
    return fw[:T] * (1 - a) + fs[OFF:] * a + 0.20 * h(86, 28, 40) + 0.60 * h(208, 48, 40)


def hair_wind(fw, fs):
    """头发吃的风：花瓣那阵大风（wind.hit）直接吹在头发上，比衣服早、也大得多，衣服和头发才不会一起动。大风一来小风就不算了。"""
    a = sm(120, 200, tau)
    g = hit(tau.astype(float))
    return (fw[:T] * (1 - a) + fs[OFF:] * a) * (1 - 0.85 * np.clip(g, 0, 1)) + g


def still_head(f, br):
    """看着镜头时头的小动（冬天不看雪时的那条式子）。返回 头、发饰。"""
    H = np.stack(
        [
            -0.7 * late(f, 5) + 0.16 * wave(3, 0.5),
            -0.34 * late(br, 4),
            np.radians(-0.7 * late(f, 7) + 0.16 * wave(2, 1.9)),
            np.zeros(N),
            np.zeros(N),
        ],
        1,
    )
    da = soft(np.gradient(H[:, 0]), 3) * 9
    g = lambda a, d: late(f, d) * a
    return H, {
        "呆毛": -g(0.10, 3) - 0.05 * np.clip(da, -1, 1) + 0.02 * wave(5, 0.4) + 0.01 * wave(8, 1.0),
        "左羽": -g(0.12, 9) + 0.010 * wave(5, 1.0), "右羽": -g(0.12, 2) + 0.010 * wave(5, 2.4),
        "左枝": -g(0.17, 8) + 0.022 * wave(7, 0.2), "右枝": -g(0.17, 1) + 0.022 * wave(7, 1.7),
        "左垂": g(0.08, 10) + 0.024 * wave(6, 2.0), "右垂": g(0.08, 3) + 0.024 * wave(6, 0.9),
        "耳坠": g(0.18, 6) + 0.03 * wave(8, 0.3) - 0.05 * np.clip(late(da, 6), -1, 1)
    }


class Hair(Long):
    """左边的头发：冬天 840 + 过渡 480 + 春天 840 排成一条长时间线；最后并到春天那条被头带着甩的线上。"""

    def __init__(h, A, W, fb, tail):
        super().__init__(A, W, fb)
        h.tail, h.v, h.D = tail, 0.0, None
        h.twin = {}
        for i, o in enumerate(h.items):
            o["i"] = i
            h.twin.update(
                {id(a[0]): b[0] for a, b in zip(o["wave"], tail.items[i]["wave"])}
            )  # 每道波在春天里对应的那一道

    def phase(h, ph, t):
        a = super().phase(ph, t)
        if h.v <= 0 or id(ph) not in h.twin:
            return a
        b = h.tail.phase(h.twin[id(ph)], int(t) - N + OFF)
        return a + h.v * ((b - a + np.pi) % T2 - np.pi)

    def at(h, v, t):
        a = super().at(v, t)
        return a if h.v <= 0 or v is not h.gust else a * (1 - h.v) + h.tail.at(h.tail.gust, t - N + OFF) * h.v

    def curve(h, o, t, D):
        P = Strands.curve(h, o, t, D)
        return P if h.v <= 0 else P * (1 - h.v) + h.tail.curve(h.tail.items[o["i"]], int(t) - N + OFF, h.D) * h.v


class Girl:
    def __init__(s, scene):
        f = s.f = scene.f
        W, S = scene.w.M, f.M
        s.q = 4
        fb = wind(W.风, S.风)
        fh = s.fb = hair_wind(W.风, S.风)
        V = s.V = Winter()
        e = np.arange(T, N)
        u = sm(T, T + 200, e)
        V.风 = V.wind = np.r_[fb, S.风[(OFF + e) % N] * (1 - u) + W.风[e] * u]
        k = np.arange(N)
        V.breath = np.interp(
            (k - 60 * sm(140, 440, k) * (1 - sm(T, 800, k))) % N, np.arange(N + 1), np.r_[W.breath, W.breath[0]]
        )
        V.head, V.ang = still_head(V.风, V.breath)
        g = np.zeros(N)
        g[:T] = hit(tau.astype(float))
        V.ang["呆毛"] = still_head(np.r_[fh, V.风[T:]], V.breath)[1]["呆毛"] - 0.05 * late(g, 3)
        s.eye = eyes()
        s.S2 = object.__new__(Spring)
        s.S2.__dict__ = {
            **S.__dict__,
            "风": V.风,
            "wind": V.风,
            "breath": V.breath,
            "head": V.head,
            "hunch": np.zeros(N),
            "tilt": np.zeros(N),
        }  # 开衫自己的权重，用过渡这一段的动作
        s.hair = Hair(W, S, fh, f.hair)
        s.locks = LongLocks(W, s.hair)
        # 右边的长发：冬天、春天的动作里没有「被大风整条往左甩」这一项，从参考片段量到的那阵大风里取（入冬用的也是它），乘上现在这阵风；越靠近发梢越晚，风停了还会晃一下
        A = Motion()
        q = [A.fields(k) for k in range(150, 236, 5)]
        s.sway = {n: np.mean([v[n] - V_at(v["主体"], 985, 520) for v in q], 0).astype(F) / 0.95 for n in ("右", "丝")}
        s.gu = np.zeros(s.hair.n)
        s.gu[N : N + T] = hit(tau.astype(float))
        w = T2 * np.fft.fftfreq(s.hair.n) * 60
        w0, z = T2 * 0.92, 0.5
        s.gs = np.real(np.fft.ifft(np.fft.fft(s.gu) * w0**2 / (w0**2 - w**2 + 2j * z * w0 * w)))
        s.down = np.clip((V.Y - 756) / 154, 0, 1)
        b = figure("冬深")
        b2 = figure("冬浅")
        t = {**{n: f.tex[n] for n in HAIR}, "身": b["身"], "围巾": b["围巾"], "冬侧发": b2["侧发"]}
        g = {n: 夜光.gain(v, n == "身") for n, v in t.items()}
        s.day = {n: v.copy() for n, v in t.items()}
        s.ngt = {n: 夜光.shade(v, g[n]) for n, v in t.items()}
        s.fg = g["身"][FACE].copy()
        s.fa = t["身"][FACE][..., 3:] > 250
        for n in NEW:
            v = f.tex[n]
            k = 夜光.gain(v, n == "头")
            s.day[n] = v.copy()
            s.ngt[n] = 夜光.shade(v, k)
            s.hn = (
                s.ngt[n][FACE].copy() if n == "头" else getattr(s, "hn", None)
            )  # 换上春装时天还没全亮，春装也要有一份夜里的光
        pad = {
            **{n: (44, 36, 18, 24) for n in HAIR},
            "身": (20, 12, 14, 12),
            "围巾": (36, 18, 12, 14),
            "冬侧发": (14, 12, 12, 12),
        }
        s.box = {**{n: box_of(v[..., 3], pad[n]) for n, v in t.items()}, **{n: f.box[n] for n in NEW}}
        s.P0 = dict(发丝.PAL)
        s.P1 = 夜光.palette(s.P0)
        s.memo = {}
        p = scene.out / "存/换装.npy"
        s.t1 = np.load(p).astype(F) if p.exists() else np.full((H2, W2), 330.0, F)
        s.first, s.last = int(np.floor(s.t1.min())), int(np.ceil(s.t1.max())) + 1
        s.nod = np.zeros(2)  # 换装.npy 由 change_clothes.py 算；nod 是这一帧下巴离原画的位置多远

    def chin(s, body):
        return 2 * V_at(body, 1435 - 672, 1400 - 992)

    def put(s, c, n, m, L):
        """把一层叠到 c = [白天, 夜里] 上（预乘透明度）。"""
        q, b = s.q, s.box[n]
        z = np.s_[(b[1] - RY0) * 2 : (b[3] - RY0) * 2, (b[0] - RX0) * 2 : (b[2] - RX0) * 2]
        for i, tx in enumerate((s.day[n], s.ngt.get(n))):
            if (i == 0 and L.max() <= 0) or (i == 1 and L.min() >= 1):
                continue
            v = cv2.resize(
                cv2.remap(tx, *m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
                None,
                fx=2 / q,
                fy=2 / q,
                interpolation=cv2.INTER_AREA,
            ).astype(F)
            v[..., :3] = np.minimum(v[..., :3], v[..., 3:])
            c[i][z] = c[i][z] * (1 - v[..., 3:] / 255) + v

    def face(s, k, red, L):
        """这一帧的眼睛画进三张脸：冬装的白天、夜里，春装的。red：鼻头冻红多少。"""
        key = (round(k, 4), round(red, 3), L.max() > 0, L.min() < 1)
        if s.memo.get("key") == key:
            return
        v = s.f.look.draw(c=k)
        d = v.astype(F)
        if red > 0:
            d = d + (夜光.nose(v) - d) * red
        u8 = lambda x: np.clip(np.rint(x), 0, 255).astype(np.uint8)
        s.day["身"][FACE][..., :3] = np.where(s.fa, u8(d), s.day["身"][FACE][..., :3])
        h = s.f.face0.copy()
        h[..., :3] = np.rint(h[..., :3] * (1 - s.f.on) + d * s.f.on).astype(np.uint8)
        s.day["头"][FACE] = h
        if L.min() < 1:
            n = 夜光.nose(夜光.shade(np.dstack([v, np.full(v.shape[:2], 255, np.uint8)]), s.fg)[..., :3])
            s.ngt["身"][FACE][..., :3] = np.where(s.fa, u8(n), s.ngt["身"][FACE][..., :3])
            h = s.hn.copy()
            h[..., :3] = u8(h[..., :3] * (1 - s.f.on) + n * s.f.on)
            s.ngt["头"][FACE] = h
        s.memo["key"] = key

    def fields(s, t, old, new):
        V = s.V
        s.hair.v = 0.0
        fl = V.fields(t)
        lk = s.locks.fields(N + t)
        u = s.down
        k = u**0.8
        g = (
            np.interp(N + t - 2 - 11 * u, s.hair.t, s.gu) * (1 - k) + np.interp(N + t + 9 - 8 * u, s.hair.t, s.gs) * k
        )[..., None].astype(F)
        fl = {**fl, "右": fl["右"] + g * s.sway["右"], "丝": fl["丝"] + g * s.sway["丝"]}
        mv = {n: fl["右"] + lk[n] for n in ORDER}
        mv["丝"] = fl["丝"] + lk["丝"]
        mv["中"] = mv["丝"] + (mv["主"] - mv["丝"]) * V.wm[..., None]
        v = float(sm(V0, V1, t))
        h = s.hair
        h.v = v
        body = fl["主体"]
        if old:
            mv["身"] = body
            mv["围巾"] = fl["围巾"]
        if new:
            mv["头"] = mv["左后发"] = mv["侧发"] = body
            mv["右后发"] = fl["右"]
            mv["衣"] = s.S2.body(t)
        if v > 0:
            g = s.f.fields(OFF + t)
            mv = {n: mv[n] * (1 - v) + g[n] * v for n in mv}
            B = g["衣"]
            h.D = lambda x, y: 2 * V_at(B, x, y)
        return mv, body

    def frame(s, t):
        """人物区的预乘 BGRA。"""
        a, b = s.two(t, t < s.last, t >= s.first)
        if a is None or b is None:
            return b if a is None else a
        k = cv2.GaussianBlur(np.clip(t - s.t1 + 1, 0, 1).astype(F), (0, 0), 2.2)[..., None]
        return b + (a - b) * k

    def two(s, t, old, new):
        """（春装的，冬装的）。"""
        a = b = None
        L = level(t, 0.2, 0.0)
        mv, body = s.fields(t, old, new)
        s.nod = s.chin(body)
        inv = {}
        for n, v in mv.items():
            inv[n] = (
                inv["身"]
                if False
                else invert(v)
                if not any(v is mv[m] for m in inv)
                else next(inv[m] for m in inv if v is mv[m])
            )  # 同一个位移场只反算一次
        if old:
            inv["冬侧发"] = inv["身"]
        mp = {n: maps(v, *s.box[n], s.q, 400, 480, 4) for n, v in inv.items()}
        root = lambda x, y: 2 * V_at(body, x, y)
        s.face(float(s.eye[t]), float(1 - sm(188, 246, t)), L)
        发丝.PAL = {
            n: tuple(float(v) for v in np.maximum(F(s.P1[n]), 1) ** (1 - L) * np.maximum(F(s.P0[n]), 1) ** L)
            for n in s.P0
        }
        lh = s.hair.draw(N + t, root)
        发丝.PAL = s.P0
        lh[..., :3] = np.minimum(lh[..., :3], lh[..., 3:])
        base = [np.zeros((H2, W2, 4), F), np.zeros((H2, W2, 4), F)]
        for n in HAIR:
            s.put(base, n, mp[n], L)
        for v in base:
            v[:] = v * (1 - lh[..., 3:] / 255) + lh
        if new:
            c = [v.copy() for v in base] if old else base
            for n in NEW:
                s.put(c, n, mp[n], L)
            a = lit(c, L)
        if old:
            for n in OLD:
                s.put(base, n, mp[n], L)
            b = lit(base, L)
        return a, b

    def draw(s, c, t):
        发丝.PAL = s.P0
        if t >= V1:
            q = c[REG].copy()
            s.f.body(q, OFF + t)
            c[REG] = q
            return
        v = s.frame(t)
        k = 1 - (1 - sunup(t)) * F([0.0, 0.02, 0.045]) * level(t, 0.2, 0.0)
        c[REG] = c[REG] * (1 - v[..., 3:] / 255) + v[..., :3] * k  # 太阳没出来以前，她身上也还是冷一点的光


def V_at(D, x, y):
    return cv2.remap(
        D.astype(F), F([[((672 + x) / 2 - GX[0]) / STEP]]), F([[((992 + y) / 2 - GY[0]) / STEP]]), cv2.INTER_LINEAR
    )[0, 0]


def lit(c, L):
    if L.max() <= 0:
        return c[1]
    if L.min() >= 1:
        return c[0]
    v = np.empty_like(c[0])
    v[..., :3] = np.exp(
        np.log(np.maximum(c[1][..., :3], 1e-2)) * (1 - L) + np.log(np.maximum(c[0][..., :3], 1e-2)) * L
    )
    v[..., 3] = c[0][..., 3]
    return v
