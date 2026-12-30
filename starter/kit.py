"""让一张分好层的画动起来，要用的东西都在这里。

两条规矩：
  1. 画面只由「第几帧」决定，不记上一帧。这样能同时渲很多帧，也能单独重渲任何一帧。
  2. 每样东西在一圈里都走整数趟，放完一遍正好回到开头。
"""

import zlib

import cv2, numpy as np

F = np.float32
TAU = 2 * np.pi


def smooth(a, b, x):
    """x 从 a 走到 b，结果从 0 慢慢变到 1，两头都是缓的。"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def read(p):
    """读图。带透明的图把颜色先乘上透明度，叠的时候边缘才不会发黑发白。"""
    v = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    if v is None:
        raise SystemExit(f"读不出这张图：{p}")
    v = v.astype(F)
    if v.shape[2] == 4:
        v[..., :3] *= v[..., 3:] / 255
    return v


class Clock:
    """时间和风。gusts 里每阵风写五个数：几秒开始、几秒吹满、几秒开始停、几秒停住、多大（0–1）。"""

    def __init__(s, seconds, fps, gusts, toward=180):
        s.seconds, s.fps, s.n = seconds, fps, round(seconds * fps)
        s.toward = np.radians(toward)  # 风往哪边吹：0 是右，90 是下，180 是左
        t = np.arange(s.n) / fps
        s.wind = np.zeros(s.n)
        for a, b, c, d, k in gusts:
            for z in (t - seconds, t, t + seconds):  # 跨过接口的风也接得上
                s.wind += k * smooth(a, b, z) * (1 - smooth(c, d, z))
        s.drift = np.cumsum(s.wind - s.wind.mean()) / fps  # 风把飘着的东西带走多远。减掉平均，一圈下来回到原处

    def spring(s, hz, damp):
        """挂在弹簧上的东西被风吹：起得慢一点，风停了还会多晃一两下。连着跑三圈取最后一圈，首尾自然接上。"""
        w, x, v, out = TAU * hz, 0.0, 0.0, []
        for f in np.tile(s.wind, 3):
            for _ in range(4):
                v += (w * w * (f - x) - 2 * damp * w * v) / s.fps / 4
                x += v / s.fps / 4
            out.append(x)
        return np.array(out[-s.n :])

    def at(s, a, t):
        """a 在第 t 帧的值。t 可以是小数，可以超出一圈。"""
        return np.interp(np.asarray(t) % s.n, np.arange(s.n + 1), np.r_[a, a[:1]])


class Lock:
    """一缕头发，也能用来做飘带、树枝。像一根不会变长的绳子：根不动，越往梢转得越多，也越晚。

    axis   从根到梢沿中间点两到四个点
    follow 风最大的时候，梢部往风的方向转几成（0 不理风，1 完全顺风）
    wave   从根往梢传的小波浪，梢部左右晃几度
    lag    梢比根晚几秒
    """

    def __init__(s, axis, follow=0.3, wave=5.0, lag=0.22):
        s.axis, s.follow, s.wave, s.lag = np.float64(axis), follow, wave, lag

    def setup(s, clock, r):
        s.c = clock
        u = np.linspace(0, 1, len(s.axis))
        v = np.linspace(0, 1, 201)
        p = np.stack([np.polyval(np.polyfit(u, s.axis[:, i], min(len(u) - 1, 3)), v) for i in (0, 1)], 1)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        s.m = np.linspace(0, 1, 41)  # 分成 40 小段，每段一样长
        s.C = np.stack([np.interp(s.m * d[-1], d, p[:, i]) for i in (0, 1)], 1)
        s.seg, s.len = np.diff(s.C, axis=0), d[-1]
        a = np.arctan2(s.seg[:, 1], s.seg[:, 0])
        s.face = np.clip((clock.toward - a + np.pi) % TAU - np.pi, -1.2, 1.2)  # 每一段离顺风还差多少角度
        # 每缕有自己的弹性、早晚和波浪，几缕才会时开时合，不会像一整块橡皮
        s.slow = clock.spring(r.uniform(0.7, 1.05), r.uniform(0.32, 0.5))
        s.late = r.uniform(0, 0.09)
        s.sin = [(round(clock.seconds * hz), r.uniform(0, TAU), k, amp) for hz, k, amp in
                 ((r.uniform(0.2, 0.32), 2.4, 0.62), (r.uniform(0.45, 0.7), 4.2, 0.38))]
        s.pad = s.len * min(0.25 + s.follow, 0.8) + 12

    def pose(s, t):
        """第 t 帧，每一段转多少、整根绳子在哪里。"""
        c, m = s.c, (s.m[1:] + s.m[:-1]) / 2
        q, late = m**0.8, (s.late + s.lag * m) * c.fps
        f = c.at(c.wind, t - late) * (1 - q) + c.at(s.slow, t - late * 0.5) * q  # 近根的地方跟手，近梢的地方有弹性
        th = s.follow * f * smooth(0, 0.7, m) * s.face
        for n, ph, k, amp in s.sin:
            th = th + np.radians(s.wave) * amp * (0.55 + 0.9 * f) * m**0.85 * np.sin(TAU * n * t / c.n + ph - k * m)
        cs, sn = np.cos(th), np.sin(th)
        d = np.stack([s.seg[:, 0] * cs - s.seg[:, 1] * sn, s.seg[:, 0] * sn + s.seg[:, 1] * cs], 1)
        return np.r_[0, (th[1:] + th[:-1]) / 2, th[-1]], np.r_[s.C[:1], s.C[0] + np.cumsum(d, 0)]

    def back(s, p, t):
        """画面上的点 p，原来在图里的哪个位置。先看它靠着绳子的哪一段，再跟着那一段转回去。"""
        th, G = s.pose(t)
        d = ((p[..., None, :] - G) ** 2).sum(-1)
        w = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * (0.035 * s.len + 3) ** 2))
        u = (w * s.m).sum(-1) / w.sum(-1)
        f = lambda v: np.interp(u, s.m, v)
        a, x, y = -f(th), p[..., 0] - f(G[:, 0]), p[..., 1] - f(G[:, 1])
        return np.stack([f(s.C[:, 0]) + np.cos(a) * x - np.sin(a) * y, f(s.C[:, 1]) + np.sin(a) * x + np.cos(a) * y], -1)


class Head:
    """头：整块挪、整块转，绝不拉伸，脸才不会变形。pivot 是脖子根，turn 是风里转几度，shift 是带过去几个像素。"""

    def __init__(s, pivot, turn=-2.0, shift=(-5, 1), idle=0.35):
        s.pivot, s.turn, s.shift, s.idle = np.float64(pivot), turn, np.float64(shift), idle

    def setup(s, clock, r):
        s.c, s.soft, s.pad = clock, clock.spring(0.5, 0.75), 40
        s.n, s.ph = round(clock.seconds * 0.17), r.uniform(0, TAU)

    def matrix(s, t):
        k = float(s.c.at(s.soft, t - 0.1 * s.c.fps))
        a = np.radians(s.turn * k + s.idle * np.sin(TAU * s.n * t / s.c.n + s.ph))
        R = np.float64([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return np.c_[R, s.pivot - R @ s.pivot + s.shift * k]

    def back(s, p, t):
        return affine(cv2.invertAffineTransform(s.matrix(t)), p)


class Sway:
    """身体、裙摆、布：fixed 这个高度不动，moving 这个高度动得最多，中间慢慢过渡。

    身体：fixed 写画面最下面，moving 写肩膀。裙摆反过来：fixed 写腰，moving 写裙边。
    """

    def __init__(s, fixed, moving, shift=(-4, 0), wave=0.0, breath=0.0, lag=0.12):
        s.fixed, s.moving, s.shift, s.wave, s.breath, s.lag = fixed, moving, np.float64(shift), wave, breath, lag

    def setup(s, clock, r):
        s.c, s.soft = clock, clock.spring(0.6, 0.6)
        s.n, s.ph = round(clock.seconds * 0.55), r.uniform(0, TAU)
        s.b = round(clock.seconds / 4)  # 四秒一次呼吸
        s.pad = 24 + abs(s.shift).max() + s.wave

    def move(s, p, t):
        """原图里的点 p，第 t 帧挪了多少。"""
        k = np.clip((p[..., 1] - s.fixed) / (s.moving - s.fixed), 0, 1.3) ** 1.4
        f = s.c.at(s.soft, t - s.lag * k * s.c.fps)
        x = s.shift[0] * k * f + s.wave * k * (0.35 + f) * np.sin(TAU * s.n * t / s.c.n + s.ph + p[..., 0] / 90)
        y = s.shift[1] * k * f - s.breath * k * (0.5 - 0.5 * np.cos(TAU * s.b * t / s.c.n))
        return np.stack([x, y], -1)

    def back(s, p, t):
        q = p - s.move(p, t)
        return p - s.move(q, t)


def affine(M, p):
    return np.stack([M[0, 0] * p[..., 0] + M[0, 1] * p[..., 1] + M[0, 2], M[1, 0] * p[..., 0] + M[1, 1] * p[..., 1] + M[1, 2]], -1)


# 轮廓，长和宽都按 1 算，根在 (0, 0)，朝 +y 长；写一半，另一半镜像
HALF = {
    "petal": [(0, 0), (0.10, 0.05), (0.25, 0.22), (0.37, 0.43), (0.42, 0.63), (0.385, 0.82), (0.28, 0.95), (0.13, 1.0), (0, 0.91)],
    "leaf": [(0.02, 0), (0.05, 0.22), (0.40, 0.14), (0.34, 0.30), (0.62, 0.42), (0.40, 0.50), (0.48, 0.74), (0.24, 0.66), (0.22, 0.80), (0, 1.12)],
    "snow": [(0.5 * np.sin(a), 0.5 - 0.5 * np.cos(a)) for a in np.linspace(0, np.pi, 13)],
}
COLOR = {  # 亮面、暗面、描边（RGB）
    "petal": ((250, 226, 232), (240, 186, 198), (150, 84, 104)),
    "leaf": ((232, 138, 58), (196, 92, 40), (92, 40, 24)),
    "snow": ((240, 246, 252), (240, 246, 252), None),
}
# 远近四层：片数、大小（像素）、一圈落几趟、虚多少、浓淡。越近越大、越快、越虚、越少
DEPTH = {
    "far": (46, (8, 13), (1, 2), 0.8, 0.85),
    "mid": (22, (16, 24), (2, 3), 0.6, 1.0),
    "front": (7, (20, 28), (3, 4), 0.7, 1.0),
    "near": (4, (70, 105), (5, 6), 9.0, 0.6),
}


class Fall:
    """飘落的花瓣、叶子、雪。keep 是要绕开的框，比如脸：(x0, y0, x1, y1)。"""

    def __init__(s, clock, size, kind="petal", amount=1.0, drift=90, slant=0.35, keep=None, seed=7):
        s.c, s.size, s.keep = clock, size, keep
        s.drift, s.slant = drift * np.cos(clock.toward), slant * np.cos(clock.toward)
        half = np.float64(HALF[kind])
        s.shape, s.half = np.r_[half, (half * [-1, 1])[::-1]] - [0, 0.5], np.r_[half, half[:1]] - [0, 0.5]
        s.color = [None if c is None else F(c[::-1]) for c in COLOR[kind]]
        r = np.random.default_rng(seed)
        s.item = {}
        for d, (count, (a, b), laps, blur, dense) in DEPTH.items():
            s.item[d] = [
                dict(x=r.random(), y=r.random(), size=r.uniform(a, b), laps=int(r.integers(laps[0], laps[1] + 1)), blur=blur, dense=dense,
                     sway=r.uniform(10, 34), n=int(r.integers(2, 5)), ph=r.uniform(0, TAU, 4), spin=r.integers(-4, 5, 3))
                for _ in range(round(count * amount))
            ]

    def draw(s, im, t, depth):
        W, H = s.size
        k = t / s.c.n
        for o in s.item[depth]:
            m = o["size"] + 3 * o["blur"]
            y = (o["y"] + o["laps"] * k) % 1  # 一圈正好落整数趟
            near = o["size"] / 24
            x = o["x"] * (W + 2 * m) + s.slant * y * H + s.drift * near * s.c.at(s.c.drift, t) + o["sway"] * np.sin(TAU * o["n"] * k + o["ph"][0])
            x, y = x % (W + 2 * m) - m, y * (H + 2 * m) - m
            if s.keep and depth != "far" and s.keep[0] < x < s.keep[2] and s.keep[1] < y < s.keep[3]:
                continue
            a, b, c = (TAU * n * k + p for n, p in zip(o["spin"], o["ph"][1:]))
            stamp(im, s, o, x, y, flat(a), flat(b), c)


def flat(a, thin=0.17):
    """转到侧面会变窄，最窄也留一点厚度，不然会缩成一根黑线。"""
    c = np.cos(a)
    return np.copysign(max(abs(c), thin), c)


def stamp(im, s, o, x, y, wide, tall, turn, ss=4):
    """把一片画上去。先画大四倍再缩小，边缘才细。"""
    R = np.float64([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    place = lambda p: (p * [wide * o["size"], tall * o["size"]]) @ R.T
    r = int(o["size"] * 0.75 + 3 * o["blur"] + 3)
    x0, y0 = int(np.floor(x)) - r, int(np.floor(y)) - r
    h, w = im.shape[:2]
    a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + 2 * r, w), min(y0 + 2 * r, h)
    if a1 <= a0 or b1 <= b0:
        return
    at = lambda p: np.int32(np.rint((place(p) + [x - x0, y - y0]) * ss))

    def mask(f):
        v = np.zeros((2 * r * ss,) * 2, np.uint8)
        f(v)
        v = cv2.resize(v, (2 * r, 2 * r), interpolation=cv2.INTER_AREA).astype(F) / 255
        return cv2.GaussianBlur(v, (0, 0), o["blur"]) if o["blur"] > 0.65 else v

    light, dark, ink = s.color
    if wide * tall < 0:
        light = light * 0.92 + dark * 0.08  # 背面
    a = mask(lambda v: cv2.fillPoly(v, [at(s.shape)], 255))[..., None]
    c = light + (dark - light) * 0.7 * mask(lambda v: cv2.fillPoly(v, [at(s.half)], 255))[..., None] / np.maximum(a, 1e-3)
    if ink is not None and o["blur"] < 2:
        q = mask(lambda v: cv2.polylines(v, [at(s.shape)], True, 255, max(round(ss * min(1.2, o["size"] / 17)), 1)))[..., None]
        c, a = c + (ink - c) * np.clip(q / np.maximum(a, q + 1e-3), 0, 1) * 0.8, np.maximum(a, q)
    z = np.s_[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0]
    a, c = a[z] * o["dense"], c[z]
    v = im[b0:b1, a0:a1]
    v += (c - v) * a


class Glitter:
    """水面的光点：待在原地，一亮一灭，位置绝不挪。spots 是一串（x, y, 半径）。"""

    def __init__(s, clock, spots, color=(255, 241, 218), seed=3):
        r = np.random.default_rng(seed)
        s.c, s.color = clock, F(color[::-1])
        s.item = []
        for x, y, q in spots:
            w = int(q * 1.6) + 3
            v = np.zeros((2 * w * 8,) * 2, np.uint8)
            cv2.ellipse(v, (int((w + x % 1) * 8), int((w + y % 1) * 8)), (int(q * 8 * r.uniform(1, 1.5)), int(q * 8)), 0, 0, 360, 255, -1)
            a = cv2.resize(v, (2 * w, 2 * w), interpolation=cv2.INTER_AREA).astype(F)[..., None] / 255
            s.item.append((int(x) - w, int(y) - w, a, int(r.integers(2, 8)), r.uniform(0, TAU), r.uniform(-0.3, 0.5)))

    def draw(s, im, t):
        h, w = im.shape[:2]
        for x, y, a, n, ph, on in s.item:
            k = float(smooth(-0.12, 0.12, np.sin(TAU * n * t / s.c.n + ph) + on))  # 亮和灭都很快，中间停得久
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + a.shape[1], w), min(y + a.shape[0], h)
            if k > 0.01 and x1 > x0 and y1 > y0:
                v = im[y0:y1, x0:x1]
                v += (s.color - v) * a[y0 - y : y1 - y, x0 - x : x1 - x] * k


class Scene:
    """把 scene.py 里写的东西从后往前叠起来。"""

    def __init__(s, cfg, folder):
        s.c = cfg.CLOCK
        s.im = read(folder / cfg.BACKGROUND)[..., :3]
        s.h, s.w = s.im.shape[:2]
        s.fall, s.glitter = getattr(cfg, "FALL", None), getattr(cfg, "GLITTER", None)
        s.order, s.by = [], {}
        for L in cfg.LAYERS:
            if isinstance(L, dict):
                moves = L.get("move") or []
                L = {**L, "move": list(moves) if isinstance(moves, (list, tuple)) else [moves]}
                for j, m in enumerate(L["move"]):
                    if not hasattr(m, "c"):  # 几层可以共用同一个动作
                        m.setup(s.c, np.random.default_rng([zlib.crc32(L["file"].encode()), j]))  # 随机数跟着文件名走，加一层、换个顺序都不会打乱别的层
                s.by[L["file"]] = L
            s.order.append(L)
        for L in s.by.values():
            s.load(L, folder)

    def load(s, L, folder, step=6):
        """只留有东西的那一块，四周多留出会动到的地方。"""
        v = read(folder / L["file"])
        if v.shape[:2] != (s.h, s.w):
            raise SystemExit(f"{L['file']} 要和背景一样大：{s.w}×{s.h}")
        ys, xs = np.nonzero(v[..., 3] > 2)
        pad, q = 8, L
        while q:  # 自己会动多远，加上它挂着的那一层会动多远
            pad += sum(m.pad for m in q["move"])
            q = s.by[q["on"]] if "on" in q else None
        x0, y0, x1, y1 = (int(max(q, 0)) for q in (xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad))
        x1, y1 = min(x1, s.w), min(y1, s.h)
        L["box"], L["tex"], L["root"] = (x0, y0, x1, y1), v, s.root(L, xs, ys)
        gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
        L["grid"] = np.stack([gx, gy], -1).astype(np.float64)  # 每 6 个像素算一个点，中间的连起来就够了
        fx, fy = np.meshgrid(np.arange(x1 - x0) / step, np.arange(y1 - y0) / step)
        L["fine"] = fx.astype(F), fy.astype(F)

    def root(s, L, xs, ys):
        for m in L["move"]:
            if isinstance(m, Lock):
                return m.axis[0]
            if isinstance(m, Head):
                return m.pivot
        return np.float64([xs.mean(), ys.mean()])

    def carry(s, L, t):
        """它挂在谁身上（on），就先跟着那一层整块走。返回 2×3 矩阵。"""
        M = np.float64([[1, 0, 0], [0, 1, 0]])
        if "on" not in L:
            return M
        P = s.by[L["on"]]
        for m in P["move"]:
            if isinstance(m, Head):
                M = m.matrix(t)
            elif isinstance(m, Sway):
                M = M.copy()
                M[:, 2] += m.move(L["root"], t)
        U = np.r_[s.carry(P | {"root": L["root"]}, t), [[0, 0, 1]]]
        return (U @ np.r_[M, [[0, 0, 1]]])[:2]

    def put(s, im, L, t):
        x0, y0, x1, y1 = L["box"]
        p = affine(cv2.invertAffineTransform(s.carry(L, t)), L["grid"]) if "on" in L else L["grid"]
        for m in reversed(L["move"]):
            p = m.back(p, t)
        p = cv2.remap(p.astype(F), *L["fine"], cv2.INTER_LINEAR)
        v = cv2.remap(L["tex"], p, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)  # 贴着画面边的层挪开时，边上不漏缝
        a = np.clip(v[..., 3:], 0, 255)
        z = im[y0:y1, x0:x1]
        z *= 1 - a / 255
        z += np.clip(v[..., :3], 0, a)

    def frame(s, t):
        im = s.im.copy()
        for L in s.order:
            if L == "glitter":
                s.glitter.draw(im, t)
            elif isinstance(L, str):
                s.fall.draw(im, t, L.split()[1])  # "fall far" 这样写
            elif "when" not in L or any(a <= (t % s.c.n) / s.c.fps < b for a, b in L["when"]):
                s.put(im, L, t)
        return np.clip(np.rint(im), 0, 255).astype(np.uint8)


def blink(shut, half=0.07):
    """闭眼的时间 → 两张图各在什么时候出现：半闭的夹在前后，闭上的在中间。"""
    return dict(half=[(a - half, a) for a, _ in shut] + [(b, b + half) for _, b in shut], closed=list(shut))
