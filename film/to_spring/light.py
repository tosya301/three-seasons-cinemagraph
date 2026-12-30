"""天亮、灯灭、雪化、坡上开花：把 plates.py 算好的几份底子按时间逐像素混成一张背景。

天亮不是整张一起变亮：蓝色先上来，然后绿，红最后（天先发青，再透出粉金）；天边和海先亮，太阳那一侧先亮，近处的石墙最晚。
混颜色一律在对数里做（夜里乘多少倍变成白天），暗处不会先发灰。颜色顺序是 BGR。
"""

import cv2, numba, numpy as np
from scipy.interpolate import PchipInterpolator

F = np.float32
W, H = 2880, 2168
SUN = (2462, 246)
G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
RISE = ((92, 196), (98, 206), (106, 220))
LEAD, EARLY = 30.0, 26.0  # 蓝、绿、红各从第几帧亮到第几帧；天边比近处早多少；太阳那一侧的红再早多少
DARK = F([0.46, 0.36, 0.27])  # 天没亮时的花是白天颜色的几成
COOL_ = F([-0.04, 0.13, 0.27])
GLARE = F([224, 226, 210])  # 太阳出来以前：暖色的面压掉多少；海上的反光最亮到多少


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


_CLOCK = PchipInterpolator(
    [0, 70, 100, 120, 174, 203, 250, 300, 330, 345], [0, 62, 84, 106, 160, 186, 238, 294, 328, 345]
)


def clock(t):
    """景的钟。风和花瓣先来（第 30 帧起），天光、化雪、灭灯、开花跟在后面：中间一段晚十几帧，到 345 帧追上。凡是“景变到哪一步”都看这个钟；海怎么闪、树枝怎么晃还是看真的帧号。"""
    return float(_CLOCK(t)) if t < 345 else float(t)


def level(t, lead=0.4, sun=0.0):
    """某一处第 t 帧亮了多少（蓝、绿、红三个数）。lead：0 最近的地方，1 天边。"""
    t = clock(t)
    return F([sm(a, b, t + LEAD * (lead - 0.4) + (EARLY * sun if i == 2 else 0)) for i, (a, b) in enumerate(RISE)])


def sunup(t):
    return float(sm(206, 288, clock(t)))  # 太阳出来多少


def gold(t):
    """太阳刚出来那一会儿，亮的地方偏一点金。"""
    t = clock(t)
    k = float(sm(196, 232, t) * (1 - sm(246, 300, t)))
    return F([1 - 0.075 * k, 1 - 0.012 * k, 1 + 0.028 * k])


@numba.njit(cache=True, fastmath=True, parallel=False)
def mix(
    P,
    NO,
    bn,
    DS,
    DC,
    B,
    cov,
    TL,
    slow,
    TF,
    SF,
    ld,
    sl,
    cap,
    S,
    sm_,
    y0,
    t,
    rise,
    lead,
    early,
    sun,
    tint,
    dark,
    cool,
    glare,
    out,
):
    """P 冬夜、NO 灯灭了的冬夜、bn 没雪的夜；DS 雪地的清晨、DC 没雪的清晨、B 开了花的春天。cov 雪还剩多少（0–255，没雪的地方恒为 255，那里 NO、DS 就等于没雪的那份）。
    TL 灯在哪一帧灭、slow 灭得多慢；TF 哪一帧开花、SF 开得多慢；ld 天亮的先后、sl 离太阳多近；cap 太阳没出来以前这里最亮能到多少；S 春天的海、sm_ 哪里是海；cool、glare 见 COOL_、GLARE。"""
    H, W = P.shape[:2]
    ln = np.zeros(257, np.float32)
    ls = np.zeros(1025, np.float32)
    for i in range(257):
        ln[i] = np.log(max(i, 1.5))
    for i in range(1025):
        u = i / 1024
        ls[i] = u * u * (3 - 2 * u)
    h = S.shape[0]
    inv = np.zeros(3, np.float32)
    ld_dark = np.zeros(3, np.float32)
    for c in range(3):
        inv[c] = 1 / (rise[c, 1] - rise[c, 0])
        ld_dark[c] = np.log(dark[c])
    for y in range(H):
        ins = y0 <= y < y0 + h
        for x in range(W):
            o = np.float32(min(max((t - TL[y, x]) / slow[y, x], 0.0), 1.0))
            o = o * o * (3 - 2 * o)
            w = cov[y, x] * np.float32(1 / 255)
            q = sm_[y - y0, x] if ins else np.float32(0.0)
            g = np.float32(min(max((t - TF[y, x]) / SF[y, x] + 0.5, 0.0), 1.0))
            g = g * g * (3 - 2 * g)
            sh = t + lead * (ld[y, x] * np.float32(1 / 200) - 0.4)
            warm = (1 - sun) * min(
                max((np.float32(DC[y, x, 2]) - np.float32(DC[y, x, 0]) - 14) * np.float32(1 / 80), 0.0), 1.0
            )  # 太阳没出来，就还没有太阳照出来的暖色
            for c in range(3):
                a = np.float32(P[y, x, c])
                a += (NO[y, x, c] - a) * o
                k = sh + (early * sl[y, x] * np.float32(1 / 255) if c == 2 else 0.0)
                L = ls[int(min(max((k - rise[c, 0]) * inv[c], 0.0), 1.0) * 1024)]
                d = np.float32(DS[y, x, c])
                e = np.float32(DC[y, x, c])
                if warm > 0:
                    k = 1 - warm * cool[c]
                    d *= k
                    e *= k
                if q > 0:
                    k = S[y - y0, x, c]
                    k = k - max(k - glare[c], 0.0) * (1 - sun) * np.float32(0.8)
                    d = d * (1 - q) + k * q
                    e = e * (1 - q) + k * q
                if sun < 1 and y < cap.shape[0]:
                    m = cap[y, x, c]
                    if d > m:
                        d = d - (d - m) * (1 - sun) * np.float32(0.92)
                    if e > m:
                        e = e - (e - m) * (1 - sun) * np.float32(0.92)
                i = int(a)
                f = a - i
                la = ln[i] * (1 - f) + ln[i + 1] * f
                i = min(int(d), 255)
                f = d - i
                v = np.exp(la * (1 - L) + (ln[i] * (1 - f) + ln[i + 1] * f) * L)
                if w < 1:
                    i = min(int(e), 255)
                    f = e - i
                    b = np.exp(ln[bn[y, x, c]] * (1 - L) + (ln[i] * (1 - f) + ln[i + 1] * f) * L)
                    v = b + (v - b) * w
                if g > 0:
                    b = np.float32(B[y, x, c])
                    b = b * (1 - q) + S[y - y0, x, c] * q if q > 0 else b
                    if sun < 1 and y < cap.shape[0]:
                        m = cap[y, x, c]
                        if b > m:
                            b = b - (b - m) * (1 - sun) * np.float32(0.92)
                    if L < 1:
                        b = b * np.exp((1 - L) * ld_dark[c])
                    v = v + (b - v) * g
                out[y, x, c] = min(v * (1 + (tint[c] - 1) * min(max((v - 110) / 110, 0.0), 1.0)), 255.0)


class Ledge:
    """石墙顶、栏杆上那层厚雪：先整层塌薄，贴到石头上，再断成几摊，每一摊从两头往中间越来越薄，最后没了。底下的石头由背景自己画。"""

    def __init__(s, snow, zones, shape=(H, W), seed=6):
        s.it = []
        rnd = np.random.default_rng(seed)
        for z, top, *_ in zones:
            m = np.zeros(shape, np.uint8)
            cv2.fillPoly(m, [np.int32(z)], 1)
            m &= snow
            n, lb, st, _ = cv2.connectedComponentsWithStats(m)
            m = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
            x0, y0, w, h = cv2.boundingRect(m)
            x0, x1, y0, y1 = max(x0 - 4, 0), min(x0 + w + 4, W), max(y0 - 6, 0), min(y0 + h + 6, H)
            a = m[y0:y1, x0:x1]
            k = np.zeros(shape, np.uint8)
            cv2.fillPoly(k, [np.int32(top)], 1)
            k = k[y0:y1, x0:x1]
            xs = np.arange(x1 - x0)

            def edges(v):
                on = v.any(0)
                t = np.argmax(v > 0, 0).astype(F)
                b = (v.shape[0] - np.argmax(v[::-1] > 0, 0)).astype(F)
                return np.interp(xs, xs[on], t[on]), np.interp(xs, xs[on], b[on])

            f = lambda v, r: cv2.GaussianBlur(v.astype(F)[None], (0, 0), r)[0]
            g = lambda step: cv2.resize(
                rnd.uniform(0, 1, (1, max((x1 - x0) // step, 1) + 3)).astype(F),
                (x1 - x0, 1),
                interpolation=cv2.INTER_CUBIC,
            )[0]
            q = g(118) + 0.16 * g(30)
            q = (q - q.min()) / np.ptp(q)
            (a0, b0), (a1, b1) = edges(a), edges(k)
            s.it.append(
                dict(
                    box=(x0, y0, x1, y1),
                    a=G(a.astype(F), 0.8),
                    a0=f(a0, 2),
                    b0=f(b0, 2),
                    a1=f(np.maximum(a1, a0), 5),
                    b1=f(np.minimum(b1, b0), 5),
                    gone=164 + 46 * q,
                    rag=(g(13) - 0.5) * 0.34,
                    col=f(((xs > xs[k.any(0)].min() - 16) & (xs < xs[k.any(0)].max() + 2)).astype(F), 2),
                )
            )

    def draw(s, c, t, night, day, L, T0=118.0, T1=170.0, D=30.0):
        """c 是背景。night、day 是两份雪的颜色，L 天亮了多少。gone：这一列第几帧化没；D：从开始变薄到没要多少帧。"""
        u = float(sm(T0, T1, t))
        for o in s.it:
            x0, y0, x1, y1 = o["box"]
            z = np.s_[y0:y1, x0:x1]
            h, w = y1 - y0, x1 - x0
            k = np.sqrt(np.clip((o["gone"] - t) / D, 0, 1))
            k = np.clip(k * (1 + o["rag"] * (1 - k) * 2), 0, 1)
            if k.max() <= 0:
                continue
            top = o["a0"] + (o["a1"] - o["a0"]) * u
            bot = o["b0"] + (o["b1"] - o["b0"]) * u
            mid = top + 0.60 * (bot - top)
            top, bot = mid - (mid - top) * k, mid + (bot - mid) * k
            Y = np.arange(h, dtype=F)[:, None] + 0.5
            X = np.repeat(np.arange(w, dtype=F)[None], h, 0)
            sy = (o["a0"] + (Y - top) * (o["b0"] - o["a0"]) / np.maximum(bot - top, 1.5) - 0.5).astype(F)
            r = lambda v: cv2.remap(v, X, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            on = np.clip(Y - top + 0.5, 0, 1) * np.clip(bot - Y + 0.5, 0, 1) * np.clip((bot - top - 1) / 2.5, 0, 1)
            a = (
                np.where(
                    (sy > o["a0"] + 1.5) & (sy < o["b0"] - 2.5),
                    np.maximum(r(o["a"]), 1 - np.clip(k * 8 - 7, 0, 1)),
                    r(o["a"]),
                )
                * np.where(k < 1, on, 1)
                * (1 - (1 - o["col"]) * sm(T0, T0 + 34, t))
            ).astype(F)
            n, d = np.maximum(r(night[z].astype(F)), 1.5), np.maximum(r(day[z].astype(F)), 1.5)
            v = np.exp(np.log(n) * (1 - L) + np.log(d) * L)
            e = np.clip(a - np.r_[a[4:], np.repeat(a[-1:] * 0, 4, 0)], 0, 1) * float(sm(T1 - 24, T1 + 6, t))
            v = v * (1 - e[..., None] * F([0.08, 0.18, 0.22]))
            c[z] = c[z] * (1 - a[..., None]) + v * a[..., None]  # 下沿压一道淡蓝，看得出雪有厚度
