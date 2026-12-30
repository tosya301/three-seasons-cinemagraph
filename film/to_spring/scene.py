"""化雪开花：冬天最后一帧到春天第一帧之间那 8 秒（480 帧），镜头不动。

第 t 帧开头接冬天第 t 帧（冬天首尾相接），结尾接春天第 360 + t 帧：第 479 帧就是春天第 839 帧，下一帧是春天从头开始。
  0–30     还是深夜，小雪
  30–110   起风。雪被往左吹走，花瓣从右边飞进夜里，越来越多
  110–200  天边才开始发青，再透出粉金；灯一盏盏熄，雪从右往左化掉、滑落；她闭上眼（138）
  190–230  花瓣最密，一阵从她身前扫过（不过脸），深绿外套和围巾换成春装，红鼻头退掉
  210–300  太阳出来，花瓣渐渐稀了，镜头前的枝条、坡上的树已经从右往左开了花；她睁开眼看着镜头（262）
  300–479  风停，花瓣慢慢飘；墙顶、栏杆薄薄落上几片
风和花瓣看 wind.py，景跟在后面，看 light.clock。

用法：python -m film.to_spring.scene 静帧 0 150      每帧一张 PNG，写到 work/to_spring/预览/
      python -m film.to_spring.scene 全片            写 work/to_spring/成片.npy（480×2168×2880×3，BGR）。进程数看环境变量 JOBS，默认 8
要先有 底/（plates.py）、花/0…12/（opening_blender.py）、存/换装.npy（change_clothes.py）。
"""

import os, sys, time

import cv2, numpy as np
from types import SimpleNamespace as NS_
from film.spring.scene import Film
from film.winter import scene as winter_scene
from film.winter.motion import Winter
from film.winter.snow import Snow
from film.to_winter.poles import night3, Sea as NightSea
from film.to_winter.plates import LEDGE, LAMPS
from film.to_spring.light import *
from film.to_spring.light import mix, Ledge, clock
from film.to_spring.plates import SEAT, OFF, SUN
from film.to_spring.wind import puff, calm, gust
from film.spring.trees import ode, ZY
from film.to_spring.branches import Twigs
from film.to_spring.petal_storm import Rain, Gale, Sweep, Settle, Clumps, Guests
from film.common.files import TO_SPRING as OUT, WORK as S, write

SOON = 28  # 坡上的树比 plates.py 算的早这么多帧开花：雪刚化完就接上，中间不空着
F = np.float32
W, H, N, T = 2880, 2168, 840, 480
SEA = (744, 1840)
Y0, Y1 = 740, 1840
Y1_ = 716  # Y1_：trees.py 那一层从这一行开始


class Thaw:
    def __init__(s, girl=True):
        ld = lambda n: np.load(OUT / f"底/{n}.npy")
        s.out = OUT
        s.f = Film()
        w = s.w = NS_(M=Winter())
        winter_scene.Scene.plate(w, S / "winter")
        night3(w.P)
        w.sea = NightSea(w.sea)
        s.NO, s.bn, s.DS, s.DC, s.B1, s.B0 = (
            ld(n) for n in ("雪地夜", "光地夜", "雪地晨", "光地晨", "春底", "春底原")
        )
        s.snow = ld("雪")
        led = ld("墙雪")
        TM = ld("化").astype(F)
        s.TL = ld("灭").astype(F)
        s.TF = ld("开").astype(F) - SOON
        s.SF = ld("开慢").astype(F)
        lead = ld("先").astype(F)
        X, Y = np.meshgrid(np.arange(W, dtype=F), np.arange(H, dtype=F))
        s.ld = np.clip(np.rint(lead * 200), 0, 255).astype(np.uint8)
        s.sl = np.clip(255 * np.exp(-((np.hypot(X - SUN[0], (Y - SUN[1]) * 1.5) / 820) ** 2)), 0, 255).astype(
            np.uint8
        )
        s.TM = np.where(s.snow > 0, TM + 44 * (0.5 - X / W), 999).astype(F)  # 风从右边来，右边的雪先化
        s.led = led
        lit = ld("亮") > 0  # 海上的灯影会动，跟着整片海慢慢换
        for a, b, r in LAMPS:
            lit |= np.hypot(X - a, Y - b) < r + 4
        s.slow = np.where(lit, 9.0, 78.0).astype(F)
        s.TL = np.where(lit, s.TL, 104.0).astype(F)  # 灯一盏盏灭得快；不是灯的地方，冬夜那张画慢慢换成没雪的那张
        d = np.hypot(X - SUN[0], (Y - SUN[1]) * 1.25)[:1000]
        k = np.exp(-((d / 560) ** 2))[..., None]
        s.cap = (255 + (F([150, 196, 246]) - 255) * k).astype(F)
        hot = np.exp(-((d / 190) ** 2))[..., None]
        s.cap += (F([176, 218, 252]) - s.cap) * hot * 0.8  # 太阳没出来以前，那一带最亮只到粉金色
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(
            m,
            [np.int32([(2752, 815), (2785, 802), (2810, 790), (2830, 778), (2845, 762), (2860, 748), (2880, 726), (2880, 816)])],
            1
        )
        k = G(m.astype(F), 1.6)
        s.foot = np.maximum(k, ld("圈").astype(F))[Y0:Y1]
        k = k[..., None]
        tone = F([132, 114, 101]) + F([14, 14, 14]) * np.clip((np.arange(H, dtype=F) - 740) / 80, 0, 1)[:, None, None]
        for v in (s.DS, s.DC):
            z = np.s_[700:840, 2700:W]
            v[z] = np.rint(v[z] * (1 - k[z]) + (tone[z[0]]) * k[z]).astype(
                np.uint8
            )  # 最右边那截山脚：花开以前没有东西挡着，春天底图里的橙褐色太跳，先用远山的灰紫
        k = k[..., 0]
        s.TF += (306 - s.TF) * k
        s.SF += (26 - s.SF) * k  # 这一小截等虚焦的花挡过来了再换，慢慢换，不一点一点冒
        s.wall = Ledge(s.snow, LEDGE)
        s.memo = {}
        g = puff(np.arange(N))
        s.blow = ode(np.where(np.arange(N) < 400, g, 0), 2 * np.pi / 104, 0.34)
        s.blow /= np.abs(s.blow).max()
        s.twigs = Twigs(s.f.M.风, w.M.风, w, OUT / "花")
        s.rain = Rain(Snow(w.M.风), s.f.drift)
        s.gale = Gale()
        s.sweep = Sweep()
        s.settle = Settle(SEAT, s.B0, s.B1)
        s.clumps = Clumps()
        s.guests = Guests(s.f.fall, s.f.drift)
        s.girl = None
        if girl:
            from film.to_spring.figure import Girl

            s.girl = Girl(s)

    def daysea(s, t):
        """第 t 帧的春天的海：前半和冬夜那片海闪在同一处；换衣服那一阵，一小片一小片错开着换到春天自己的时间上（整片一起淡过去，浪和光点都会发灰）。"""
        q = s.f.sea

        def g(k):
            k %= N
            v = q.whole(q.k * q.raw(k + q.shift) + q.c)
            m = q.soften(v)[..., 0]
            v = v.copy()
            q.glint(v, k)
            return v, m

        if t <= 288:
            return g(t - q.shift)
        if t >= 348:
            return g(360 + t)
        if "海" not in s.memo:
            r = np.random.default_rng(31)
            n = cv2.resize(
                r.uniform(-0.25, 1.25, ((Y1 - Y0) // 64 + 2, W // 110 + 2)).astype(F),
                (W, Y1 - Y0),
                interpolation=cv2.INTER_CUBIC,
            )
            s.memo["海"] = np.clip(n, 0, 1)
        u = sm(0, 14, t - (290 + 42 * s.memo["海"])).astype(F)
        (a, m), (b, n) = g(t - q.shift), g(360 + t)
        return a + (b - a) * u[..., None], m + (n - m) * u

    def early(s, t):
        """右边坡上那棵树，冬天的比春天的大一圈，会动的范围只圈了春天的：里面挪、外圈不挪，中间会露出一条浅色的缝。花开以前（215–250 帧）边上那一圈先不动，补背后的时候也别当成水面压亮。头后那棵圆树反过来，春天的树冠大一圈，左肩露在水上，压过以后会描出一道淡褐色的细线，所以那一块也不压。"""
        q = s.f.trees
        if not hasattr(s, "A0"):
            m = np.zeros(q.V.shape, np.uint8)
            cv2.fillPoly(
                m,
                [
                    np.int32([(x, y - Y1_) for x, y in q_])
                    for q_ in (
                        ((2020, 1350), (2270, 1350), (2270, 1545), (2020, 1545)),
                        ((1225, 775), (1580, 775), (1580, 900), (1225, 900)),
                    )
                ],
                1,
            )
            s.wet0, s.wetm, s.A0, s.Am = (
                q.wet,
                G(m.astype(F), 10.0)[..., None],
                q.A,
                q.zone([(2030, 1330), (2130, 1330), (2280, 1430), (2280, 1530), (2120, 1530), (2030, 1430)], 20),
            )
        k = 1 - float(sm(215, 250, t))
        q.wet = s.wet0 * (1 - s.wetm * k)
        q.A = s.A0 * (1 - s.Am * k)

    def air(s, u):
        """坡上的树吃到的风（u 是每一处的时刻，减 360 是转场的帧）：先是这阵大风，过去以后就是春天自己的风。"""
        k = np.maximum(u - 360, 0)
        L, P_ = s.f.trees.air(u)
        q = sm(196, 330, k)
        return L * q + 0.95 * np.interp(k, np.arange(N), s.blow) * calm(k), 0.14 * (1 - q) + P_ * q + 0.86 * gust(
            k
        ) * calm(k)

    def trees(s, c, t):
        """树跟着风摇，叶缝里的光等太阳出来、花开了才闪。冬天的树不动，所以从 0 慢慢加上来；光秃秃的枝子硬，开了花才摇得开。"""
        k = float(sm(6, 80, t) * (0.55 + 0.45 * sm(130, 250, t)))
        s.early(t)
        if k <= 0:
            return
        a = float(sm(6, 26, t))
        v = c[ZY].copy() if a < 1 else None
        s.f.trees.draw(c, 360 + t, k, spark=float(sm(268, 350, t)), air=s.air if t < 465 else None)
        if v is not None:
            c[ZY] = v + (c[ZY] - v) * a  # 树边重画过，和原画差一点点：趁还没摇开，慢慢换过去

    def back(s, t):
        """人物身后的背景（float32）。"""
        if t >= 348:
            c = s.B1.copy()
            s.f.sea.draw(c, 360 + t)
            c = c.astype(F)
            s.settle.plate(c, t)
            s.trees(c, t)
            return c  # 天亮了、花也开完了，剩下的就是春天那张底图和它的海，照它的画法画
        u = clock(t)
        P = s.w.P.copy()
        P[SEA[0] : SEA[1]] = s.w.sea[t]
        for z, v in s.w.fix:
            P[z] = v
        if u < 62:
            c = P.astype(F)
            s.trees(c, t)
            return c  # 起风以后树就慢慢摇起来。这里不能图省事直接交底图：等到第 70 帧才开始摇，幅度已经九成五，会在一帧里跳过去
        a = float(
            sm(82, 100, u)
        )  # 石墙顶、栏杆上的雪要另外画才化得好看，和原画的边差一两个像素：还没开始化的时候慢慢换过去，不在一帧里换
        if 0 < a < 1:
            c = s.slope(t, u, P, False)
            return c + (s.slope(t, u, P, True) - c) * a
        return s.slope(t, u, P, a >= 1)

    def slope(s, t, u, P, on):
        """天亮以前的背景。on：石墙顶、栏杆上的雪另外画。"""
        cov = np.clip((s.TM - u) / 6 + 0.5, 0, 1)
        cov = cov * cov * (3 - 2 * cov)
        cov = np.where(s.snow > 0, cov, 1.0)
        if on:
            cov = np.where(s.led > 0, 0.0, cov)
        c = np.empty((H, W, 3), F)
        rise = F(RISE)
        S_, sm_ = s.daysea(t)
        sm_ = sm_ * (1 - s.foot * (1 - float(sm(290, 318, u))))
        mix(
            P,
            s.NO,
            s.bn,
            s.DS,
            s.DC,
            s.B1,
            np.rint(cov * 255).astype(np.uint8),
            s.TL,
            s.slow,
            s.TF,
            s.SF,
            s.ld,
            s.sl,
            s.cap,
            S_.astype(F),
            sm_.astype(F),
            Y0,
            F(u),
            rise,
            F(LEAD),
            F(EARLY),
            F(sunup(t)),
            gold(t),
            DARK,
            COOL_,
            GLARE,
            c,
        )
        s.settle.plate(c, t)
        s.trees(c, t)  # 落定的花瓣先放上去再摇树：石墙和栏杆上的会原样留在原处
        s.clumps.draw(c, t, False)
        if on:
            s.wall.draw(c, u, s.NO, s.DS, level(t, 0.15, 0.0))
        return c

    def lamps(s, t):
        u = clock(t)
        return F([1 - float(sm(o, o + 9, u)) for o in OFF])

    def frame(s, t):
        c = s.back(t)
        on = s.lamps(t)
        r = s.rain
        g = s.gale
        r.draw(c, t, ("远",), s.w.cover, on)
        s.guests.draw_far(c, t)
        g.draw(c, t, ("远",), on)
        r.draw(c, t, ("中",), None, on)
        g.draw(c, t, ("中后",), on)
        s.settle.draw(c, t, True)
        s.sweep.draw(c, t, True)
        if s.girl is not None:
            s.girl.draw(c, t)
        s.guests.draw(c, t)
        s.settle.draw(c, t, False)
        r.draw(c, t, ("前",), None, on)
        g.draw(c, t, ("中前",), on)
        s.sweep.draw(c, t, False, s.girl.nod if s.girl is not None else (0.0, 0.0))
        s.twigs.paint(c, t)
        r.draw(c, t, ("近",), None, on)
        g.draw(c, t, ("近",), on)
        return np.clip(np.rint(c), 0, 255).astype(np.uint8)


NPY = OUT / "成片.npy"
_T = {}


def thaw(girl=True):
    cv2.setNumThreads(1)
    if girl not in _T:
        _T[girl] = Thaw(girl)
    return _T[girl]


def still(a):
    t, g = a
    T0 = time.time()
    q = thaw(g)
    T1 = time.time()
    v = q.frame(t)
    write(OUT / f"预览/{t:03d}.png", v)
    return t, round(T1 - T0, 1), round(time.time() - T1, 1)


def work(ts):
    q = thaw()
    o = np.load(NPY, mmap_mode="r+")
    for t in ts:
        o[t] = q.frame(t)
    return len(ts)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor

    T0 = time.time()
    J = int(os.environ.get("JOBS", 8))
    if not (OUT / "存/换装.npy").exists():
        raise SystemExit("先跑 python -m film.to_spring.change_clothes，算好每个点什么时候换衣服")
    if sys.argv[1] in ("静帧", "空景"):
        ts = list(map(int, sys.argv[2:]))
        with ProcessPoolExecutor(min(len(ts), J)) as ex:
            print(*ex.map(still, [(t, sys.argv[1] == "静帧") for t in ts]), round(time.time() - T0), "秒")
    else:
        np.lib.format.open_memmap(NPY, mode="w+", dtype=np.uint8, shape=(T, H, W, 3)).flush()
        n = J * 4
        with ProcessPoolExecutor(J) as ex:
            print(sum(ex.map(work, [range(i, T, n) for i in range(n)])), "帧", round(time.time() - T0), "秒")
